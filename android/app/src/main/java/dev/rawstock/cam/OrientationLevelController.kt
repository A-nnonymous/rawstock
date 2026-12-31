package dev.rawstock.cam

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import kotlin.math.abs
import kotlin.math.atan2

/**
 * Low-power background `TYPE_ACCELEROMETER` + EMA orientation and electronic spirit-level
 * controller extracted from [MainActivity].
 *
 * Strictly avoids `TYPE_GRAVITY` (which powers the 15-25 mW physical gyro) and uses adaptive SLPI
 * FIFO batching (30 Hz / 66 ms while leveling, 3.3 Hz / 300 ms when idle/flat) with 0 Hz main-thread
 * wakeups when steady or flat.
 */
internal class OrientationLevelController(
    context: Context,
    private val uiHandler: Handler,
    private val isLevelEnabled: () -> Boolean,
    private val isSettingsOpen: () -> Boolean,
    private val onTiltChanged: (tiltDeg: Float, flatLay: Boolean) -> Unit,
    private val onSnappedOrientationChanged: (deviceDeg: Int) -> Unit
) {
    private val accelLock = Any()
    private val sensorMgr = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val sensor = sensorMgr?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var listener: SensorEventListener? = null

    @Volatile private var highRate = false
    @Volatile private var running = false
    @Volatile var currentUiDeg: Int = 0
        private set

    private var initialized = false
    private var emaX = 0f
    private var emaY = 9.8f
    private var emaZ = 0f
    private var flatSinceMs = 0L
    private var steadyTiltSinceMs = 0L
    private var steadyAnchorTilt = Float.NaN
    private var lastUiPostMs = 0L
    private var lastPostedTilt = Float.NaN
    private var lastPostedFlat = false
    private var lastPostedFlatHidden = false
    private var lastPostedSnapped = false
    private var lastPostedVisible = false

    init {
        val ht = HandlerThread("rawstock-orient").apply { start() }
        thread = ht
        handler = Handler(ht.looper).apply {
            post { try { NativeBridge.pinCurrentThreadToEfficiencyCluster() } catch (_: Throwable) {} }
        }
        listener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent?) {
                val v = event?.values ?: return
                if (v.size < 3) return
                if (!initialized) {
                    emaX = v[0]; emaY = v[1]; emaZ = v[2]
                    initialized = true
                } else {
                    emaX += 0.25f * (v[0] - emaX)
                    emaY += 0.25f * (v[1] - emaY)
                    emaZ += 0.25f * (v[2] - emaZ)
                }
                val nowMs = SystemClock.elapsedRealtime()
                val flatLay = abs(emaZ) > 9.3f
                if (flatLay) {
                    if (flatSinceMs == 0L) flatSinceMs = nowMs
                } else {
                    flatSinceMs = 0L
                }
                // Match AOSP OrientationEventListener sign convention: atan2(-ax, +ay)
                val angleDeg = Math.toDegrees(atan2(-emaX.toDouble(), emaY.toDouble())).toFloat()
                val normDeg = ((angleDeg % 360f) + 360f) % 360f
                val mod90 = normDeg % 90f
                val rawTilt = if (mod90 > 45f) mod90 - 90f else mod90
                val absTilt = abs(rawTilt)

                val levelOn = isLevelEnabled()
                val overlayOpen = isSettingsOpen()
                val flatLong = flatLay && (nowMs - flatSinceMs >= 1000L)
                val steadyBackoff = if (!flatLay && levelOn && !overlayOpen) {
                    if (steadyAnchorTilt.isNaN() || abs(rawTilt - steadyAnchorTilt) >= (if (highRate) 1.2f else 1.8f)) {
                        steadyAnchorTilt = rawTilt
                        steadyTiltSinceMs = nowMs
                        false
                    } else {
                        (nowMs - steadyTiltSinceMs) >= 4_000L
                    }
                } else {
                    steadyAnchorTilt = Float.NaN
                    steadyTiltSinceMs = 0L
                    false
                }
                val wantHigh = if (highRate) {
                    levelOn && !overlayOpen && !flatLong && !steadyBackoff && absTilt < 28f
                } else {
                    levelOn && !overlayOpen && !flatLay && !steadyBackoff && absTilt < 24f
                }
                if (wantHigh != highRate) {
                    rebindBatchRate(wantHigh)
                }

                if (levelOn && !overlayOpen) {
                    val flatHidden = flatLay && (nowMs - flatSinceMs >= 450L)
                    val curVisible = !flatHidden && (if (lastPostedVisible) absTilt < 26f else absTilt < 22f)
                    val curSnapped = curVisible && (if (lastPostedSnapped) absTilt <= 1.6f else absTilt <= 1.2f)
                    val thresh = if (absTilt < 3.5f) 0.55f else 0.85f
                    val movedEnough = !flatLay && curVisible && !curSnapped &&
                        (lastPostedTilt.isNaN() || abs(rawTilt - lastPostedTilt) >= thresh)
                    val stateChanged = (flatLay != lastPostedFlat) ||
                        (flatHidden != lastPostedFlatHidden) ||
                        (curVisible != lastPostedVisible) ||
                        (curSnapped != lastPostedSnapped)
                    if ((stateChanged || movedEnough) && (nowMs - lastUiPostMs >= 80L)) {
                        lastUiPostMs = nowMs
                        val postTilt = if (curSnapped) 0f else rawTilt
                        lastPostedTilt = postTilt
                        lastPostedFlat = flatLay
                        lastPostedFlatHidden = flatHidden
                        lastPostedSnapped = curSnapped
                        lastPostedVisible = curVisible
                        uiHandler.post { onTiltChanged(postTilt, flatLay) }
                    }
                }
                if (!flatLay) {
                    val snapped = when {
                        normDeg >= 330f || normDeg <= 30f -> 0
                        normDeg in 60f..120f -> 90
                        normDeg in 150f..210f -> 180
                        normDeg in 240f..300f -> 270
                        else -> return
                    }
                    if (snapped != currentUiDeg) {
                        currentUiDeg = snapped
                        onSnappedOrientationChanged(snapped)
                    }
                }
            }
            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
        }
    }

    fun start() {
        synchronized(accelLock) {
            val sm = sensorMgr ?: return
            val s = sensor ?: return
            val l = listener ?: return
            if (running) return
            initialized = false
            flatSinceMs = 0L
            steadyTiltSinceMs = 0L
            steadyAnchorTilt = Float.NaN
            lastPostedTilt = Float.NaN
            lastPostedFlat = false
            lastPostedFlatHidden = false
            lastPostedSnapped = false
            lastPostedVisible = false
            val wantHigh = isLevelEnabled() && !isSettingsOpen()
            highRate = wantHigh
            val periodUs = if (wantHigh) 66_667 else 250_000
            val batchUs = if (wantHigh) 100_000 else 1_000_000
            running = try {
                sm.registerListener(l, s, periodUs, batchUs, handler)
            } catch (_: Throwable) { false }
        }
    }

    fun rebindBatchRate(wantHigh: Boolean) {
        synchronized(accelLock) {
            val sm = sensorMgr ?: return
            val s = sensor ?: return
            val l = listener ?: return
            if (!running || highRate == wantHigh) return
            val periodUs = if (wantHigh) 66_667 else 250_000
            val batchUs = if (wantHigh) 100_000 else 1_000_000
            try {
                sm.unregisterListener(l)
            } catch (_: Throwable) {
                return
            }
            running = try {
                sm.registerListener(l, s, periodUs, batchUs, handler)
            } catch (_: Throwable) {
                false
            }
            if (running) highRate = wantHigh
        }
    }

    fun stop() {
        synchronized(accelLock) {
            if (!running) return
            running = false
            try { sensorMgr?.unregisterListener(listener) } catch (_: Throwable) {}
        }
    }

    fun shutdown() {
        stop()
        try { thread?.quitSafely() } catch (_: Throwable) {}
        thread = null
        handler = null
    }
}
