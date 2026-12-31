package dev.rawstock.cam

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.SystemClock
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Single-listener gyroscope/accel tracker synthesizing BOTH sub-frame shift seeds
 * (when HAL omits `STATISTICS_OIS_SAMPLES`) AND [StabilityTier] metrics off the main thread.
 *
 * Uses `SENSOR_DELAY_UI` while idle/OIS and explicit `5000 µs` (200 Hz) during non-OIS bursts
 * — never `SENSOR_DELAY_FASTEST` (restricted on SDK 37 without extra flags).
 */
class GyroMotionTracker(context: Context) : SensorEventListener {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val gyro = sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
        ?: sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accelFallback = if (gyro == null) {
        sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    } else null

    private val cap = 1024 // ~5s @ 200Hz / ~16s @ 60Hz (covers reqToFirst + full burst!)
    private val lock = Any()
    private val stateLock = Any()
    private val tsNs = LongArray(cap)
    private val wx = FloatArray(cap)
    private val wy = FloatArray(cap)
    private val wz = FloatArray(cap)
    private var head = 0
    private var count = 0
    private val stabCap = 128
    private val stabMag = FloatArray(stabCap)
    private val stabTsNs = LongArray(stabCap)
    private val stabIsGyro = BooleanArray(stabCap)
    private var stabHead = 0
    private var stabCount = 0
    private var lastAccel = FloatArray(3)
    private var hasLastAccel = false
    private var tripodSinceMs = 0L
    @Volatile private var bgHandlerRef: Handler? = null
    @Volatile private var currentPeriodUs = IDLE_PERIOD_US
    @Volatile private var currentBatchUs = IDLE_BATCH_US

    @Volatile private var running = false
    @Volatile var currentGyroRadS: Float = 0.07f
        private set
    @Volatile var currentTier: StabilityTier = StabilityTier.HANDHELD
        private set

    private companion object {
        const val IDLE_PERIOD_US = 50_000   // 20 Hz SLPI sensor rate
        const val IDLE_BATCH_US = 250_000   // 250 ms hardware FIFO batch (< 400 ms freshness window)
        const val BURST_PERIOD_US = 5_000   // 200 Hz unbatched for non-OIS burst shift seeding
    }

    fun hasGyro(): Boolean = gyro != null
    fun sensorName(): String = gyro?.name ?: accelFallback?.name ?: "none"

    /** Lazy RMS/peak stability evaluation (zero O(N) math inside `onSensorChanged`!). */
    fun stabilitySnapshot(): Pair<StabilityTier, Float> {
        if (!running) return StabilityTier.HANDHELD to -1f
        return evaluateStabilityWindow(SystemClock.elapsedRealtimeNanos(), requireGyro = false, updateCached = true)
    }

    /**
     * Strict fresh-gyro-only stability snapshot for the opt-in asymmetric backlit pilot:
     * requires a genuine hardware gyroscope (`hasGyro() == true`) and at least one verified gyro
     * sample whose hardware acquisition timestamp (`ev.timestamp`) is within `0..400 ms` of
     * `SystemClock.elapsedRealtimeNanos()`. Accelerometer fallback samples, expired FIFO batches,
     * and future-timestamped samples are strictly excluded (`HANDHELD to -1f`).
     */
    fun gyroOnlyStabilitySnapshot(): Pair<StabilityTier, Float> {
        if (!running || !hasGyro()) return StabilityTier.HANDHELD to -1f
        return evaluateStabilityWindow(SystemClock.elapsedRealtimeNanos(), requireGyro = true, updateCached = false)
    }

    internal fun evaluateStabilityWindow(
        nowNs: Long,
        requireGyro: Boolean,
        updateCached: Boolean = false
    ): Pair<StabilityTier, Float> {
        val windowNs = 400_000_000L
        var sumSq = 0.0
        var peak = 0f
        var n = 0
        synchronized(lock) {
            for (i in 0 until stabCount) {
                val idx = (stabHead - 1 - i + stabCap) % stabCap
                val ts = stabTsNs[idx]
                if (ts <= 0L) continue
                val ageNs = nowNs - ts
                // Measure freshness strictly from hardware acquisition `ev.timestamp`
                // on the matching elapsedRealtimeNanos clock, admitting ONLY `0 <= age <= 400 ms`!
                if (ageNs < 0L || ageNs > windowNs) continue
                if (requireGyro && !stabIsGyro[idx]) continue
                val v = stabMag[idx]
                if (!v.isFinite() || v < 0f) continue
                sumSq += v.toDouble() * v.toDouble()
                if (v > peak) peak = v
                n++
            }
        }
        if (n <= 0) return StabilityTier.HANDHELD to -1f
        val rms = sqrt(sumSq / n.toDouble()).toFloat()
        val eff = 0.65f * rms + 0.35f * peak
        val nowMs = nowNs / 1_000_000L
        val tier = when {
            eff >= 0.14f -> { if (updateCached) tripodSinceMs = 0L; StabilityTier.MOVING }
            eff >= 0.055f -> { if (updateCached) tripodSinceMs = 0L; StabilityTier.HANDHELD }
            eff >= 0.018f -> { if (updateCached) tripodSinceMs = 0L; StabilityTier.STEADY }
            else -> {
                if (updateCached) {
                    if (tripodSinceMs == 0L) tripodSinceMs = nowMs
                    if (nowMs - tripodSinceMs >= 500L) StabilityTier.TRIPOD else StabilityTier.STEADY
                } else {
                    if (tripodSinceMs > 0L && nowMs - tripodSinceMs >= 500L) StabilityTier.TRIPOD else StabilityTier.STEADY
                }
            }
        }
        if (updateCached) {
            currentGyroRadS = eff
            currentTier = tier
        }
        return tier to eff
    }

    private fun registerWithBatching(sm: SensorManager, sensor: Sensor, periodUs: Int, batchUs: Int, bgHandler: Handler?): Boolean {
        return try {
            if (bgHandler != null) sm.registerListener(this, sensor, periodUs, batchUs, bgHandler)
            else sm.registerListener(this, sensor, periodUs, batchUs)
        } catch (_: SecurityException) {
            try {
                if (bgHandler != null) sm.registerListener(this, sensor, IDLE_PERIOD_US, IDLE_BATCH_US, bgHandler)
                else sm.registerListener(this, sensor, IDLE_PERIOD_US, IDLE_BATCH_US)
            } catch (_: Exception) { false }
        } catch (_: Exception) {
            false
        }
    }

    /** Registers off the UI main thread (`bgHandler`) with SLPI FIFO batching when idle. */
    fun start(bgHandler: Handler? = null, highRateForNonOisCapture: Boolean = false) = synchronized(stateLock) {
        val sensor = gyro ?: accelFallback ?: return@synchronized
        val sm = sensorManager ?: return@synchronized
        bgHandlerRef = bgHandler
        val desiredRate = if (highRateForNonOisCapture && gyro != null) BURST_PERIOD_US else IDLE_PERIOD_US
        val desiredBatch = if (highRateForNonOisCapture && gyro != null) 0 else IDLE_BATCH_US
        if (running && desiredRate == currentPeriodUs && desiredBatch == currentBatchUs) return@synchronized
        val wasRunning = running
        if (wasRunning) {
            try { sm.unregisterListener(this) } catch (_: Exception) {}
            running = false
        } else {
            synchronized(lock) {
                head = 0; count = 0
                stabHead = 0; stabCount = 0
                hasLastAccel = false; tripodSinceMs = 0L
            }
            currentGyroRadS = 0.07f
            currentTier = StabilityTier.HANDHELD
        }
        val ok = registerWithBatching(sm, sensor, desiredRate, desiredBatch, bgHandler)
        running = ok
        currentPeriodUs = if (ok) desiredRate else IDLE_PERIOD_US
        currentBatchUs = if (ok) desiredBatch else IDLE_BATCH_US
    }

    /** Dynamically switches sampling period between 200 Hz unbatched non-OIS burst and 20 Hz / 200 ms batched idle. */
    fun setBurstHighRate(highRate: Boolean) = synchronized(stateLock) {
        if (!running || gyro == null) return@synchronized
        val sm = sensorManager ?: return@synchronized
        val wantRate = if (highRate) BURST_PERIOD_US else IDLE_PERIOD_US
        val wantBatch = if (highRate) 0 else IDLE_BATCH_US
        if (wantRate == currentPeriodUs && wantBatch == currentBatchUs) return@synchronized
        try { sm.unregisterListener(this) } catch (_: Exception) {}
        val ok = registerWithBatching(sm, gyro, wantRate, wantBatch, bgHandlerRef)
        running = ok
        currentPeriodUs = if (ok) wantRate else IDLE_PERIOD_US
        currentBatchUs = if (ok) wantBatch else IDLE_BATCH_US
    }

    fun stop() = synchronized(stateLock) {
        if (!running) return@synchronized
        running = false
        currentPeriodUs = IDLE_PERIOD_US
        currentBatchUs = IDLE_BATCH_US
        currentGyroRadS = 0.07f
        currentTier = StabilityTier.HANDHELD
        tripodSinceMs = 0L
        try { sensorManager?.unregisterListener(this) } catch (_: Exception) {}
    }

    override fun onSensorChanged(event: SensorEvent?) {
        val ev = event ?: return
        if (ev.values.size < 3) return
        val evTsNs = ev.timestamp
        val mag: Float
        if (ev.sensor.type == Sensor.TYPE_GYROSCOPE_UNCALIBRATED || ev.sensor.type == Sensor.TYPE_GYROSCOPE) {
            // Subtract TYPE_GYROSCOPE_UNCALIBRATED drift bias (`values[3..5]`) when exposed.
            val hasBias = ev.sensor.type == Sensor.TYPE_GYROSCOPE_UNCALIBRATED && ev.values.size >= 6
            val bx = if (hasBias) ev.values[3] else 0f
            val by = if (hasBias) ev.values[4] else 0f
            val bz = if (hasBias) ev.values[5] else 0f
            val gx = ev.values[0] - bx
            val gy = ev.values[1] - by
            val gz = ev.values[2] - bz
            mag = sqrt(gx * gx + gy * gy + gz * gz)
            synchronized(lock) {
                tsNs[head] = evTsNs
                wx[head] = gx
                wy[head] = gy
                wz[head] = gz
                head = (head + 1) % cap
                if (count < cap) count++
                stabMag[stabHead] = mag
                stabTsNs[stabHead] = evTsNs
                stabIsGyro[stabHead] = true
                stabHead = (stabHead + 1) % stabCap
                if (stabCount < stabCap) stabCount++
            }
        } else {
            val ax = ev.values[0]; val ay = ev.values[1]; val az = ev.values[2]
            if (!hasLastAccel) {
                lastAccel[0] = ax; lastAccel[1] = ay; lastAccel[2] = az
                hasLastAccel = true
                return
            }
            val dx = ax - lastAccel[0]; val dy = ay - lastAccel[1]; val dz = az - lastAccel[2]
            lastAccel[0] = ax; lastAccel[1] = ay; lastAccel[2] = az
            mag = (sqrt(dx * dx + dy * dy + dz * dz) * 0.14f).coerceAtMost(2.0f)
            synchronized(lock) {
                stabMag[stabHead] = mag
                stabTsNs[stabHead] = evTsNs
                stabIsGyro[stabHead] = false
                stabHead = (stabHead + 1) % stabCap
                if (stabCount < stabCap) stabCount++
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    /**
     * Integrates angular velocity between `[startTsNs, endTsNs]` and projects `(Δyaw, Δpitch)`
     * into full-res Bayer pixel displacement `(dx, dy)` using the lens physical focal length.
     */
    fun estimatePixelShift(
        refTsNs: Long,
        targetTsNs: Long,
        focalMm: Float,
        sensorWidthMm: Float,
        sensorHeightMm: Float,
        imgW: Int,
        imgH: Int,
        sensorOrientationDeg: Int,
        isFrontCamera: Boolean = false
    ): Pair<Float, Float> {
        if (refTsNs <= 0L || targetTsNs <= 0L || refTsNs == targetTsNs ||
            focalMm <= 0.1f || sensorWidthMm <= 0.1f || sensorHeightMm <= 0.1f
        ) return 0f to 0f

        val t0 = minOf(refTsNs, targetTsNs)
        val t1 = maxOf(refTsNs, targetTsNs)
        val sign = if (targetTsNs >= refTsNs) 1f else -1f
        var dPitch = 0.0
        var dYaw = 0.0
        var samples = 0
        synchronized(lock) {
            if (count < 2) return 0f to 0f
            var prevT = 0L
            var prevWx = 0f
            var prevWy = 0f
            val startIdx = (head - count + cap) % cap
            for (i in 0 until count) {
                val idx = (startIdx + i) % cap
                val t = tsNs[idx]
                val cx = wx[idx]
                val cy = wy[idx]
                if (prevT > 0L && t > prevT && (t - prevT) < 200_000_000L && t > t0 && prevT < t1) {
                    // Clip segment [prevT, t] strictly to [t0, t1] with linear interpolation at endpoints!
                    val segA = maxOf(prevT, t0)
                    val segB = minOf(t, t1)
                    if (segB > segA) {
                        val span = (t - prevT).toDouble()
                        val fA = (segA - prevT).toDouble() / span
                        val fB = (segB - prevT).toDouble() / span
                        val wxA = prevWx + (cx - prevWx) * fA
                        val wxB = prevWx + (cx - prevWx) * fB
                        val wyA = prevWy + (cy - prevWy) * fA
                        val wyB = prevWy + (cy - prevWy) * fB
                        val dt = (segB - segA) * 1e-9
                        dPitch += 0.5 * (wxA + wxB) * dt
                        dYaw += 0.5 * (wyA + wyB) * dt
                        samples++
                    }
                }
                if (t > t1) break
                prevT = t; prevWx = cx; prevWy = cy
            }
        }
        if (samples == 0) return 0f to 0f
        val pxPerMmX = imgW / sensorWidthMm
        val pxPerMmY = imgH / sensorHeightMm
        val frontSign = if (isFrontCamera) -1f else 1f
        val sx = (tan(dYaw.coerceIn(-0.15, 0.15)) * focalMm * pxPerMmX).toFloat() * sign * frontSign
        val sy = (tan(dPitch.coerceIn(-0.15, 0.15)) * focalMm * pxPerMmY).toFloat() * sign
        return when (((sensorOrientationDeg % 360) + 360) % 360) {
            90 -> sy to -sx
            180 -> -sx to -sy
            270 -> -sy to sx
            else -> sx to sy
        }
    }

    fun recentSampleRateHz(): Float {
        synchronized(lock) {
            if (count < 4) return 0f
            val oldest = (head - count + cap) % cap
            val newest = (head - 1 + cap) % cap
            val dtNs = tsNs[newest] - tsNs[oldest]
            if (dtNs <= 1_000_000L) return 0f
            return ((count - 1) * 1e9f) / dtNs.toFloat()
        }
    }
}
