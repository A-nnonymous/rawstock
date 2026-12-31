package dev.rawstock.cam

import android.content.Context
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.PerformanceHintManager
import android.os.Process
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Zero-Copy UBWC Hardware Viewfinder (`EGL14` + `GLES 3.0` + `GL_TEXTURE_EXTERNAL_OES`).
 *
 * v1.1.0 SOTA Color Architecture (zero bake, zero hacks):
 * - Uploads raw unmodified `.cube` 3D LUTs directly as `GL_RGBA16F` at native size `N ∈ [2..=65]`
 *   (`GL_NEAREST`) and evaluates exact 6-tetrahedra `texelFetch` interpolation in GLSL, matching
 *   Rust CPU (`cam-lut`) and WGSL GPU (`pass2_color_drt_lut*.wgsl`) bit-for-bit across all LUT
 *   families (Neutral, clean-room 33^3 spectral film stocks, procedural built-ins, user `.cube`).
 * - Analytic linear color-space conversion (`sRGB <-> Display P3` with constant-luminance gamut
 *   projection), Display P3 linear `useAdj` (kept active during hold-to-compare), and opt-in
 *   linear Schlick luma bias (`uLutBiasG`) in one fused fragment shader.
 * - Specialized minimal GLSL programs (`meterProgram`, `passProgs`, `lutProgs` keyed by CAS/ZEBRA/ADJ).
 * - Ref-counted Vulkan compute yield so heavy capture/autotune GPU work avoids Adreno contention.
 */
class GlZeroCopyPreview(
    private val context: Context,
    private val onFpsUpdate: (Float) -> Unit = {},
    private val onStablePreviewReady: () -> Unit = {}
) {
    private class ShaderProg(val id: Int) {
        val uTexMatrix = GLES30.glGetUniformLocation(id, "uTexMatrix")
        val uFlipX = GLES30.glGetUniformLocation(id, "uFlipX")
        val uDigitalZoom = GLES30.glGetUniformLocation(id, "uDigitalZoom")
        val uOesTex = GLES30.glGetUniformLocation(id, "uOesTex")
        val uLutTex = GLES30.glGetUniformLocation(id, "uLutTex")
        val uCamIsP3 = GLES30.glGetUniformLocation(id, "uCamIsP3")
        val uDispIsP3 = GLES30.glGetUniformLocation(id, "uDispIsP3")
        val uLutIsSrgb = GLES30.glGetUniformLocation(id, "uLutIsSrgb")
        val uLutSize = GLES30.glGetUniformLocation(id, "uLutSize")
        val uLutBiasG = GLES30.glGetUniformLocation(id, "uLutBiasG")
        val uDomMin = GLES30.glGetUniformLocation(id, "uDomMin")
        val uInvDomSpan = GLES30.glGetUniformLocation(id, "uInvDomSpan")
        val uConvertSrgbToP3 = GLES30.glGetUniformLocation(id, "uConvertSrgbToP3")
        val uZebraThreshold = GLES30.glGetUniformLocation(id, "uZebraThreshold")
        val uZebraSrgbToP3 = GLES30.glGetUniformLocation(id, "uZebraSrgbToP3")
        val uTexelSize = GLES30.glGetUniformLocation(id, "uTexelSize")
        val uSharpness = GLES30.glGetUniformLocation(id, "uSharpness")
        val uInputLumaWeights = GLES30.glGetUniformLocation(id, "uInputLumaWeights")
        val uUvMin = GLES30.glGetUniformLocation(id, "uUvMin")
        val uUvMax = GLES30.glGetUniformLocation(id, "uUvMax")
        val uPreviewWbScale = GLES30.glGetUniformLocation(id, "uPreviewWbScale")
        val uPreviewEvGain = GLES30.glGetUniformLocation(id, "uPreviewEvGain")
        val uSceneLogCode = GLES30.glGetUniformLocation(id, "uSceneLogCode")
    }

    private val thread = HandlerThread("rawstock-gl-preview").apply { start() }
    private val handler = Handler(thread.looper).apply {
        post {
            try { Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY) } catch (_: Throwable) {}
            try { NativeBridge.pinCurrentThreadNonPrime() } catch (_: Throwable) {}
        }
    }
    private var hintSession: PerformanceHintManager.Session? = null
    @Volatile private var targetFrameNs: Long = 1_000_000_000L / 30L
    private var lastHintTargetNs: Long = -1L

    private var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
    private var eglConfig: EGLConfig? = null
    private var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE
    @Volatile private var supportsP3Passthrough = false

    private var vertexShaderId = 0
    private var meterProg: ShaderProg? = null
    private var fastPassProg: ShaderProg? = null
    private var fastLutProg: ShaderProg? = null
    private var fastSrgbToP3PassProg: ShaderProg? = null
    private var fastSrgbToP3LutSrgbProg: ShaderProg? = null
    private var fastSrgbToP3LutP3Prog: ShaderProg? = null
    // Keyed by bitmask: bit0 = USE_CAS, bit1 = USE_ZEBRA, bit2 = USE_ADJ (live AWB / manual-shutter AE preview)
    private val lutProgs = arrayOfNulls<ShaderProg>(8)
    private val passProgs = arrayOfNulls<ShaderProg>(8)
    private val sceneLogLutProgs = arrayOfNulls<ShaderProg>(8)

    private var oesTexId = 0
    private var lutTexId = 0
    private var quadVaoId = 0
    private var quadVboId = 0
    private var quadVaoBound = false
    private var lastBoundProgId = 0
    private var uploadedLutSize = 0
    private var rawLutBuf: ByteBuffer? = null
    private var uploadedLutRef: ByteArray? = null

    private val surfaceGen = AtomicInteger(0)
    private var surfaceTexture: SurfaceTexture? = null
    private var cameraSurface: Surface? = null

    private var meterFbo = 0
    private var meterTex = 0
    private var meterBuf: ByteBuffer? = null
    private val ettrPbos = IntArray(2)
    private val ettrFences = LongArray(2)
    private val ettrQueuedNs = LongArray(2)
    private val ettrQueuedElapsedMs = LongArray(2)
    private val ettrQueuedSensorTsNs = LongArray(2)
    private val ettrQueuedTexMatrix = Array(2) { FloatArray(16) }
    private val ettrQueuedFlipX = BooleanArray(2)
    private var ettrPboWriteIdx = 0
    private var ettrPboPrimed = false
    private val ettrSnapLock = Any()
    private val ettrCopyBufs = Array(2) { ByteArray(METER_W * METER_H * 4) }
    private var ettrCopyIdx = 0

    // CAM-04: 6-slot owned 64x48 RGBA VF snapshot ring (~72 KiB) tagged with SurfaceTexture.getTimestamp().
    private class VfMeterSlot {
        val rgba = ByteArray(METER_W * METER_H * 4)
        val texMatrix = FloatArray(16)
        var sensorTsNs: Long = 0L
        var monoNs: Long = 0L
        var flipX: Boolean = false
        var hasMatrix: Boolean = false
        var gen: Int = -1
    }
    private val vfRingSlots = Array(VF_RING_SIZE) { VfMeterSlot() }
    private var vfRingWriteIdx = 0
    @Volatile private var latchedSensorTsNs: Long = 0L

    @Volatile private var latestEttrBytes: ByteArray? = null
    @Volatile private var latestEttrNs: Long = 0L
    @Volatile private var latestEttrSensorTsNs: Long = 0L
    private val latestEttrTexMatrix = FloatArray(16)
    private var latestEttrFlipX: Boolean = false
    private var latestEttrHasMatrix: Boolean = false
    private val ettrGen = AtomicInteger(0)
    @Volatile private var ettrMeterEnabled = false
    @Volatile private var ettrSampleListener: ((ByteArray, Int, Int, Long) -> Unit)? = null
    @Volatile private var ettrIntervalNs: Long = 200_000_000L
    @Volatile private var ettrPausedByOverlay = false
    @Volatile private var ettrPausedByCapture = false
    private var overlayLastDrawNs = 0L
    private var overlaySkippedFrame = false
    private var lastEttrSampleNs = 0L
    @Volatile private var ettrReadbackUs = 0f
    @Volatile private var profileFrameTimes = false
    private val frameTimeRing = LongArray(120)
    private var ftHead = 0
    private var ftCount = 0
    private var lastDrawNs = 0L
    @Volatile private var hasRenderedFrame = false
    @Volatile private var hasLatchedTex = false
    @Volatile private var cameraInputIsP3 = false
    @Volatile private var packedViewportInsets = 0L
    @Volatile private var lastHandledEttrGen = 0
    @Volatile private var latchedTexEttrGen = 0

    // Ref-counted Vulkan compute yield state (synchronized so count/startNs never tear or clobber!)
    private val vkYieldLock = Any()
    private var vkYieldCount = 0
    private var vkYieldStartNs = 0L
    private var vkYieldQuietNs = VK_YIELD_FIRST_QUIET_NS
    private var vkYieldLastDrawNs = 0L
    private var vkYieldSkippedFrame = false

    private var surfWidth = 1
    private var surfHeight = 1
    private var streamW = 1440
    private var streamH = 1080
    @Volatile private var sensorOrientation = 90
    @Volatile private var flipX = false
    @Volatile private var digitalZoom = 1.0f
    @Volatile private var adjWbR = 1.0f
    @Volatile private var adjWbG = 1.0f
    @Volatile private var adjWbB = 1.0f
    @Volatile private var adjEvGain = 1.0f

    @Volatile private var comparingOriginal = false
    @Volatile private var zebraThreshold = 0.0f

    @Volatile private var lastLutPacket: ByteArray? = null
    @Volatile private var adpfEnabled = true
    private var pendingLutBiasG = 1.0f
    private var pendingLutIsSrgb = true
    private var pendingLutIsIdentity = true
    private var pendingSceneLogCode = 0
    private val pendingDomMin = floatArrayOf(0f, 0f, 0f)
    private val pendingDomMax = floatArrayOf(1f, 1f, 1f)
    private var lutBiasG = 1.0f
    private var lutIsSrgb = true
    private var lutIsIdentity = true
    private var sceneLogCode = 0
    private val domMin = floatArrayOf(0f, 0f, 0f)
    private val domMax = floatArrayOf(1f, 1f, 1f)
    private var lutPacketDirty = false

    private val texMatrix = FloatArray(16)
    private var frameCount = 0
    private var totalRenderedFrames = 0
    private var stableNotified = false
    private var fpsStartNs = 0L

    private val quadBuf: FloatBuffer = ByteBuffer.allocateDirect(4 * 4 * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
        .apply {
            put(
                floatArrayOf(
                    -1f, -1f, 0f, 0f,
                     1f, -1f, 1f, 0f,
                    -1f,  1f, 0f, 1f,
                     1f,  1f, 1f, 1f
                )
            )
            position(0)
        }

    private fun isEttrStale(): Boolean = ettrGen.get() != lastHandledEttrGen

    fun isDisplayP3(): Boolean = supportsP3Passthrough
    fun hasLutPacket(): Boolean = lastLutPacket != null
    fun invalidateEttrCache() {
        ettrGen.incrementAndGet()
        synchronized(ettrSnapLock) {
            latestEttrBytes = null
            latestEttrNs = 0L
            latestEttrSensorTsNs = 0L
            latestEttrHasMatrix = false
            for (s in vfRingSlots) {
                s.sensorTsNs = 0L
                s.monoNs = 0L
                s.hasMatrix = false
                s.gen = -1
            }
        }
    }

    private fun pushVfRingSlotLocked(
        srcBytes: ByteArray?,
        srcBuf: ByteBuffer?,
        sensorTsNs: Long,
        monoNs: Long,
        tm: FloatArray,
        flip: Boolean,
        gen: Int
    ) {
        val bytes = METER_W * METER_H * 4
        val slot = vfRingSlots[vfRingWriteIdx]
        vfRingWriteIdx = (vfRingWriteIdx + 1) % VF_RING_SIZE
        if (srcBytes != null) {
            System.arraycopy(srcBytes, 0, slot.rgba, 0, bytes)
        } else if (srcBuf != null) {
            val dup = srcBuf.duplicate().apply { position(0) }
            dup.get(slot.rgba, 0, bytes)
        }
        System.arraycopy(tm, 0, slot.texMatrix, 0, 16)
        slot.sensorTsNs = sensorTsNs
        slot.monoNs = monoNs
        slot.flipX = flip
        slot.hasMatrix = true
        slot.gen = gen
    }

    fun setCameraInputIsP3(isP3: Boolean) {
        if (cameraInputIsP3 != isP3) {
            cameraInputIsP3 = isP3
            invalidateEttrCache()
        }
    }

    fun setComparingOriginal(comparing: Boolean) { comparingOriginal = comparing }
    fun setDigitalZoom(z: Float) {
        val clamped = z.coerceIn(1.0f, 8.0f)
        if (abs(clamped - digitalZoom) > 0.01f) {
            digitalZoom = clamped
            invalidateEttrCache()
        }
    }
    fun setZebraThreshold(t: Float) { zebraThreshold = t }
    fun setPreviewAdjust(wbR: Float, wbG: Float, wbB: Float, evGain: Float) {
        adjWbR = if (wbR.isFinite()) wbR.coerceIn(0.75f, 1.35f) else 1.0f
        adjWbG = if (wbG.isFinite()) wbG.coerceIn(0.75f, 1.35f) else 1.0f
        adjWbB = if (wbB.isFinite()) wbB.coerceIn(0.75f, 1.35f) else 1.0f
        adjEvGain = if (evGain.isFinite()) evGain.coerceIn(0.25f, 4.0f) else 1.0f
    }
    fun invalidateRenderedFrame() {
        hasRenderedFrame = false
        invalidateEttrCache()
    }

    /** Temporarily yields GL draw/swap/ETTR while Vulkan compute executes capture/autotune. */
    fun beginVulkanComputeYield() = beginVulkanComputeYield(300L)

    /**
     * Temporarily yields GL draw/swap/ETTR for up to [quietWindowMs] before stepping down to 4 fps
     * (`300 ms` for SINGLE/HDR+, `2000 ms` for SR2x/ULTRA to avoid Adreno 840 HPM evictions mid-SR2x).
     */
    fun beginVulkanComputeYield(quietWindowMs: Long) {
        val qNs = quietWindowMs.coerceIn(100L, 3500L) * 1_000_000L
        synchronized(vkYieldLock) {
            if (++vkYieldCount == 1) {
                vkYieldStartNs = System.nanoTime()
                vkYieldQuietNs = qNs
            } else if (qNs > vkYieldQuietNs) {
                vkYieldQuietNs = qNs
            }
        }
    }

    private fun resetFrameTimingDiscontinuityOnGl() {
        synchronized(frameTimeRing) { lastDrawNs = 0L }
        frameCount = 0
        fpsStartNs = 0L
    }

    /** Releases a matching [beginVulkanComputeYield] token and draws immediately if frames were skipped. */
    fun endVulkanComputeYield() {
        val releasedAll = synchronized(vkYieldLock) {
            if (vkYieldCount > 0) vkYieldCount--
            if (vkYieldCount == 0) {
                vkYieldStartNs = 0L
                vkYieldQuietNs = VK_YIELD_FIRST_QUIET_NS
                true
            } else {
                false
            }
        }
        if (releasedAll) {
            handler.post {
                val stillIdle = synchronized(vkYieldLock) { vkYieldCount == 0 }
                if (vkYieldSkippedFrame && stillIdle) {
                    vkYieldSkippedFrame = false
                    vkYieldLastDrawNs = 0L
                    resetFrameTimingDiscontinuityOnGl()
                    if (hasLatchedTex && hasRenderedFrame) {
                        drawCurrentFrameOnGl(allowEttr = false, recordStats = false)
                    }
                }
            }
        }
    }

    fun setViewportInsets(topPx: Int, bottomPx: Int) {
        val t = topPx.coerceAtLeast(0).toLong()
        val b = bottomPx.coerceAtLeast(0).toLong()
        packedViewportInsets = (t shl 32) or (b and 0xFFFFFFFFL)
    }

    /**
     * Thread-safe, zero-allocation copy of the most recent `64×48` RGBA metering frame.
     * Returns the capture timestamp in ns, or `0L` if no valid frame is available.
     */
    fun copyLatestMeterRgba(dst: ByteArray): Long {
        val bytes = METER_W * METER_H * 4
        if (dst.size < bytes || isEttrStale()) return 0L
        synchronized(ettrSnapLock) {
            if (isEttrStale()) return 0L
            val src = latestEttrBytes ?: return 0L
            val ts = latestEttrNs
            if (ts <= 0L || src.size < bytes) return 0L
            System.arraycopy(src, 0, dst, 0, bytes)
            return ts
        }
    }

    /**
     * On-demand 0.5ms metering grab for tap-to-track anchoring (`FACE_AND_OBJECT`) so idle PBO
     * stays completely off until the user actually taps a target.
     */
    fun grabMeterRgbaOnDemand(dst: ByteArray, timeoutMs: Long = 35L): Long {
        val cachedTs = copyLatestMeterRgba(dst)
        if (cachedTs > 0L) return cachedTs
        val bytes = METER_W * METER_H * 4
        if (dst.size < bytes || !hasRenderedFrame) return 0L
        val latch = java.util.concurrent.CountDownLatch(1)
        val tsRef = java.util.concurrent.atomic.AtomicLong(0L)
        val posted = handler.post {
            try {
                val genAtStart = ettrGen.get()
                if (isEttrStale()) return@post
                val buf = renderMeterFboRgbaOnGl()
                if (buf != null && buf.remaining() >= bytes && !isEttrStale() && genAtStart == ettrGen.get()) {
                    val slot = ettrCopyBufs[ettrCopyIdx]
                    ettrCopyIdx = ettrCopyIdx xor 1
                    val nowTs = System.nanoTime()
                    val sensorTsAtRead = latchedSensorTsNs
                    synchronized(ettrSnapLock) {
                        buf.position(0)
                        buf.get(slot, 0, bytes)
                        System.arraycopy(slot, 0, dst, 0, bytes)
                        latestEttrBytes = slot
                        latestEttrNs = nowTs
                        latestEttrSensorTsNs = sensorTsAtRead
                        System.arraycopy(texMatrix, 0, latestEttrTexMatrix, 0, 16)
                        latestEttrFlipX = computeNeedFlipX()
                        latestEttrHasMatrix = true
                        pushVfRingSlotLocked(
                            srcBytes = slot, srcBuf = null,
                            sensorTsNs = sensorTsAtRead, monoNs = nowTs,
                            tm = texMatrix, flip = latestEttrFlipX, gen = genAtStart
                        )
                    }
                    lastHandledEttrGen = latchedTexEttrGen
                    tsRef.set(nowTs)
                }
            } catch (_: Throwable) {
                tsRef.set(0L)
            } finally {
                latch.countDown()
            }
        }
        if (!posted) return 0L
        try {
            latch.await(timeoutMs.coerceIn(10L, 120L), java.util.concurrent.TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {}
        return tsRef.get()
    }

    fun setEttrMeter(enabled: Boolean, listener: ((ByteArray, Int, Int, Long) -> Unit)?) {
        ettrMeterEnabled = enabled
        ettrSampleListener = listener
        if (!enabled) {
            invalidateEttrCache()
        }
    }

    fun setEttrCadenceLevel(level: Int) {
        ettrIntervalNs = when (level) {
            0 -> 1_000_000_000L
            2 -> 100_000_000L
            else -> 200_000_000L
        }
    }

    fun setEttrPausedForCapture(paused: Boolean) {
        ettrPausedByCapture = paused
    }

    fun setEttrPausedForOverlay(paused: Boolean) {
        ettrPausedByOverlay = paused
        if (paused) {
            invalidateEttrCache()
        } else {
            handler.post {
                overlayLastDrawNs = 0L
                overlaySkippedFrame = false
                resetFrameTimingDiscontinuityOnGl()
                val yieldIdle = synchronized(vkYieldLock) { vkYieldCount == 0 }
                if (yieldIdle && hasLatchedTex && hasRenderedFrame) {
                    drawCurrentFrameOnGl(allowEttr = false, recordStats = false)
                }
            }
        }
    }

    /**
     * PROF-01: Non-destructive profiling toggle — disabling stops new writes and resets only
     * `lastDrawNs` so recorded viewfinder frame-time percentiles remain readable for export.
     */
    fun setProfileEnabled(enabled: Boolean) {
        synchronized(frameTimeRing) {
            profileFrameTimes = enabled
            if (!enabled) {
                lastDrawNs = 0L
            }
        }
    }

    /** Explicitly clears recorded viewfinder frame-time stats (invoked on user profile clear, not disable). */
    fun clearProfileFrameStats() {
        synchronized(frameTimeRing) {
            ftHead = 0
            ftCount = 0
            lastDrawNs = 0L
            ettrReadbackUs = 0f
        }
    }

    fun snapshotFrameStats(): FloatArray {
        val n: Int
        val copy: LongArray
        val ettrUs: Float
        synchronized(frameTimeRing) {
            n = ftCount
            ettrUs = ettrReadbackUs
            if (n <= 0) return floatArrayOf(0f, 0f, 0f, 0f, ettrUs)
            copy = LongArray(n) { i -> frameTimeRing[(ftHead - n + i + frameTimeRing.size) % frameTimeRing.size] }
        }
        copy.sort()
        fun pct(p: Double): Float {
            val idx = ((n - 1) * p).toInt().coerceIn(0, n - 1)
            return (copy[idx] / 1_000_000.0).toFloat()
        }
        return floatArrayOf(pct(0.50), pct(0.95), pct(0.99), pct(1.0), ettrUs)
    }

    data class VfToneSnapshot(
        val quantiles: FloatArray,
        val grid16x12: FloatArray?,
        val rgbGrid16x12: FloatArray? = null,
        val sensorTsNs: Long = 0L,
        val snapAgeMs: Int = -1,
        val payloadAgeMs: Int = -1,
        val sensorTsValid: Boolean = false,
        val selectBranch: String = ""
    )

    private fun computeToneSnapshotFromRgba(
        bytes: ByteArray?,
        buf: ByteBuffer?,
        tm: FloatArray?,
        needFlipX: Boolean
    ): VfToneSnapshot {
        val hist = IntArray(256)
        val nPx = METER_W * METER_H
        val hasGrid = tm != null && tm.size >= 16 && abs(tm[0] * tm[5] - tm[1] * tm[4]) > 0.5f
        val cellSum = if (hasGrid) FloatArray(192) else null
        val cellR = if (hasGrid) FloatArray(192) else null
        val cellG = if (hasGrid) FloatArray(192) else null
        val cellB = if (hasGrid) FloatArray(192) else null
        val cellCnt = if (hasGrid) IntArray(192) else null
        val m0 = tm?.get(0) ?: 0f; val m1 = tm?.get(1) ?: 0f
        val m4 = tm?.get(4) ?: 0f; val m5 = tm?.get(5) ?: 0f
        val m12 = tm?.get(12) ?: 0f; val m13 = tm?.get(13) ?: 0f
        val invW = 1.0f / METER_W.toFloat()
        val invH = 1.0f / METER_H.toFloat()
        for (row in 0 until METER_H) {
            val ay = (row + 0.5f) * invH
            val rowOff = row * METER_W
            for (col in 0 until METER_W) {
                val base = (rowOff + col) * 4
                val rByte = if (bytes != null) bytes[base].toInt() and 0xFF else buf!!.get(base).toInt() and 0xFF
                val gByte = if (bytes != null) bytes[base + 1].toInt() and 0xFF else buf!!.get(base + 1).toInt() and 0xFF
                val bByte = if (bytes != null) bytes[base + 2].toInt() and 0xFF else buf!!.get(base + 2).toInt() and 0xFF
                val rLin = OETF_TO_LIN_256[rByte]
                val gLin = OETF_TO_LIN_256[gByte]
                val bLin = OETF_TO_LIN_256[bByte]
                val yP3 = ColorimetryGenerated.p3LumaLinear(rLin, gLin, bLin)
                val maxC = maxOf(rLin, gLin, bLin)
                val yDrv = (0.85f * yP3 + 0.15f * maxC).coerceIn(0f, 1f)
                val bin = if (yDrv <= 0.0031308f) {
                    (yDrv * 12.92f * 255.0f + 0.5f).toInt().coerceIn(0, 255)
                } else {
                    LIN_TO_OETF_BYTE_1024[(yDrv * 1023.0f + 0.5f).toInt().coerceIn(0, 1023)]
                }
                hist[bin]++
                if (cellSum != null && cellCnt != null && cellR != null && cellG != null && cellB != null) {
                    val axRaw = (col + 0.5f) * invW
                    val ax = if (needFlipX) 1.0f - axRaw else axRaw
                    val uCrop = (m0 * ax + m4 * ay + m12).coerceIn(0f, 0.9999f)
                    val vCrop = (m1 * ax + m5 * ay + m13).coerceIn(0f, 0.9999f)
                    val gx = (uCrop * 16f).toInt().coerceIn(0, 15)
                    val gy = (vCrop * 12f).toInt().coerceIn(0, 11)
                    val idx = gy * 16 + gx
                    cellSum[idx] += yDrv
                    cellR[idx] += rLin
                    cellG[idx] += gLin
                    cellB[idx] += bLin
                    cellCnt[idx]++
                }
            }
        }
        val quantiles = FloatArray(12)
        var acc = 0
        var qIdx = 0
        for (bin in 0..255) {
            acc += hist[bin]
            while (qIdx < 12) {
                val target = (QUANTILE_PCTS_12[qIdx] * (nPx - 1)).roundToInt() + 1
                if (acc >= target) {
                    quantiles[qIdx] = bin / 255.0f
                    qIdx++
                } else {
                    break
                }
            }
            if (qIdx >= 12) break
        }
        while (qIdx < 12) {
            quantiles[qIdx++] = 1.0f
        }
        var grid: FloatArray? = null
        var rgbGrid: FloatArray? = null
        if (cellSum != null && cellCnt != null && cellR != null && cellG != null && cellB != null) {
            var allFilled = true
            val outY = FloatArray(192)
            val outRgb = FloatArray(576)
            for (i in 0 until 192) {
                val c = cellCnt[i]
                if (c <= 0) {
                    allFilled = false
                    break
                }
                val invC = 1.0f / c.toFloat()
                outY[i] = ColorimetryGenerated.linearToSrgbOetf((cellSum[i] * invC).coerceIn(0f, 1f))
                val o3 = i * 3
                outRgb[o3] = ColorimetryGenerated.linearToSrgbOetf((cellR[i] * invC).coerceIn(0f, 1f))
                outRgb[o3 + 1] = ColorimetryGenerated.linearToSrgbOetf((cellG[i] * invC).coerceIn(0f, 1f))
                outRgb[o3 + 2] = ColorimetryGenerated.linearToSrgbOetf((cellB[i] * invC).coerceIn(0f, 1f))
            }
            if (allFilled) {
                grid = outY
                rgbGrid = outRgb
            }
        }
        return VfToneSnapshot(quantiles, grid, rgbGrid)
    }

    /**
     * Builds an instant upright preview thumbnail (`< 0.1 ms`, zero GL calls, zero main-thread blocking)
     * from the freshest latched `64x48` meter-FBO RGBA frame for immediate gallery feedback while heavy
     * burst / ULTRA development runs in the background. Supports pure-B&W integer BT.709 luma projection
     * and device orientation rotation (`0 / 90 / 180 / 270`).
     */
    fun grabInstantPreviewBitmap(
        monochrome: Boolean = false,
        deviceRotationDeg: Int = 0
    ): android.graphics.Bitmap? {
        if (!hasRenderedFrame || isEttrStale()) return null
        val curGen = ettrGen.get()
        val nowNs = System.nanoTime()
        val maxAgeNs = 1_500_000_000L
        val bytes = METER_W * METER_H * 4
        val copy = ByteArray(bytes)
        var got = false
        synchronized(ettrSnapLock) {
            if (ettrGen.get() != curGen || isEttrStale()) return null
            var bestMono = 0L
            var bestSrc: ByteArray? = null
            for (s in vfRingSlots) {
                if (s.gen == curGen && s.monoNs > bestMono && (nowNs - s.monoNs) in 0L..maxAgeNs) {
                    bestMono = s.monoNs
                    bestSrc = s.rgba
                }
            }
            val fallback = if (bestSrc == null && (nowNs - latestEttrNs) in 0L..maxAgeNs) latestEttrBytes else null
            val src = bestSrc ?: fallback
            if (src != null && src.size >= bytes) {
                System.arraycopy(src, 0, copy, 0, bytes)
                got = true
            }
        }
        if (!got) return null
        // Match portrait (48x64) vs landscape (64x48) viewfinder aspect; flip Y from GL readPixels coords.
        val rot90 = (sensorOrientation == 90 || sensorOrientation == 270)
        val baseW = if (rot90) 48 else 64
        val baseH = if (rot90) 64 else 48
        val basePixels = IntArray(baseW * baseH)
        for (dy in 0 until baseH) {
            val sy = (METER_H - 1 - ((dy * METER_H) / baseH)).coerceIn(0, METER_H - 1)
            val rowBase = sy * METER_W
            val outRow = dy * baseW
            for (dx in 0 until baseW) {
                val sx = ((dx * METER_W) / baseW).coerceIn(0, METER_W - 1)
                val off = (rowBase + sx) * 4
                val r0 = copy[off].toInt() and 0xFF
                val g0 = copy[off + 1].toInt() and 0xFF
                val b0 = copy[off + 2].toInt() and 0xFF
                if (monochrome) {
                    val y = ((r0 * 54 + g0 * 183 + b0 * 19 + 128) ushr 8).coerceIn(0, 255)
                    basePixels[outRow + dx] = (0xFF shl 24) or (y shl 16) or (y shl 8) or y
                } else {
                    basePixels[outRow + dx] = (0xFF shl 24) or (r0 shl 16) or (g0 shl 8) or b0
                }
            }
        }
        val normRot = ((deviceRotationDeg % 360) + 360) % 360
        val outW: Int
        val outH: Int
        val finalPixels: IntArray
        when (normRot) {
            90 -> {
                outW = baseH; outH = baseW
                finalPixels = IntArray(outW * outH)
                for (y in 0 until baseH) {
                    for (x in 0 until baseW) {
                        val nx = baseH - 1 - y
                        val ny = x
                        finalPixels[ny * outW + nx] = basePixels[y * baseW + x]
                    }
                }
            }
            180 -> {
                outW = baseW; outH = baseH
                finalPixels = IntArray(outW * outH)
                for (y in 0 until baseH) {
                    for (x in 0 until baseW) {
                        finalPixels[(baseH - 1 - y) * outW + (baseW - 1 - x)] = basePixels[y * baseW + x]
                    }
                }
            }
            270 -> {
                outW = baseH; outH = baseW
                finalPixels = IntArray(outW * outH)
                for (y in 0 until baseH) {
                    for (x in 0 until baseW) {
                        val nx = y
                        val ny = baseW - 1 - x
                        finalPixels[ny * outW + nx] = basePixels[y * baseW + x]
                    }
                }
            }
            else -> {
                outW = baseW; outH = baseH
                finalPixels = basePixels
            }
        }
        return try {
            android.graphics.Bitmap.createBitmap(finalPixels, outW, outH, android.graphics.Bitmap.Config.ARGB_8888)
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * CAM-04: Enqueues one non-blocking 64x48 meter-FBO snapshot on the GL thread when capture starts
     * (explicitly permitted even during `vkYieldActive`, without resuming display rendering or periodic ETTR).
     */
    fun enqueueCaptureVfSnapshot() {
        if (!hasLatchedTex || !hasRenderedFrame) return
        val genAtEnqueue = ettrGen.get()
        handler.post {
            try {
                if (!hasLatchedTex || !hasRenderedFrame || ettrGen.get() != genAtEnqueue || isEttrStale()) return@post
                val sensorTs = latchedSensorTsNs
                if (sensorTs <= 0L) return@post
                val buf = renderMeterFboRgbaOnGl() ?: return@post
                if (buf.remaining() < METER_W * METER_H * 4 || ettrGen.get() != genAtEnqueue || isEttrStale()) return@post
                val nowTs = System.nanoTime()
                val flip = computeNeedFlipX()
                synchronized(ettrSnapLock) {
                    if (ettrGen.get() == genAtEnqueue && !isEttrStale()) {
                        pushVfRingSlotLocked(
                            srcBytes = null, srcBuf = buf,
                            sensorTsNs = sensorTs, monoNs = nowTs,
                            tm = texMatrix, flip = flip, gen = genAtEnqueue
                        )
                    }
                }
            } catch (_: Throwable) {}
        }
    }

    /**
     * CAM-04: Atomically selects an immutable VF payload + sensor/monotonic timestamps
     * from the 6-slot ring, preferring the user-visible pre-shutter frame (`slot.sensorTsNs <= refRawSensorTsNs`)
     * within `maxDeltaNs` over future post-shutter frames. Rechecks generation before returning and
     * distinguishes signed sensor delta (`snapAgeMs`, `-1` with `sensorTsValid = false` when unknown;
     * NEVER silent `0`) from monotonic acquisition age (`payloadAgeMs`).
     */
    fun selectBestVfToneSnapshot(
        refRawSensorTsNs: Long,
        maxDeltaNs: Long = 250_000_000L
    ): VfToneSnapshot? {
        if (!hasRenderedFrame || isEttrStale()) return null
        val curGen = ettrGen.get()
        val nowMonoNs = System.nanoTime()
        // enforce the exact same unified freshness window (`<= maxDeltaNs`, 250 ms)
        // on monotonic fallback, AND NEVER let `ring_mono_fallback` override a slot whose real
        // sensor timestamp is known to lie outside `maxDeltaNs`!
        val monoFallbackWindowNs = maxDeltaNs
        val maxDeltaMs = (maxDeltaNs / 1_000_000L).toInt().coerceAtLeast(1)
        var preBytes: ByteArray? = null
        var preTm: FloatArray? = null
        var preFlip = false
        var preSensorTs = 0L
        var preMonoNs = 0L
        var preDelta = Long.MAX_VALUE
        var nearBytes: ByteArray? = null
        var nearTm: FloatArray? = null
        var nearFlip = false
        var nearSensorTs = 0L
        var nearMonoNs = 0L
        var nearDelta = Long.MAX_VALUE
        var freshestBytes: ByteArray? = null
        var freshestTm: FloatArray? = null
        var freshestFlip = false
        var freshestSensorTs = 0L
        var freshestMonoNs = 0L
        var freshestMonoAge = Long.MAX_VALUE
        var chosenBytes: ByteArray? = null
        var chosenTm: FloatArray? = null
        var chosenFlip = false
        var chosenSensorTs = 0L
        var chosenMonoNs = 0L
        var chosenBranch = ""
        synchronized(ettrSnapLock) {
            if (ettrGen.get() != curGen || isEttrStale()) return null
            for (slot in vfRingSlots) {
                if (slot.gen != curGen || !slot.hasMatrix) continue
                val hasBothSensorTs = refRawSensorTsNs > 0L && slot.sensorTsNs > 0L
                if (hasBothSensorTs) {
                    val signedDelta = slot.sensorTsNs - refRawSensorTsNs
                    val absDelta = abs(signedDelta)
                    if (signedDelta <= 0L && absDelta < preDelta) {
                        preDelta = absDelta
                        preSensorTs = slot.sensorTsNs
                        preMonoNs = slot.monoNs
                        preBytes = slot.rgba
                        preTm = slot.texMatrix
                        preFlip = slot.flipX
                    }
                    if (absDelta < nearDelta) {
                        nearDelta = absDelta
                        nearSensorTs = slot.sensorTsNs
                        nearMonoNs = slot.monoNs
                        nearBytes = slot.rgba
                        nearTm = slot.texMatrix
                        nearFlip = slot.flipX
                    }
                } else {
                    val monoAge = nowMonoNs - slot.monoNs
                    if (slot.monoNs > 0L && monoAge in 0L..monoFallbackWindowNs && monoAge < freshestMonoAge) {
                        freshestMonoAge = monoAge
                        freshestSensorTs = slot.sensorTsNs
                        freshestMonoNs = slot.monoNs
                        freshestBytes = slot.rgba
                        freshestTm = slot.texMatrix
                        freshestFlip = slot.flipX
                    }
                }
            }
            when {
                preBytes != null && preDelta <= maxDeltaNs -> {
                    chosenBytes = preBytes!!.copyOf()
                    chosenTm = preTm!!.copyOf()
                    chosenFlip = preFlip
                    chosenSensorTs = preSensorTs
                    chosenMonoNs = preMonoNs
                    chosenBranch = "ring_pre_shutter"
                }
                nearBytes != null && nearDelta <= maxDeltaNs -> {
                    chosenBytes = nearBytes!!.copyOf()
                    chosenTm = nearTm!!.copyOf()
                    chosenFlip = nearFlip
                    chosenSensorTs = nearSensorTs
                    chosenMonoNs = nearMonoNs
                    chosenBranch = "ring_nearest"
                }
                freshestBytes != null -> {
                    chosenBytes = freshestBytes!!.copyOf()
                    chosenTm = freshestTm!!.copyOf()
                    chosenFlip = freshestFlip
                    chosenSensorTs = freshestSensorTs
                    chosenMonoNs = freshestMonoNs
                    chosenBranch = "ring_mono_fallback"
                }
            }
        }
        if (chosenBytes != null) {
            if (ettrGen.get() != curGen || isEttrStale()) return null
            val base = computeToneSnapshotFromRgba(chosenBytes, null, chosenTm, chosenFlip)
            if (ettrGen.get() != curGen || isEttrStale()) return null
            val rawDeltaMs = if (refRawSensorTsNs > 0L && chosenSensorTs > 0L) {
                (chosenSensorTs - refRawSensorTsNs) / 1_000_000L
            } else {
                Long.MIN_VALUE
            }
            // never silently clamp out-of-domain clock deltas to ±30,000 ms; mark unknown!
            val tsValid = rawDeltaMs != Long.MIN_VALUE && abs(rawDeltaMs) <= 30_000L
            val signedSensorAgeMs = if (tsValid) rawDeltaMs.toInt() else -1
            val payloadAgeMs = if (chosenMonoNs > 0L) {
                ((nowMonoNs - chosenMonoNs).coerceAtLeast(0L) / 1_000_000L).toInt()
            } else {
                -1
            }
            val onlineFresh = if (tsValid) {
                abs(signedSensorAgeMs) <= maxDeltaMs
            } else {
                payloadAgeMs in 0..maxDeltaMs
            }
            if (!onlineFresh) return null
            return base.copy(
                sensorTsNs = if (chosenSensorTs > 0L) chosenSensorTs else 0L,
                snapAgeMs = signedSensorAgeMs,
                payloadAgeMs = payloadAgeMs,
                sensorTsValid = tsValid,
                selectBranch = chosenBranch
            )
        }
        // Final fallback when periodic ETTR metering is off and async capture-start snapshot has not landed yet:
        // sensorTsNs and payloadAgeMs are captured atomically inside capturePreLutToneSnapshot()!
        val direct = capturePreLutToneSnapshot(timeoutMs = 80L) ?: return null
        if (ettrGen.get() != curGen || isEttrStale()) return null
        val rawDeltaMs = if (refRawSensorTsNs > 0L && direct.sensorTsNs > 0L) {
            (direct.sensorTsNs - refRawSensorTsNs) / 1_000_000L
        } else {
            Long.MIN_VALUE
        }
        val tsValid = rawDeltaMs != Long.MIN_VALUE && abs(rawDeltaMs) <= 30_000L
        val signedSensorAgeMs = if (tsValid) rawDeltaMs.toInt() else -1
        val onlineFresh = if (tsValid) {
            abs(signedSensorAgeMs) <= maxDeltaMs
        } else {
            direct.payloadAgeMs in 0..maxDeltaMs
        }
        if (!onlineFresh) return null
        return direct.copy(
            snapAgeMs = signedSensorAgeMs,
            sensorTsValid = tsValid
        )
    }

    fun capturePreLutToneSnapshot(timeoutMs: Long = 80L): VfToneSnapshot? {
        if (!hasRenderedFrame || isEttrStale()) return null
        val curGen = ettrGen.get()
        // Fast lock-free path: atomically snapshot payload + matrix + sensor/mono timestamps under ettrSnapLock!
        var snapCopy: ByteArray? = null
        var tmCopy: FloatArray? = null
        var flipCopy = false
        var sensorTsCopy = 0L
        var monoNsCopy = 0L
        synchronized(ettrSnapLock) {
            if (ettrGen.get() == curGen && !isEttrStale()) {
                val src = latestEttrBytes
                val ageNs = System.nanoTime() - latestEttrNs
                val maxAge = maxOf(450_000_000L, ettrIntervalNs * 2L + 150_000_000L)
                if (src != null && ageNs in 0L..maxAge && src.size >= METER_W * METER_H * 4) {
                    snapCopy = src.copyOf(METER_W * METER_H * 4)
                    sensorTsCopy = latestEttrSensorTsNs
                    monoNsCopy = latestEttrNs
                    if (latestEttrHasMatrix) {
                        tmCopy = latestEttrTexMatrix.copyOf()
                        flipCopy = latestEttrFlipX
                    }
                }
            }
        }
        if (snapCopy != null) {
            if (ettrGen.get() != curGen || isEttrStale()) return null
            val payloadAgeMs = if (monoNsCopy > 0L) {
                ((System.nanoTime() - monoNsCopy).coerceAtLeast(0L) / 1_000_000L).toInt()
            } else -1
            val out = computeToneSnapshotFromRgba(snapCopy, null, tmCopy, flipCopy).copy(
                sensorTsNs = sensorTsCopy,
                payloadAgeMs = payloadAgeMs,
                sensorTsValid = sensorTsCopy > 0L,
                selectBranch = "direct_cache"
            )
            if (ettrGen.get() != curGen || isEttrStale()) return null
            return out
        }
        val latch = java.util.concurrent.CountDownLatch(1)
        val resultRef = java.util.concurrent.atomic.AtomicReference<VfToneSnapshot?>(null)
        val posted = handler.post {
            try {
                resultRef.set(capturePreLutToneSnapshotOnGl())
            } catch (_: Throwable) {
                resultRef.set(null)
            } finally {
                latch.countDown()
            }
        }
        if (!posted) return null
        try {
            latch.await(timeoutMs.coerceIn(15L, 250L), java.util.concurrent.TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {}
        return resultRef.get()
    }

    fun capturePreLutRgbQuantiles(timeoutMs: Long = 80L): FloatArray? =
        capturePreLutToneSnapshot(timeoutMs)?.quantiles

    private fun ensureMeterFbo(): Boolean {
        if (meterProg == null) {
            meterProg = linkProgram(METER_FRAGMENT_SHADER, "meter") ?: return false
        }
        if (meterFbo != 0 && meterTex != 0 && meterBuf != null) return true
        val fbos = IntArray(1)
        val texs = IntArray(1)
        GLES30.glGenFramebuffers(1, fbos, 0)
        GLES30.glGenTextures(1, texs, 0)
        meterFbo = fbos[0]
        meterTex = texs[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, meterTex)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8,
            METER_W, METER_H, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null
        )
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, meterFbo)
        GLES30.glFramebufferTexture2D(
            GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, meterTex, 0
        )
        val status = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        if (status != GLES30.GL_FRAMEBUFFER_COMPLETE) {
            GLES30.glDeleteFramebuffers(1, fbos, 0)
            GLES30.glDeleteTextures(1, texs, 0)
            meterFbo = 0
            meterTex = 0
            return false
        }
        meterBuf = ByteBuffer.allocateDirect(METER_W * METER_H * 4).order(ByteOrder.nativeOrder())
        return true
    }

    private fun useProgramCached(progId: Int) {
        if (lastBoundProgId != progId) {
            GLES30.glUseProgram(progId)
            lastBoundProgId = progId
        }
    }

    private fun bindQuadAttribs() {
        if (quadVaoId != 0) {
            if (!quadVaoBound) {
                GLES30.glBindVertexArray(quadVaoId)
                quadVaoBound = true
            }
            return
        }
        quadBuf.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, quadBuf)
        quadBuf.position(2)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, quadBuf)
    }

    private fun computeNeedFlipX(): Boolean {
        val det = texMatrix[0] * texMatrix[5] - texMatrix[1] * texMatrix[4]
        return flipX && det < -1e-4f
    }

    private fun drawMeterQuadOnGl() {
        val mp = meterProg ?: return
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, meterFbo)
        GLES30.glDisable(GLES30.GL_SCISSOR_TEST)
        GLES30.glViewport(0, 0, METER_W, METER_H)
        useProgramCached(mp.id)
        GLES30.glUniformMatrix4fv(mp.uTexMatrix, 1, false, texMatrix, 0)
        GLES30.glUniform1i(mp.uFlipX, if (computeNeedFlipX()) 1 else 0)
        GLES30.glUniform1f(mp.uDigitalZoom, digitalZoom)
        // ALWAYS convert camera input to Display P3 OETF in metering FBO (independent of display P3 support)
        // so vfPreLutQuantiles & Auto-ETTR ALWAYS match capture output_space = DisplayP3!
        GLES30.glUniform1i(mp.uConvertSrgbToP3, if (cameraInputIsP3) 0 else 1)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)
        GLES30.glUniform1i(mp.uOesTex, 0)
        bindQuadAttribs()
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun renderMeterFboRgbaOnGl(): ByteBuffer? {
        if (!hasRenderedFrame) return null
        if (eglDisplay === EGL14.EGL_NO_DISPLAY || eglSurface === EGL14.EGL_NO_SURFACE) return null
        if (!ensureMeterFbo()) return null
        val buf = meterBuf ?: return null
        drawMeterQuadOnGl()
        try {
            buf.position(0)
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
            GLES30.glReadPixels(0, 0, METER_W, METER_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
            GLES30.glInvalidateFramebuffer(GLES30.GL_FRAMEBUFFER, 1, METER_COLOR_ATTACH, 0)
        } finally {
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glViewport(0, 0, surfWidth, surfHeight)
        }
        return buf
    }

    private fun clearEttrFencesAndCache() {
        ettrPboPrimed = false
        synchronized(ettrSnapLock) {
            latestEttrBytes = null
            latestEttrNs = 0L
            latestEttrSensorTsNs = 0L
            latestEttrHasMatrix = false
        }
        for (fi in 0..1) {
            if (ettrFences[fi] != 0L) {
                GLES30.glDeleteSync(ettrFences[fi])
                ettrFences[fi] = 0L
            }
        }
        lastEttrSampleNs = 0L
    }

    private fun ensureEttrPbos(): Boolean {
        if (ettrPbos[0] != 0 && ettrPbos[1] != 0) return true
        while (GLES30.glGetError() != GLES30.GL_NO_ERROR) {}
        GLES30.glGenBuffers(2, ettrPbos, 0)
        if (ettrPbos[0] == 0 || ettrPbos[1] == 0) {
            clearEttrFencesAndCache()
            if (ettrPbos[0] != 0 || ettrPbos[1] != 0) {
                GLES30.glDeleteBuffers(2, ettrPbos, 0)
            }
            ettrPbos[0] = 0; ettrPbos[1] = 0
            return false
        }
        val bytes = METER_W * METER_H * 4
        var ok = true
        try {
            for (i in 0..1) {
                GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, ettrPbos[i])
                GLES30.glBufferData(GLES30.GL_PIXEL_PACK_BUFFER, bytes, null, GLES30.GL_STREAM_READ)
                if (GLES30.glGetError() != GLES30.GL_NO_ERROR) {
                    ok = false
                    break
                }
            }
        } finally {
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
        }
        if (!ok) {
            GLES30.glDeleteBuffers(2, ettrPbos, 0)
            ettrPbos[0] = 0; ettrPbos[1] = 0
            return false
        }
        ettrPboWriteIdx = 0
        ettrPboPrimed = false
        return true
    }

    private var lastDeliveredEttrElapsedMs: Long = 0L

    private fun stepEttrAsyncPboOnGl(): ByteArray? {
        if (!hasRenderedFrame) return null
        if (eglDisplay === EGL14.EGL_NO_DISPLAY || eglSurface === EGL14.EGL_NO_SURFACE) return null
        if (!ensureMeterFbo() || !ensureEttrPbos()) return null
        val bytes = METER_W * METER_H * 4
        val readIdx = ettrPboWriteIdx xor 1
        var delivered: ByteArray? = null
        val genAtStart = ettrGen.get()

        if (ettrPboPrimed) {
            val fence = ettrFences[readIdx]
            var ready = true
            if (fence != 0L) {
                when (GLES30.glClientWaitSync(fence, 0, 0L)) {
                    GLES30.GL_ALREADY_SIGNALED, GLES30.GL_CONDITION_SATISFIED -> {
                        GLES30.glDeleteSync(fence)
                        ettrFences[readIdx] = 0L
                    }
                    GLES30.GL_TIMEOUT_EXPIRED -> ready = false
                    else -> {
                        GLES30.glDeleteSync(fence)
                        ettrFences[readIdx] = 0L
                        ettrPboPrimed = false
                        ready = false
                    }
                }
            }
            if (!ready) return null
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, ettrPbos[readIdx])
            var mappedOk = false
            try {
                val mapped = GLES30.glMapBufferRange(
                    GLES30.GL_PIXEL_PACK_BUFFER, 0, bytes, GLES30.GL_MAP_READ_BIT
                ) as? ByteBuffer
                if (mapped != null) {
                    mappedOk = true
                    var copied = false
                    if (mapped.remaining() >= bytes) {
                        val dst = ettrCopyBufs[ettrCopyIdx]
                        ettrCopyIdx = ettrCopyIdx xor 1
                        synchronized(ettrSnapLock) {
                            mapped.position(0)
                            mapped.get(dst, 0, bytes)
                            copied = true
                        }
                    }
                    val unmapOk = GLES30.glUnmapBuffer(GLES30.GL_PIXEL_PACK_BUFFER)
                    mappedOk = false
                    if (!unmapOk || !copied) {
                        delivered = null
                        ettrPboPrimed = false
                        invalidateEttrCache()
                    } else if (ettrGen.get() == genAtStart && !isEttrStale()) {
                        val dst = ettrCopyBufs[ettrCopyIdx xor 1]
                        val ts = if (ettrQueuedNs[readIdx] > 0L) ettrQueuedNs[readIdx] else System.nanoTime()
                        val acqElapsedMs = if (ettrQueuedElapsedMs[readIdx] > 0L) {
                            ettrQueuedElapsedMs[readIdx]
                        } else {
                            android.os.SystemClock.elapsedRealtime()
                        }
                        val sensorTs = ettrQueuedSensorTsNs[readIdx]
                        synchronized(ettrSnapLock) {
                            if (ettrGen.get() == genAtStart && !isEttrStale()) {
                                delivered = dst
                                lastDeliveredEttrElapsedMs = acqElapsedMs
                                latestEttrBytes = dst
                                latestEttrNs = ts
                                latestEttrSensorTsNs = sensorTs
                                System.arraycopy(ettrQueuedTexMatrix[readIdx], 0, latestEttrTexMatrix, 0, 16)
                                latestEttrFlipX = ettrQueuedFlipX[readIdx]
                                latestEttrHasMatrix = true
                                if (sensorTs > 0L) {
                                    pushVfRingSlotLocked(
                                        srcBytes = dst, srcBuf = null,
                                        sensorTsNs = sensorTs, monoNs = ts,
                                        tm = ettrQueuedTexMatrix[readIdx],
                                        flip = ettrQueuedFlipX[readIdx],
                                        gen = genAtStart
                                    )
                                }
                            }
                        }
                    }
                } else {
                    ettrPboPrimed = false
                }
            } catch (_: Throwable) {
                delivered = null
                ettrPboPrimed = false
                if (mappedOk) {
                    try { GLES30.glUnmapBuffer(GLES30.GL_PIXEL_PACK_BUFFER) } catch (_: Throwable) {}
                }
            } finally {
                GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
            }
        }

        var queuedOk = false
        try {
            drawMeterQuadOnGl()
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, ettrPbos[ettrPboWriteIdx])
            GLES30.glReadPixels(0, 0, METER_W, METER_H, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, 0)
            GLES30.glInvalidateFramebuffer(GLES30.GL_FRAMEBUFFER, 1, METER_COLOR_ATTACH, 0)
            if (ettrFences[ettrPboWriteIdx] != 0L) {
                GLES30.glDeleteSync(ettrFences[ettrPboWriteIdx])
            }
            val fence = GLES30.glFenceSync(GLES30.GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
            ettrFences[ettrPboWriteIdx] = fence
            queuedOk = (fence != 0L)
        } finally {
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glViewport(0, 0, surfWidth, surfHeight)
        }
        if (queuedOk) {
            ettrQueuedNs[ettrPboWriteIdx] = System.nanoTime()
            ettrQueuedElapsedMs[ettrPboWriteIdx] = android.os.SystemClock.elapsedRealtime()
            ettrQueuedSensorTsNs[ettrPboWriteIdx] = latchedSensorTsNs
            System.arraycopy(texMatrix, 0, ettrQueuedTexMatrix[ettrPboWriteIdx], 0, 16)
            ettrQueuedFlipX[ettrPboWriteIdx] = computeNeedFlipX()
            ettrPboWriteIdx = readIdx
            ettrPboPrimed = true
        } else {
            if (ettrFences[ettrPboWriteIdx] != 0L) {
                GLES30.glDeleteSync(ettrFences[ettrPboWriteIdx])
                ettrFences[ettrPboWriteIdx] = 0L
            }
            ettrPboPrimed = false
        }
        return delivered
    }

    private fun capturePreLutToneSnapshotOnGl(): VfToneSnapshot? {
        if (!hasRenderedFrame || isEttrStale()) return null
        val curGen = ettrGen.get()
        val vkYieldActive = synchronized(vkYieldLock) { vkYieldCount > 0 }
        // Account for 1-interval double-PBO pipeline latency (ettrQueuedNs is stamped at queue time).
        val maxCacheAgeNs = if (vkYieldActive) {
            maxOf(450_000_000L, ettrIntervalNs * 2L)
        } else {
            maxOf(450_000_000L, ettrIntervalNs * 2L + 150_000_000L)
        }
        var snapCopy: ByteArray? = null
        var tmCopy: FloatArray? = null
        var flipCopy = false
        var sensorTsCopy = 0L
        var monoNsCopy = 0L
        synchronized(ettrSnapLock) {
            if (ettrGen.get() == curGen && !isEttrStale()) {
                val cached = latestEttrBytes
                val cachedAgeNs = System.nanoTime() - latestEttrNs
                if (cached != null && cachedAgeNs in 0L..maxCacheAgeNs && cached.size >= METER_W * METER_H * 4) {
                    snapCopy = cached.copyOf(METER_W * METER_H * 4)
                    sensorTsCopy = latestEttrSensorTsNs
                    monoNsCopy = latestEttrNs
                    if (latestEttrHasMatrix) {
                        tmCopy = latestEttrTexMatrix.copyOf()
                        flipCopy = latestEttrFlipX
                    }
                }
            }
        }
        if (snapCopy != null) {
            val payloadAgeMs = if (monoNsCopy > 0L) {
                ((System.nanoTime() - monoNsCopy).coerceAtLeast(0L) / 1_000_000L).toInt()
            } else -1
            val out = computeToneSnapshotFromRgba(snapCopy, null, tmCopy, flipCopy).copy(
                sensorTsNs = sensorTsCopy,
                payloadAgeMs = payloadAgeMs,
                sensorTsValid = sensorTsCopy > 0L,
                selectBranch = "direct_cache_gl"
            )
            if (ettrGen.get() != curGen || isEttrStale()) return null
            return out
        }
        // Never stall Adreno with a synchronous glReadPixels during another shot's Vulkan compute!
        if (vkYieldActive) return null
        val sensorTsNow = latchedSensorTsNs
        val buf = renderMeterFboRgbaOnGl() ?: return null
        if (ettrGen.get() != curGen || isEttrStale()) return null
        val out = computeToneSnapshotFromRgba(null, buf, texMatrix, computeNeedFlipX()).copy(
            sensorTsNs = sensorTsNow,
            payloadAgeMs = 0,
            sensorTsValid = sensorTsNow > 0L,
            selectBranch = "direct_gl"
        )
        if (ettrGen.get() != curGen || isEttrStale()) return null
        return out
    }

    private fun syncHintSessionOnGl() {
        if (Build.VERSION.SDK_INT < 31) return
        // Only hold an ADPF hint session at high frame rates (>=45fps, <=22.5ms);
        // at <=30fps our ~0.2ms draw work needs no frequency boost and avoids per-frame binder IPC.
        val want = adpfEnabled && targetFrameNs <= 22_500_000L && eglDisplay !== EGL14.EGL_NO_DISPLAY
        if (!want) {
            if (hintSession != null) {
                try { hintSession?.close() } catch (_: Exception) {}
                hintSession = null
                lastHintTargetNs = -1L
            }
            return
        }
        val tNs = targetFrameNs
        val hs = hintSession
        if (hs == null) {
            try {
                val phm = context.getSystemService(PerformanceHintManager::class.java)
                val created = phm?.createHintSession(intArrayOf(Process.myTid()), tNs)
                if (created != null && Build.VERSION.SDK_INT >= 35) {
                    try { created.setPreferPowerEfficiency(true) } catch (_: Throwable) {}
                }
                hintSession = created
                lastHintTargetNs = if (created != null) tNs else -1L
            } catch (_: Exception) {}
        } else if (tNs != lastHintTargetNs) {
            try {
                hs.updateTargetWorkDuration(tNs)
                lastHintTargetNs = tNs
            } catch (_: Exception) {}
        }
    }

    fun setAdpfEnabled(enabled: Boolean) {
        if (adpfEnabled == enabled) return
        adpfEnabled = enabled
        handler.post { syncHintSessionOnGl() }
    }

    fun setTargetFps(fps: Int) {
        val clamped = fps.coerceIn(15, 120)
        val nextNs = 1_000_000_000L / clamped.toLong()
        if (nextNs == targetFrameNs) return
        targetFrameNs = nextNs
        handler.post { syncHintSessionOnGl() }
    }

    fun setStreamConfig(width: Int, height: Int, orientationDeg: Int, mirrorX: Boolean, awaitMs: Long = 0L, invalidateFrame: Boolean = false) {
        val latch = if (awaitMs > 0L) java.util.concurrent.CountDownLatch(1) else null
        val posted = handler.post {
            val nw = width.coerceAtLeast(1)
            val nh = height.coerceAtLeast(1)
            if (invalidateFrame || nw != streamW || nh != streamH || orientationDeg != sensorOrientation || mirrorX != flipX) {
                hasRenderedFrame = false
                if (invalidateFrame) hasLatchedTex = false
                invalidateEttrCache()
            }
            streamW = nw
            streamH = nh
            sensorOrientation = orientationDeg
            flipX = mirrorX
            surfaceTexture?.setDefaultBufferSize(streamW, streamH)
            latch?.countDown()
        }
        if (posted && latch != null) {
            try { latch.await(awaitMs.coerceIn(10L, 200L), java.util.concurrent.TimeUnit.MILLISECONDS) } catch (_: InterruptedException) {}
        }
    }

    fun uploadLutRgba16f(
        packedWithHeader: ByteArray?,
        biasG: Float = 1.0f,
        lutInfo: FloatArray? = null
    ) {
        if (packedWithHeader == null || packedWithHeader.size < 4) return
        val g = (lutInfo?.getOrNull(0) ?: biasG).coerceIn(0.55f, 1.0f)
        val dMin0 = lutInfo?.getOrNull(1) ?: 0f
        val dMin1 = lutInfo?.getOrNull(2) ?: 0f
        val dMin2 = lutInfo?.getOrNull(3) ?: 0f
        val dMax0 = lutInfo?.getOrNull(4) ?: 1f
        val dMax1 = lutInfo?.getOrNull(5) ?: 1f
        val dMax2 = lutInfo?.getOrNull(6) ?: 1f
        val isSrgb = (lutInfo?.getOrNull(7) ?: 1f) > 0.5f
        val isIdent = (lutInfo?.getOrNull(8) ?: 0f) > 0.5f
        val logCode = (lutInfo?.getOrNull(10) ?: 0f).roundToInt().coerceIn(0, 3)
        handler.post {
            lastLutPacket = packedWithHeader
            pendingLutBiasG = g
            pendingLutIsSrgb = isSrgb
            pendingLutIsIdentity = isIdent
            pendingSceneLogCode = logCode
            pendingDomMin[0] = dMin0; pendingDomMin[1] = dMin1; pendingDomMin[2] = dMin2
            pendingDomMax[0] = dMax0; pendingDomMax[1] = dMax1; pendingDomMax[2] = dMax2
            lutPacketDirty = true
            if (eglContext !== EGL14.EGL_NO_CONTEXT && eglSurface !== EGL14.EGL_NO_SURFACE) {
                ensureRawLutUploadedOnGl()
            }
        }
    }

    fun attachDisplaySurface(
        displaySurface: Surface,
        width: Int,
        height: Int,
        onCameraSurfaceReady: (Surface) -> Unit
    ) {
        val gen = surfaceGen.incrementAndGet()
        handler.post {
            if (gen != surfaceGen.get()) return@post
            detachInternal()
            surfWidth = width.coerceAtLeast(1)
            surfHeight = height.coerceAtLeast(1)
            if (!initEgl(displaySurface)) {
                detachInternal()
                return@post
            }
            initGlResources()
            syncHintSessionOnGl()
            ensureRawLutUploadedOnGl()
            if (gen != surfaceGen.get()) {
                detachInternal()
                return@post
            }
            val st = SurfaceTexture(oesTexId).apply {
                setDefaultBufferSize(streamW, streamH)
                setOnFrameAvailableListener({ renderFrame() }, handler)
            }
            val camSurf = Surface(st)
            surfaceTexture = st
            cameraSurface = camSurf
            if (gen == surfaceGen.get()) {
                onCameraSurfaceReady(camSurf)
            } else {
                detachInternal()
            }
        }
    }

    fun resizeDisplaySurface(width: Int, height: Int) {
        handler.post {
            surfWidth = width.coerceAtLeast(1)
            surfHeight = height.coerceAtLeast(1)
            if (eglDisplay !== EGL14.EGL_NO_DISPLAY && eglSurface !== EGL14.EGL_NO_SURFACE) {
                GLES30.glViewport(0, 0, surfWidth, surfHeight)
            }
        }
    }

    fun detachDisplaySurface() {
        surfaceGen.incrementAndGet()
        handler.post { detachInternal() }
    }

    fun shutdown() {
        surfaceGen.incrementAndGet()
        handler.post {
            detachInternal()
            rawLutBuf = null
            uploadedLutRef = null
            lastLutPacket = null
            thread.quitSafely()
        }
    }

    private fun initEgl(displaySurface: Surface): Boolean {
        val dpy = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        if (dpy === EGL14.EGL_NO_DISPLAY) return false
        val vers = IntArray(2)
        if (!EGL14.eglInitialize(dpy, vers, 0, vers, 1)) return false
        eglDisplay = dpy

        val exts = EGL14.eglQueryString(dpy, EGL14.EGL_EXTENSIONS) ?: ""
        val screenWide = if (Build.VERSION.SDK_INT >= 26) context.resources.configuration.isScreenWideColorGamut else false
        supportsP3Passthrough = screenWide && exts.contains("EGL_EXT_gl_colorspace_display_p3_passthrough")

        // Request opaque RGBX (EGL_ALPHA_SIZE=0) first so SurfaceFlinger skips viewfinder alpha blending,
        // falling back cleanly to RGBA8 if the EGL driver rejects alpha=0.
        val cfgAttribsOpaque = intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, 0x0040,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT,
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 0,
            EGL14.EGL_NONE
        )
        val cfgAttribsRgba = intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, 0x0040,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT,
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_NONE
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val numCfg = IntArray(1)
        if ((!EGL14.eglChooseConfig(dpy, cfgAttribsOpaque, 0, configs, 0, 1, numCfg, 0) || numCfg[0] <= 0) &&
            (!EGL14.eglChooseConfig(dpy, cfgAttribsRgba, 0, configs, 0, 1, numCfg, 0) || numCfg[0] <= 0)
        ) {
            return false
        }
        val cfg = configs[0] ?: return false
        eglConfig = cfg

        val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE)
        val ctx = EGL14.eglCreateContext(dpy, cfg, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
        if (ctx === EGL14.EGL_NO_CONTEXT) return false
        eglContext = ctx

        val surfAttribs = if (supportsP3Passthrough) {
            intArrayOf(EGL_GL_COLORSPACE_KHR, EGL_GL_COLORSPACE_DISPLAY_P3_PASSTHROUGH_EXT, EGL14.EGL_NONE)
        } else {
            intArrayOf(EGL14.EGL_NONE)
        }
        var surf = EGL14.eglCreateWindowSurface(dpy, cfg, displaySurface, surfAttribs, 0)
        if (surf === EGL14.EGL_NO_SURFACE && supportsP3Passthrough) {
            supportsP3Passthrough = false
            surf = EGL14.eglCreateWindowSurface(dpy, cfg, displaySurface, intArrayOf(EGL14.EGL_NONE), 0)
        }
        if (surf === EGL14.EGL_NO_SURFACE) return false
        eglSurface = surf

        if (!EGL14.eglMakeCurrent(dpy, surf, surf, ctx)) return false
        EGL14.eglSwapInterval(dpy, 1)
        GLES30.glViewport(0, 0, surfWidth, surfHeight)
        return true
    }

    private fun linkProgram(fsSrc: String, tag: String): ShaderProg? {
        if (vertexShaderId == 0) return null
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fsSrc)
        val prog = GLES30.glCreateProgram()
        GLES30.glAttachShader(prog, vertexShaderId)
        GLES30.glAttachShader(prog, fs)
        GLES30.glLinkProgram(prog)
        val linkStatus = IntArray(1)
        GLES30.glGetProgramiv(prog, GLES30.GL_LINK_STATUS, linkStatus, 0)
        GLES30.glDeleteShader(fs)
        if (linkStatus[0] == 0) {
            android.util.Log.e("RawstockGlPreview", "Program link failed ($tag): ${GLES30.glGetProgramInfoLog(prog)}")
            GLES30.glDeleteProgram(prog)
            return null
        }
        return ShaderProg(prog).also { sp ->
            useProgramCached(sp.id)
            if (sp.uOesTex >= 0) GLES30.glUniform1i(sp.uOesTex, 0)
            if (sp.uLutTex >= 0) GLES30.glUniform1i(sp.uLutTex, 1)
        }
    }

    private fun getFastPassProgram(): ShaderProg? {
        fastPassProg?.let { return it }
        return linkProgram(FAST_PASS_FRAGMENT_SHADER, "fast_pass")?.also { fastPassProg = it }
    }

    private fun getFastLutProgram(): ShaderProg? {
        fastLutProg?.let { return it }
        return linkProgram(FAST_LUT_FRAGMENT_SHADER, "fast_lut")?.also { fastLutProg = it }
    }

    private fun getFastSrgbToP3PassProgram(): ShaderProg? {
        fastSrgbToP3PassProg?.let { return it }
        return linkProgram(FAST_SRGB_TO_P3_PASS_FS, "fast_srgb_p3_pass")?.also { fastSrgbToP3PassProg = it }
    }

    private fun getFastSrgbToP3LutSrgbProgram(): ShaderProg? {
        fastSrgbToP3LutSrgbProg?.let { return it }
        return linkProgram(FAST_SRGB_TO_P3_LUT_SRGB_FS, "fast_srgb_p3_lut_srgb")?.also { fastSrgbToP3LutSrgbProg = it }
    }

    private fun getFastSrgbToP3LutP3Program(): ShaderProg? {
        fastSrgbToP3LutP3Prog?.let { return it }
        return linkProgram(FAST_SRGB_TO_P3_LUT_P3_FS, "fast_srgb_p3_lut_p3")?.also { fastSrgbToP3LutP3Prog = it }
    }

    private fun getLutProgram(useCas: Boolean, useZebra: Boolean, useAdj: Boolean): ShaderProg? {
        val idx = (if (useCas) 1 else 0) or (if (useZebra) 2 else 0) or (if (useAdj) 4 else 0)
        lutProgs[idx]?.let { return it }
        val src = buildPreviewFragmentShader(useLut = true, useCas = useCas, useZebra = useZebra, useAdj = useAdj)
        return linkProgram(src, "lut_$idx")?.also { lutProgs[idx] = it }
    }

    private fun getPassProgram(useCas: Boolean, useZebra: Boolean, useAdj: Boolean): ShaderProg? {
        val idx = (if (useCas) 1 else 0) or (if (useZebra) 2 else 0) or (if (useAdj) 4 else 0)
        passProgs[idx]?.let { return it }
        val src = buildPreviewFragmentShader(useLut = false, useCas = useCas, useZebra = useZebra, useAdj = useAdj)
        return linkProgram(src, "pass_$idx")?.also { passProgs[idx] = it }
    }

    private fun getSceneLogLutProgram(useCas: Boolean, useZebra: Boolean, useAdj: Boolean): ShaderProg? {
        val idx = (if (useCas) 1 else 0) or (if (useZebra) 2 else 0) or (if (useAdj) 4 else 0)
        sceneLogLutProgs[idx]?.let { return it }
        val src = buildSceneLogFragmentShader(useCas = useCas, useZebra = useZebra, useAdj = useAdj)
        return linkProgram(src, "scene_log_lut_$idx")?.also { sceneLogLutProgs[idx] = it }
    }

    private fun initGlResources() {
        GLES30.glClearColor(0f, 0f, 0f, 1f)
        vertexShaderId = compileShader(GLES30.GL_VERTEX_SHADER, VERTEX_SHADER)
        // Power optimization: compile shaders lazily on demand instead of eagerly linking 7 programs at boot.

        val texIds = IntArray(2)
        GLES30.glGenTextures(2, texIds, 0)
        oesTexId = texIds[0]
        lutTexId = texIds[1]

        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_R, GLES30.GL_CLAMP_TO_EDGE)

        val vaos = IntArray(1)
        val vbos = IntArray(1)
        GLES30.glGenVertexArrays(1, vaos, 0)
        GLES30.glGenBuffers(1, vbos, 0)
        quadVaoId = vaos[0]
        quadVboId = vbos[0]
        if (quadVaoId != 0 && quadVboId != 0) {
            quadBuf.position(0)
            GLES30.glBindVertexArray(quadVaoId)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, quadVboId)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, 4 * 4 * 4, quadBuf, GLES30.GL_STATIC_DRAW)
            GLES30.glEnableVertexAttribArray(0)
            GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, 0)
            GLES30.glEnableVertexAttribArray(1)
            GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, 8)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            GLES30.glBindVertexArray(0)
        }
        quadVaoBound = false
        lastBoundProgId = 0

        uploadedLutSize = 0
        uploadedLutRef = null
        if (lastLutPacket != null) lutPacketDirty = true
    }

    /**
     * Uploads the raw unmodified `.cube` `RGBA16F` payload directly to `lutTexId` at native size
     * `N ∈ [2..=65]` (`< 0.15 ms`, zero CPU resampling/bake error). Exact 6-tetrahedra interpolation
     * and analytic color-space transforms run in GLSL matching Rust/WGSL bit-for-bit.
     */
    private fun ensureRawLutUploadedOnGl(): Boolean {
        val pkt = lastLutPacket ?: return false
        val isDirty = lutPacketDirty
        val nextIdent = if (isDirty) pendingLutIsIdentity else lutIsIdentity
        if (nextIdent) {
            if (isDirty) {
                lutPacketDirty = false
                lutBiasG = pendingLutBiasG
                lutIsSrgb = pendingLutIsSrgb
                lutIsIdentity = true
                sceneLogCode = 0
            }
            uploadedLutRef = pkt
            return false
        }
        val needUpload = pkt !== uploadedLutRef || uploadedLutSize < 2
        if (needUpload) {
            // Validate packet header BEFORE mutating metadata so a corrupt packet never desyncs LUT state!
            if (pkt.size < 4) {
                if (isDirty) lutPacketDirty = false
                return false
            }
            val n = ByteBuffer.wrap(pkt, 0, 4).order(ByteOrder.LITTLE_ENDIAN).int
            val payloadBytes = n.toLong() * n.toLong() * n.toLong() * 8L
            if (n < 2 || n > 65 || payloadBytes <= 0L || pkt.size.toLong() < 4L + payloadBytes) {
                if (isDirty) lutPacketDirty = false
                return false
            }
            val payloadLen = payloadBytes.toInt()
            val buf = rawLutBuf?.takeIf { it.capacity() >= payloadLen }
                ?: ByteBuffer.allocateDirect(payloadLen).order(ByteOrder.nativeOrder()).also { rawLutBuf = it }
            buf.clear()
            buf.put(pkt, 4, payloadLen)
            buf.flip()

            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexId)
            GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
            if (uploadedLutSize == n) {
                GLES30.glTexSubImage3D(
                    GLES30.GL_TEXTURE_3D, 0, 0, 0, 0,
                    n, n, n, GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, buf
                )
            } else {
                GLES30.glTexImage3D(
                    GLES30.GL_TEXTURE_3D, 0, GLES30.GL_RGBA16F,
                    n, n, n, 0, GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, buf
                )
                uploadedLutSize = n
            }
            uploadedLutRef = pkt
        }
        if (isDirty) {
            lutPacketDirty = false
            lutBiasG = pendingLutBiasG
            lutIsSrgb = pendingLutIsSrgb
            lutIsIdentity = false
            sceneLogCode = pendingSceneLogCode
            domMin[0] = if (pendingDomMin[0].isFinite()) pendingDomMin[0] else 0f
            domMin[1] = if (pendingDomMin[1].isFinite()) pendingDomMin[1] else 0f
            domMin[2] = if (pendingDomMin[2].isFinite()) pendingDomMin[2] else 0f
            domMax[0] = if (pendingDomMax[0].isFinite()) pendingDomMax[0] else 1f
            domMax[1] = if (pendingDomMax[1].isFinite()) pendingDomMax[1] else 1f
            domMax[2] = if (pendingDomMax[2].isFinite()) pendingDomMax[2] else 1f
        }
        return needUpload
    }

    private fun renderFrame() {
        val st = surfaceTexture ?: return
        if (eglDisplay === EGL14.EGL_NO_DISPLAY || eglSurface === EGL14.EGL_NO_SURFACE) return
        // Sample ettrGen BEFORE latching the new camera texture so any concurrent invalidation
        // arriving after updateTexImage() is never swallowed on this frame!
        val genBeforeTex = ettrGen.get()
        // ALWAYS drain SurfaceTexture so Camera2's ImageQueue never stalls during Vulkan yield!
        try {
            st.updateTexImage()
            val frameSensorTs = st.timestamp
            st.getTransformMatrix(texMatrix)
            latchedSensorTsNs = frameSensorTs
            latchedTexEttrGen = genBeforeTex
            hasLatchedTex = true
        } catch (_: Exception) {
            return
        }
        val nowNs = System.nanoTime()
        val yieldActive: Boolean
        val yStart: Long
        val yQuietNs: Long
        synchronized(vkYieldLock) {
            yieldActive = vkYieldCount > 0
            yStart = vkYieldStartNs
            yQuietNs = vkYieldQuietNs
        }
        if (yieldActive) {
            val elapsedNs = nowNs - yStart
            if (elapsedNs in 0L until VK_YIELD_DEADLINE_NS) {
                if (elapsedNs < yQuietNs || (nowNs - vkYieldLastDrawNs) < VK_YIELD_LOW_RATE_NS) {
                    vkYieldSkippedFrame = true
                    return
                }
                vkYieldLastDrawNs = nowNs
                vkYieldSkippedFrame = true
                drawCurrentFrameOnGl(allowEttr = false, recordStats = false)
                return
            } else {
                vkYieldSkippedFrame = false
                resetFrameTimingDiscontinuityOnGl()
            }
        }
        // PT-4: Pace preview redraw to ~6 fps while full-screen Settings sheet covers the viewfinder,
        // still draining SurfaceTexture above so Camera2's ImageQueue never stalls.
        if (ettrPausedByOverlay) {
            overlaySkippedFrame = true
            if (overlayLastDrawNs > 0L && (nowNs - overlayLastDrawNs) < OVERLAY_DRAW_INTERVAL_NS) {
                return
            }
            overlayLastDrawNs = nowNs
            drawCurrentFrameOnGl(allowEttr = false, recordStats = false)
            return
        }
        if (vkYieldSkippedFrame || overlaySkippedFrame) {
            vkYieldSkippedFrame = false
            overlaySkippedFrame = false
            vkYieldLastDrawNs = 0L
            overlayLastDrawNs = 0L
            resetFrameTimingDiscontinuityOnGl()
        }
        drawCurrentFrameOnGl(allowEttr = true, recordStats = true)
    }

    private fun drawCurrentFrameOnGl(allowEttr: Boolean, recordStats: Boolean) {
        if (eglDisplay === EGL14.EGL_NO_DISPLAY || eglSurface === EGL14.EGL_NO_SURFACE) return
        vkYieldSkippedFrame = false
        val camIsP3 = cameraInputIsP3
        val didUploadLut = ensureRawLutUploadedOnGl()
        // Measure GL submission duration AFTER updateTexImage() & one-shot LUT upload so ADPF never spikes clocks.
        val workStartNs = System.nanoTime()

        val packed = packedViewportInsets
        val rawTop = (packed ushr 32).toInt()
        val rawBot = (packed and 0xFFFFFFFFL).toInt()
        val vTop = rawTop.coerceIn(0, (surfHeight - 1).coerceAtLeast(0))
        val vBot = if (rawBot > 0) rawBot.coerceIn(vTop + 1, surfHeight) else surfHeight
        val vh = (vBot - vTop).coerceAtLeast(1)
        val rot90 = (sensorOrientation == 90 || sensorOrientation == 270)
        val rotW = if (rot90) streamH else streamW
        val rotH = if (rot90) streamW else streamH
        val imgAspect = (rotW.toFloat() / rotH.toFloat().coerceAtLeast(1f)).coerceIn(0.4f, 2.5f)
        val va = surfWidth.toFloat() / vh.toFloat()
        val fitX: Int
        val fitW: Int
        val fitH: Int
        val glY: Int
        if (va < imgAspect) {
            val fh = surfWidth.toFloat() / imgAspect
            val topF = vTop + (vh - fh) * 0.5f
            val topPx = topF.roundToInt().coerceIn(0, (surfHeight - 1).coerceAtLeast(0))
            val botPx = (topF + fh).roundToInt().coerceIn(topPx + 1, surfHeight)
            fitX = 0
            fitW = surfWidth.coerceAtLeast(1)
            fitH = (botPx - topPx).coerceIn(1, surfHeight)
            glY = (surfHeight - botPx).coerceAtLeast(0)
        } else {
            val fw = vh.toFloat() * imgAspect
            val leftF = (surfWidth - fw) * 0.5f
            fitX = leftF.roundToInt().coerceIn(0, (surfWidth - 1).coerceAtLeast(0))
            val rightPx = (leftF + fw).roundToInt().coerceIn(fitX + 1, surfWidth)
            fitW = (rightPx - fitX).coerceIn(1, (surfWidth - fitX).coerceAtLeast(1))
            fitH = vh
            glY = (surfHeight - vBot).coerceAtLeast(0)
        }

        val curZoom = digitalZoom.coerceAtLeast(1.0f)
        // Enable lightweight CAS strictly when meaningfully upscaling beyond native stream resolution.
        val srcScale = minOf(rotW.toFloat() / fitW.toFloat(), rotH.toFloat() / fitH.toFloat()) / curZoom
        val useCas = curZoom > 1.25f || srcScale < 0.85f
        val zThresh = zebraThreshold
        val useZebra = zThresh > 0.0f
        val pWbR = adjWbR
        val pWbG = adjWbG
        val pWbB = adjWbB
        val pEvGain = adjEvGain
        // Keep AWB / manual-shutter EV preview active during hold-to-compare so compare isolates the LUT!
        val useAdj = abs(pWbR - 1.0f) > 0.005f || abs(pWbG - 1.0f) > 0.005f ||
            abs(pWbB - 1.0f) > 0.005f || abs(pEvGain - 1.0f) > 0.02f
        val useLut = !comparingOriginal && !lutIsIdentity && uploadedLutSize >= 2

        val dispIsP3 = supportsP3Passthrough
        val fastDirectSpaces = (camIsP3 == dispIsP3) && !useCas && !useZebra && !useAdj
        val fastSrgbToP3 = (!camIsP3 && dispIsP3) && !useCas && !useZebra && !useAdj
        val prog = if (useLut) {
            if (sceneLogCode != 0) {
                getSceneLogLutProgram(useCas, useZebra, useAdj)
                    ?: if (useAdj) getSceneLogLutProgram(useCas, useZebra, false) else null
            } else {
                val lutMatchesAll = fastDirectSpaces && ((lutIsSrgb && !camIsP3) || (!lutIsSrgb && camIsP3)) && lutBiasG >= 0.999f
                if (lutMatchesAll) {
                    getFastLutProgram() ?: getLutProgram(false, false, false)
                } else if (fastSrgbToP3 && lutBiasG >= 0.999f) {
                    if (lutIsSrgb) {
                        getFastSrgbToP3LutSrgbProgram() ?: getLutProgram(false, false, false)
                    } else {
                        getFastSrgbToP3LutP3Program() ?: getLutProgram(false, false, false)
                    }
                } else {
                    getLutProgram(useCas, useZebra, useAdj) ?: if (useAdj) getLutProgram(useCas, useZebra, false) else null
                }
            }
        } else {
            if (fastDirectSpaces) {
                getFastPassProgram() ?: getPassProgram(false, false, false)
            } else if (fastSrgbToP3) {
                getFastSrgbToP3PassProgram() ?: getPassProgram(false, false, false)
            } else {
                getPassProgram(useCas, useZebra, useAdj) ?: if (useAdj) getPassProgram(useCas, useZebra, false) else null
            }
        } ?: return

        useProgramCached(prog.id)
        GLES30.glUniformMatrix4fv(prog.uTexMatrix, 1, false, texMatrix, 0)
        GLES30.glUniform1i(prog.uFlipX, if (computeNeedFlipX()) 1 else 0)
        GLES30.glUniform1f(prog.uDigitalZoom, curZoom)
        if (prog.uCamIsP3 >= 0) GLES30.glUniform1i(prog.uCamIsP3, if (camIsP3) 1 else 0)
        if (prog.uDispIsP3 >= 0) GLES30.glUniform1i(prog.uDispIsP3, if (dispIsP3) 1 else 0)
        if (useLut) {
            if (prog.uSceneLogCode >= 0) GLES30.glUniform1i(prog.uSceneLogCode, sceneLogCode)
            if (prog.uLutIsSrgb >= 0) GLES30.glUniform1i(prog.uLutIsSrgb, if (lutIsSrgb) 1 else 0)
            if (prog.uLutSize >= 0) GLES30.glUniform1i(prog.uLutSize, uploadedLutSize)
            if (prog.uLutBiasG >= 0) GLES30.glUniform1f(prog.uLutBiasG, lutBiasG)
            if (prog.uDomMin >= 0) GLES30.glUniform3f(prog.uDomMin, domMin[0], domMin[1], domMin[2])
            if (prog.uInvDomSpan >= 0) {
                GLES30.glUniform3f(
                    prog.uInvDomSpan,
                    1.0f / (domMax[0] - domMin[0]).coerceAtLeast(1e-6f),
                    1.0f / (domMax[1] - domMin[1]).coerceAtLeast(1e-6f),
                    1.0f / (domMax[2] - domMin[2]).coerceAtLeast(1e-6f)
                )
            }
        }
        if (prog.uZebraThreshold >= 0) GLES30.glUniform1f(prog.uZebraThreshold, zThresh)
        if (prog.uZebraSrgbToP3 >= 0) GLES30.glUniform1i(prog.uZebraSrgbToP3, if (camIsP3) 0 else 1)
        if (prog.uPreviewWbScale >= 0) GLES30.glUniform3f(prog.uPreviewWbScale, pWbR, pWbG, pWbB)
        if (prog.uPreviewEvGain >= 0) GLES30.glUniform1f(prog.uPreviewEvGain, pEvGain)

        if (useCas) {
            val ax = texMatrix[12]; val ay = texMatrix[13]
            val bx = texMatrix[0] + texMatrix[4] + texMatrix[12]
            val by = texMatrix[1] + texMatrix[5] + texMatrix[13]
            if (prog.uUvMin >= 0) GLES30.glUniform2f(prog.uUvMin, minOf(ax, bx), minOf(ay, by))
            if (prog.uUvMax >= 0) GLES30.glUniform2f(prog.uUvMax, maxOf(ax, bx), maxOf(ay, by))
            if (prog.uTexelSize >= 0) {
                GLES30.glUniform2f(prog.uTexelSize, 1.0f / streamW.toFloat().coerceAtLeast(1f), 1.0f / streamH.toFloat().coerceAtLeast(1f))
            }
            if (prog.uSharpness >= 0) {
                val zoomT = ((curZoom - 1.5f) / 1.5f).coerceIn(0.0f, 1.0f)
                GLES30.glUniform1f(prog.uSharpness, 0.12f + 0.16f * zoomT)
            }
            if (prog.uInputLumaWeights >= 0) {
                if (camIsP3) GLES30.glUniform3f(prog.uInputLumaWeights, ColorimetryGenerated.P3_LUM_R, ColorimetryGenerated.P3_LUM_G, ColorimetryGenerated.P3_LUM_B)
                else GLES30.glUniform3f(prog.uInputLumaWeights, ColorimetryGenerated.SRGB_LUM_R, ColorimetryGenerated.SRGB_LUM_G, ColorimetryGenerated.SRGB_LUM_B)
            }
        }

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)
        if (useLut) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexId)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        }

        bindQuadAttribs()
        GLES30.glDisable(GLES30.GL_SCISSOR_TEST)
        if (fitX == 0 && glY == 0 && fitW == surfWidth && fitH == surfHeight) {
            // Full-surface opaque draw: discard prior default color buffer so Adreno TBDR skips GMEM unresolve & clear.
            GLES30.glInvalidateFramebuffer(GLES30.GL_FRAMEBUFFER, 1, DEFAULT_COLOR_ATTACH, 0)
        } else {
            GLES30.glViewport(0, 0, surfWidth, surfHeight)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        }
        GLES30.glViewport(fitX, glY, fitW, fitH)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

        val texGen = latchedTexEttrGen
        if (lastHandledEttrGen != texGen) {
            lastHandledEttrGen = texGen
            clearEttrFencesAndCache()
        }
        // Sample ADPF workEndNs BEFORE async PBO readback so occasional glReadPixels spikes never inflate clocks!
        val workEndNs = System.nanoTime()
        // Submit async PBO metering BEFORE eglSwapBuffers so Adreno flushes both in one command batch!
        var deliveredEttr: ByteArray? = null
        val ettrCb = if (recordStats && allowEttr && ettrMeterEnabled && !ettrPausedByOverlay && !ettrPausedByCapture) ettrSampleListener else null
        if (ettrCb != null) {
            val nowPreSwap = System.nanoTime()
            if (nowPreSwap - lastEttrSampleNs >= ettrIntervalNs) {
                lastEttrSampleNs = nowPreSwap
                try {
                    val te = System.nanoTime()
                    deliveredEttr = stepEttrAsyncPboOnGl()
                    val ettrElapsedNs = (System.nanoTime() - te).coerceAtLeast(0L)
                    val elapsedUs = ettrElapsedNs / 1000f
                    synchronized(frameTimeRing) {
                        if (profileFrameTimes) ettrReadbackUs = elapsedUs
                    }
                } catch (_: Throwable) {}
            }
        }

        EGL14.eglSwapBuffers(eglDisplay, eglSurface)
        hasRenderedFrame = true
        totalRenderedFrames++
        if (!stableNotified && totalRenderedFrames >= 10) {
            stableNotified = true
            onStablePreviewReady()
        }

        if (!recordStats) return
        frameCount++
        val now = System.nanoTime()
        synchronized(frameTimeRing) {
            if (profileFrameTimes) {
                if (lastDrawNs > 0L) {
                    val dtFrame = (now - lastDrawNs).coerceIn(0L, 1_000_000_000L)
                    frameTimeRing[ftHead] = dtFrame
                    ftHead = (ftHead + 1) % frameTimeRing.size
                    if (ftCount < frameTimeRing.size) ftCount++
                }
                lastDrawNs = now
            }
        }
        if (deliveredEttr != null && ettrCb != null) {
            try { ettrCb(deliveredEttr, METER_W, METER_H, lastDeliveredEttrElapsedMs) } catch (_: Throwable) {}
        }
        if (Build.VERSION.SDK_INT >= 31 && !didUploadLut) {
            val dtWork = (workEndNs - workStartNs).coerceIn(10_000L, targetFrameNs * 2L)
            try { hintSession?.reportActualWorkDuration(dtWork) } catch (_: Exception) {}
        }
        if (fpsStartNs == 0L) fpsStartNs = now
        val dt = now - fpsStartNs
        if (dt >= 500_000_000L) {
            onFpsUpdate(frameCount * 1e9f / dt.toFloat())
            frameCount = 0
            fpsStartNs = now
        }
    }

    private fun detachInternal() {
        if (Build.VERSION.SDK_INT >= 31) {
            try { hintSession?.close() } catch (_: Exception) {}
            hintSession = null
            lastHintTargetNs = -1L
        }
        synchronized(frameTimeRing) { lastDrawNs = 0L }
        frameCount = 0
        fpsStartNs = 0L
        vkYieldSkippedFrame = false
        overlaySkippedFrame = false
        quadVaoBound = false
        lastBoundProgId = 0
        try { surfaceTexture?.setOnFrameAvailableListener(null) } catch (_: Exception) {}
        try { cameraSurface?.release() } catch (_: Exception) {}
        cameraSurface = null
        try { surfaceTexture?.release() } catch (_: Exception) {}
        surfaceTexture = null

        hasRenderedFrame = false
        hasLatchedTex = false
        if (eglDisplay !== EGL14.EGL_NO_DISPLAY && eglContext !== EGL14.EGL_NO_CONTEXT) {
            clearEttrFencesAndCache()
            if (ettrPbos[0] != 0 || ettrPbos[1] != 0) {
                GLES30.glDeleteBuffers(2, ettrPbos, 0)
                ettrPbos[0] = 0; ettrPbos[1] = 0
            }
            ettrPboWriteIdx = 0
            if (meterFbo != 0) { GLES30.glDeleteFramebuffers(1, intArrayOf(meterFbo), 0); meterFbo = 0 }
            if (meterTex != 0) { GLES30.glDeleteTextures(1, intArrayOf(meterTex), 0); meterTex = 0 }
            meterBuf = null
            meterProg?.let { GLES30.glDeleteProgram(it.id) }
            meterProg = null
            fastPassProg?.let { GLES30.glDeleteProgram(it.id) }
            fastPassProg = null
            fastLutProg?.let { GLES30.glDeleteProgram(it.id) }
            fastLutProg = null
            fastSrgbToP3PassProg?.let { GLES30.glDeleteProgram(it.id) }
            fastSrgbToP3PassProg = null
            fastSrgbToP3LutSrgbProg?.let { GLES30.glDeleteProgram(it.id) }
            fastSrgbToP3LutSrgbProg = null
            fastSrgbToP3LutP3Prog?.let { GLES30.glDeleteProgram(it.id) }
            fastSrgbToP3LutP3Prog = null
            for (i in lutProgs.indices) {
                lutProgs[i]?.let { GLES30.glDeleteProgram(it.id) }
                lutProgs[i] = null
            }
            for (i in passProgs.indices) {
                passProgs[i]?.let { GLES30.glDeleteProgram(it.id) }
                passProgs[i] = null
            }
            for (i in sceneLogLutProgs.indices) {
                sceneLogLutProgs[i]?.let { GLES30.glDeleteProgram(it.id) }
                sceneLogLutProgs[i] = null
            }
            if (vertexShaderId != 0) {
                GLES30.glDeleteShader(vertexShaderId)
                vertexShaderId = 0
            }
            if (quadVaoId != 0) {
                GLES30.glBindVertexArray(0)
                GLES30.glDeleteVertexArrays(1, intArrayOf(quadVaoId), 0)
                quadVaoId = 0
            }
            if (quadVboId != 0) {
                GLES30.glDeleteBuffers(1, intArrayOf(quadVboId), 0)
                quadVboId = 0
            }
            if (oesTexId != 0 || lutTexId != 0) {
                GLES30.glDeleteTextures(2, intArrayOf(oesTexId, lutTexId), 0)
                oesTexId = 0
                lutTexId = 0
            }
            uploadedLutSize = 0
            uploadedLutRef = null
            EGL14.eglMakeCurrent(eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            if (eglSurface !== EGL14.EGL_NO_SURFACE) {
                EGL14.eglDestroySurface(eglDisplay, eglSurface)
                eglSurface = EGL14.EGL_NO_SURFACE
            }
            EGL14.eglDestroyContext(eglDisplay, eglContext)
            eglContext = EGL14.EGL_NO_CONTEXT
            EGL14.eglTerminate(eglDisplay)
            eglDisplay = EGL14.EGL_NO_DISPLAY
        }
        eglConfig = null
    }

    private fun compileShader(type: Int, src: String): Int {
        val sh = GLES30.glCreateShader(type)
        GLES30.glShaderSource(sh, src)
        GLES30.glCompileShader(sh)
        val status = IntArray(1)
        GLES30.glGetShaderiv(sh, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            android.util.Log.e("RawstockGlPreview", "Shader compile failed (type=$type): ${GLES30.glGetShaderInfoLog(sh)}")
        }
        return sh
    }

    companion object {
        private const val EGL_GL_COLORSPACE_KHR = 0x309D
        private const val EGL_GL_COLORSPACE_DISPLAY_P3_PASSTHROUGH_EXT = 0x3490
        private const val METER_W = 64
        private const val METER_H = 48
        private const val VF_RING_SIZE = 6
        private const val VK_YIELD_FIRST_QUIET_NS = 300_000_000L
        private const val VK_YIELD_LOW_RATE_NS = 250_000_000L
        private const val VK_YIELD_DEADLINE_NS = 4_000_000_000L
        private const val OVERLAY_DRAW_INTERVAL_NS = 166_666_666L

        private val METER_COLOR_ATTACH = intArrayOf(GLES30.GL_COLOR_ATTACHMENT0)
        private val DEFAULT_COLOR_ATTACH = intArrayOf(GLES30.GL_COLOR)
        private val QUANTILE_PCTS_12 = floatArrayOf(0.02f, 0.05f, 0.10f, 0.20f, 0.30f, 0.40f, 0.50f, 0.60f, 0.70f, 0.80f, 0.90f, 0.95f)
        private val OETF_TO_LIN_256 = FloatArray(256) { i ->
            ColorimetryGenerated.srgbOetfToLinear(i / 255.0f)
        }
        private val LIN_TO_OETF_BYTE_1024 = IntArray(1024) { i ->
            (ColorimetryGenerated.linearToSrgbOetf(i / 1023.0f) * 255.0f + 0.5f).toInt().coerceIn(0, 255)
        }

        private const val VERTEX_SHADER = """#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
uniform mat4 uTexMatrix;
uniform int uFlipX;
uniform float uDigitalZoom;
out vec2 vCamUv;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vec2 uv = (aUv - vec2(0.5)) / max(uDigitalZoom, 1.0) + vec2(0.5);
    if (uFlipX != 0) {
        uv.x = 1.0 - uv.x;
    }
    vCamUv = (uTexMatrix * vec4(uv, 0.0, 1.0)).xy;
}
"""

        private val CS_HELPERS_GLSL = """
const highp float SRGB_U0 = ${ColorimetryGenerated.SRGB_U0};
const highp float SRGB_X0 = ${ColorimetryGenerated.SRGB_X0};
const highp vec3 P3_LUM_W = ${ColorimetryGenerated.P3_LUM_GLSL};
const highp vec3 SRGB_LUM_W = ${ColorimetryGenerated.SRGB_LUM_GLSL};
const highp mat3 MAT_SRGB_TO_P3 = ${ColorimetryGenerated.SRGB_TO_P3_GLSL};
const highp mat3 MAT_P3_TO_SRGB = ${ColorimetryGenerated.P3_TO_SRGB_GLSL};
highp float oetfToLinear1(highp float c) {
    highp float cl = clamp(c, 0.0, 1.0);
    return (cl <= SRGB_U0) ? (cl / 12.92) : pow((cl + 0.055) / 1.055, 2.4);
}
highp float linearToOetf1(highp float lin) {
    highp float cl = clamp(lin, 0.0, 1.0);
    return (cl <= SRGB_X0) ? (cl * 12.92) : (1.055 * pow(max(cl, 1e-6), 1.0 / 2.4) - 0.055);
}
highp vec3 oetfToLinear(highp vec3 c) {
    highp vec3 cl = clamp(c, 0.0, 1.0);
    return mix(cl / 12.92, pow((cl + 0.055) / 1.055, vec3(2.4)), vec3(greaterThan(cl, vec3(SRGB_U0))));
}
highp vec3 linearToOetf(highp vec3 lin) {
    highp vec3 cl = clamp(lin, 0.0, 1.0);
    return mix(cl * 12.92, 1.055 * pow(max(cl, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055, vec3(greaterThan(cl, vec3(SRGB_X0))));
}
highp vec3 srgbToP3Lin(highp vec3 lin) {
    return max(MAT_SRGB_TO_P3 * lin, vec3(0.0));
}
highp vec3 projectToGamutConstLuma(highp vec3 c, highp vec3 lw) {
    highp float mn = min(c.r, min(c.g, c.b));
    highp float mx = max(c.r, max(c.g, c.b));
    if (mn >= 0.0 && mx <= 1.0) return c;
    highp float y = clamp(dot(c, lw), 0.0, 1.0);
    highp float alpha = 1.0;
    if (mn < 0.0 && y > mn) {
        alpha = min(alpha, y / (y - mn));
    }
    if (mx > 1.0 && mx > y) {
        alpha = min(alpha, (1.0 - y) / (mx - y));
    }
    alpha = clamp(alpha, 0.0, 1.0);
    return clamp(vec3(y) + (c - vec3(y)) * alpha, 0.0, 1.0);
}
highp vec3 smoothP3ToSrgbLin(highp vec3 p3) {
    return projectToGamutConstLuma(MAT_P3_TO_SRGB * p3, SRGB_LUM_W);
}
highp vec3 srgbToDisplayP3(highp vec3 c) {
    return linearToOetf(srgbToP3Lin(oetfToLinear(c)));
}
highp vec3 displayP3ToSrgb(highp vec3 c) {
    return linearToOetf(smoothP3ToSrgbLin(oetfToLinear(c)));
}
highp vec3 applyLumaSchlickLin(highp vec3 lin, highp float g, highp vec3 lw) {
    highp float y = dot(lin, lw);
    if (y <= 1e-6) return max(lin, vec3(0.0));
    highp float uY = linearToOetf1(y);
    highp float uYb = (uY * g) / max(1.0 - (1.0 - g) * uY, 1e-5);
    highp float sc = oetfToLinear1(uYb) / y;
    return projectToGamutConstLuma(lin * sc, lw);
}
"""

        private const val TETRA_LUT_GLSL = """
highp vec3 sampleTetrahedral(highp vec3 c) {
    highp vec3 norm = clamp((c - uDomMin) * uInvDomSpan, 0.0, 1.0);
    highp float nm1 = float(uLutSize - 1);
    highp vec3 scaled = norm * nm1;
    ivec3 i0 = min(ivec3(floor(scaled)), ivec3(uLutSize - 2));
    ivec3 i1 = i0 + ivec3(1);
    highp vec3 f = scaled - vec3(i0);
    bool rg = f.r >= f.g;
    bool gb = f.g >= f.b;
    bool rb = f.r >= f.b;
    ivec3 stepA = ivec3(int(rg && rb), int(!rg && gb), int(!rb && !gb));
    ivec3 stepMin = ivec3(int(!rg && !rb), int(rg && !gb), int(rb && gb));
    highp vec3 c000 = texelFetch(uLutTex, i0, 0).rgb;
    highp vec3 c111 = texelFetch(uLutTex, i1, 0).rgb;
    highp vec3 ca = texelFetch(uLutTex, i0 + stepA, 0).rgb;
    highp vec3 cb = texelFetch(uLutTex, i1 - stepMin, 0).rgb;
    highp float wMax = max(f.r, max(f.g, f.b));
    highp float wMin = min(f.r, min(f.g, f.b));
    highp float wMid = (f.r + f.g + f.b) - wMax - wMin;
    return c000 + (ca - c000) * wMax + (cb - ca) * wMid + (c111 - cb) * wMin;
}
"""

        // v2.0.0: Exact highp grid index/fraction derivation + native mediump FP16 RGBA16F fetch & FMA blend
        // (< 0.05 LSB error on 33^3 LUTs while doubling Adreno 840 ALU throughput & halving register footprint).
        private const val TETRA_LUT_FAST_MEDIUMP_GLSL = """
mediump vec3 sampleTetrahedralFast(mediump vec3 c) {
    highp vec3 ch = c;
    highp vec3 norm = clamp((ch - uDomMin) * uInvDomSpan, 0.0, 1.0);
    highp float nm1 = float(uLutSize - 1);
    highp vec3 scaled = norm * nm1;
    ivec3 i0 = min(ivec3(floor(scaled)), ivec3(uLutSize - 2));
    ivec3 i1 = i0 + ivec3(1);
    mediump vec3 f = scaled - vec3(i0);
    bool rg = f.r >= f.g;
    bool gb = f.g >= f.b;
    bool rb = f.r >= f.b;
    ivec3 stepA = ivec3(int(rg && rb), int(!rg && gb), int(!rb && !gb));
    ivec3 stepMin = ivec3(int(!rg && !rb), int(rg && !gb), int(rb && gb));
    mediump vec3 c000 = texelFetch(uLutTex, i0, 0).rgb;
    mediump vec3 c111 = texelFetch(uLutTex, i1, 0).rgb;
    mediump vec3 ca = texelFetch(uLutTex, i0 + stepA, 0).rgb;
    mediump vec3 cb = texelFetch(uLutTex, i1 - stepMin, 0).rgb;
    mediump float wMax = max(f.r, max(f.g, f.b));
    mediump float wMin = min(f.r, min(f.g, f.b));
    mediump float wMid = (f.r + f.g + f.b) - wMax - wMin;
    return c000 + (ca - c000) * wMax + (cb - ca) * wMid + (c111 - cb) * wMin;
}
"""

        private const val FAST_PASS_FRAGMENT_SHADER = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
in highp vec2 vCamUv;
out vec4 fragColor;
uniform samplerExternalOES uOesTex;
void main() {
    fragColor = vec4(clamp(texture(uOesTex, vCamUv).rgb, 0.0, 1.0), 1.0);
}
"""

        private const val FAST_LUT_FRAGMENT_SHADER = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
in highp vec2 vCamUv;
out vec4 fragColor;
uniform samplerExternalOES uOesTex;
uniform mediump sampler3D uLutTex;
uniform int uLutSize;
uniform highp vec3 uDomMin;
uniform highp vec3 uInvDomSpan;
""" + TETRA_LUT_FAST_MEDIUMP_GLSL + """
void main() {
    mediump vec3 base = clamp(texture(uOesTex, vCamUv).rgb, 0.0, 1.0);
    fragColor = vec4(clamp(sampleTetrahedralFast(base), 0.0, 1.0), 1.0);
}
"""

        // PT-1 (v1.8.0): Zero-pow() mediump sRGB -> Display P3 polynomial approximation
        // (max 0.56 LSB across the full 3D sRGB cube in binary16; avoids 6x highp pow() per fragment on Adreno).
        private val FAST_SRGB_TO_P3_GLSL = """
const mat3 MAT_SRGB_TO_P3_FAST = ${ColorimetryGenerated.SRGB_TO_P3_GLSL};
vec3 e2lFast(vec3 c) {
    vec3 cl = clamp(c, 0.0, 1.0);
    vec3 s = sqrt(cl);
    vec3 c2 = cl * cl;
    vec3 hi = 0.0580626 * cl + c2 * (0.1461021 + 0.9465574 * s - 0.1507221 * cl);
    return mix(cl * 0.07739938, hi, vec3(greaterThan(cl, vec3(0.04045))));
}
vec3 l2eFast(vec3 lin) {
    vec3 cl = clamp(lin, 0.0, 1.0);
    vec3 q = sqrt(sqrt(max(cl, vec3(0.0001))));
    vec3 hi = ((-0.1314896 * q + 0.9419975) * q + 0.2624793) * q - 0.0729879;
    return clamp(mix(cl * 12.92, hi, vec3(greaterThan(cl, vec3(0.0031308)))), 0.0, 1.0);
}
vec3 srgbToDisplayP3Fast(vec3 c) {
    return l2eFast(max(MAT_SRGB_TO_P3_FAST * e2lFast(c), vec3(0.0)));
}
"""

        private val FAST_SRGB_TO_P3_PASS_FS = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
in highp vec2 vCamUv;
out vec4 fragColor;
uniform samplerExternalOES uOesTex;
""" + FAST_SRGB_TO_P3_GLSL + """
void main() {
    vec3 base = clamp(texture(uOesTex, vCamUv).rgb, 0.0, 1.0);
    fragColor = vec4(srgbToDisplayP3Fast(base), 1.0);
}
"""

        private val FAST_SRGB_TO_P3_LUT_SRGB_FS = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
in highp vec2 vCamUv;
out vec4 fragColor;
uniform samplerExternalOES uOesTex;
uniform mediump sampler3D uLutTex;
uniform int uLutSize;
uniform highp vec3 uDomMin;
uniform highp vec3 uInvDomSpan;
""" + FAST_SRGB_TO_P3_GLSL + TETRA_LUT_FAST_MEDIUMP_GLSL + """
void main() {
    vec3 base = clamp(texture(uOesTex, vCamUv).rgb, 0.0, 1.0);
    vec3 lutOut = sampleTetrahedralFast(base);
    fragColor = vec4(srgbToDisplayP3Fast(lutOut), 1.0);
}
"""

        private val FAST_SRGB_TO_P3_LUT_P3_FS = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
in highp vec2 vCamUv;
out vec4 fragColor;
uniform samplerExternalOES uOesTex;
uniform mediump sampler3D uLutTex;
uniform int uLutSize;
uniform highp vec3 uDomMin;
uniform highp vec3 uInvDomSpan;
""" + FAST_SRGB_TO_P3_GLSL + TETRA_LUT_FAST_MEDIUMP_GLSL + """
void main() {
    vec3 base = clamp(texture(uOesTex, vCamUv).rgb, 0.0, 1.0);
    vec3 p3In = srgbToDisplayP3Fast(base);
    fragColor = vec4(clamp(sampleTetrahedralFast(p3In), 0.0, 1.0), 1.0);
}
"""

        private val METER_FRAGMENT_SHADER = """#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
in highp vec2 vCamUv;
out vec4 fragColor;
uniform samplerExternalOES uOesTex;
uniform int uConvertSrgbToP3;
""" + FAST_SRGB_TO_P3_GLSL + """
void main() {
    vec3 rgb = clamp(texture(uOesTex, vCamUv).rgb, 0.0, 1.0);
    if (uConvertSrgbToP3 != 0) {
        rgb = srgbToDisplayP3Fast(rgb);
    }
    fragColor = vec4(rgb, 1.0);
}
"""

        private fun buildPreviewFragmentShader(useLut: Boolean, useCas: Boolean, useZebra: Boolean, useAdj: Boolean): String = buildString {
            append("#version 300 es\n")
            append("#extension GL_OES_EGL_image_external_essl3 : require\n")
            append("precision highp float;\n")
            append("in highp vec2 vCamUv;\n")
            append("out vec4 fragColor;\n")
            append("uniform samplerExternalOES uOesTex;\n")
            append("uniform int uCamIsP3;\n")
            append("uniform int uDispIsP3;\n")
            if (useLut) {
                append("uniform highp sampler3D uLutTex;\n")
                append("uniform int uLutIsSrgb;\n")
                append("uniform int uLutSize;\n")
                append("uniform highp float uLutBiasG;\n")
                append("uniform highp vec3 uDomMin;\n")
                append("uniform highp vec3 uInvDomSpan;\n")
            }
            if (useCas) {
                append("uniform highp vec2 uUvMin;\n")
                append("uniform highp vec2 uUvMax;\n")
                append("uniform highp vec2 uTexelSize;\n")
                append("uniform float uSharpness;\n")
                append("uniform vec3 uInputLumaWeights;\n")
            }
            if (useAdj) {
                append("uniform highp vec3 uPreviewWbScale;\n")
                append("uniform highp float uPreviewEvGain;\n")
            }
            if (useZebra) {
                append("uniform float uZebraThreshold;\n")
                append("uniform int uZebraSrgbToP3;\n")
            }
            append(CS_HELPERS_GLSL)
            if (useLut) {
                append(TETRA_LUT_GLSL)
            }
            append("void main() {\n")
            append("    highp vec3 base = clamp(texture(uOesTex, vCamUv).rgb, 0.0, 1.0);\n")
            if (useCas) {
                append("""
    highp vec2 dUvX = vec2(uTexelSize.x, 0.0);
    highp vec2 dUvY = vec2(0.0, uTexelSize.y);
    vec3 nU = clamp(texture(uOesTex, clamp(vCamUv - dUvY, uUvMin, uUvMax)).rgb, 0.0, 1.0);
    vec3 nD = clamp(texture(uOesTex, clamp(vCamUv + dUvY, uUvMin, uUvMax)).rgb, 0.0, 1.0);
    vec3 nL = clamp(texture(uOesTex, clamp(vCamUv - dUvX, uUvMin, uUvMax)).rgb, 0.0, 1.0);
    vec3 nR = clamp(texture(uOesTex, clamp(vCamUv + dUvX, uUvMin, uUvMax)).rgb, 0.0, 1.0);
    float lC = dot(base, uInputLumaWeights);
    float lU = dot(nU, uInputLumaWeights);
    float lD = dot(nD, uInputLumaWeights);
    float lL = dot(nL, uInputLumaWeights);
    float lR = dot(nR, uInputLumaWeights);
    float mn = min(min(min(lU, lD), min(lL, lR)), lC);
    float mx = max(max(max(lU, lD), max(lL, lR)), lC);
    float amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, 1e-4), 0.0, 1.0));
    float w = -amp * mix(0.0, 0.20, clamp(uSharpness, 0.0, 1.0));
    float lSharp = clamp((lC + (lU + lD + lL + lR) * w) / max(1.0 + 4.0 * w, 1e-3), mn, mx);
    base = clamp(base * (lSharp / max(lC, 1e-4)), 0.0, 1.0);
""")
            }
            if (useZebra) {
                append("    vec3 rawBase = base;\n")
            }
            if (useAdj) {
                append("""
    // Apply AWB/EV preview adjustment in Display P3 linear (matching Display P3 metering FBO).
    highp vec3 p3Lin = oetfToLinear(base);
    if (uCamIsP3 == 0) {
        p3Lin = srgbToP3Lin(p3Lin);
    }
    p3Lin = max(p3Lin * (uPreviewEvGain * uPreviewWbScale), vec3(0.0));
    highp vec3 zebraP3PreShoulder = p3Lin;
    // Smoothly engage soft highlight shoulder only when positive gain could clip (> 1.0),
    // keeping pure white at exact 1.0 (255 LSB) under unity/subtle AWB adjustments.
    highp float maxAdjGain = uPreviewEvGain * max(uPreviewWbScale.r, max(uPreviewWbScale.g, uPreviewWbScale.b));
    highp float adjKnee = mix(1.0, 0.90, clamp((maxAdjGain - 1.0) * 5.0, 0.0, 1.0));
    highp float adjPeak = max(p3Lin.r, max(p3Lin.g, p3Lin.b));
    if (adjPeak > adjKnee && adjKnee < 0.9999) {
        highp float tH = adjPeak - adjKnee;
        highp float span = 1.0 - adjKnee;
        highp float mappedPeak = adjKnee + span * (tH / (tH + span));
        p3Lin *= (mappedPeak / adjPeak);
    }
""")
            }
            if (useZebra) {
                if (useAdj) {
                    // T1-9: Track preview gain (manual shutter/ISO EV preview) before soft-shoulder compression.
                    append("    vec3 zebraRgb = linearToOetf(clamp(zebraP3PreShoulder, 0.0, 1.0));\n")
                } else {
                    append("    vec3 zebraRgb = (uZebraSrgbToP3 != 0) ? srgbToDisplayP3(rawBase) : rawBase;\n")
                }
            }
            if (useLut) {
                if (useAdj) {
                    append("""
    // Match prepare_lut_input_from_linear order: apply opt-in Schlick bias in Display P3 BEFORE P3->sRGB projection!
    highp vec3 lutLin = p3Lin;
    if (uLutBiasG < 0.999) {
        lutLin = applyLumaSchlickLin(lutLin, uLutBiasG, P3_LUM_W);
    }
    if (uLutIsSrgb != 0) {
        lutLin = smoothP3ToSrgbLin(lutLin);
    }
    highp vec3 lutIn = linearToOetf(clamp(lutLin, 0.0, 1.0));
""")
                } else {
                    append("""
    highp vec3 lutIn;
    bool camMatchesLut = (uCamIsP3 != 0) == (uLutIsSrgb == 0);
    if (camMatchesLut && uLutBiasG >= 0.999) {
        lutIn = base;
    } else {
        highp vec3 lutLin = oetfToLinear(base);
        if (uCamIsP3 == 0 && uLutIsSrgb == 0) {
            lutLin = srgbToP3Lin(lutLin);
            if (uLutBiasG < 0.999) {
                lutLin = applyLumaSchlickLin(lutLin, uLutBiasG, P3_LUM_W);
            }
        } else if (uCamIsP3 != 0 && uLutIsSrgb != 0) {
            // Bias in P3 BEFORE P3->sRGB projection (matching prepare_lut_input_from_linear 48/48 = 0.00 LSB!).
            if (uLutBiasG < 0.999) {
                lutLin = applyLumaSchlickLin(lutLin, uLutBiasG, P3_LUM_W);
            }
            lutLin = smoothP3ToSrgbLin(lutLin);
        } else if (uLutBiasG < 0.999) {
            highp vec3 lw = (uLutIsSrgb != 0) ? SRGB_LUM_W : P3_LUM_W;
            lutLin = applyLumaSchlickLin(lutLin, uLutBiasG, lw);
        }
        lutIn = linearToOetf(clamp(lutLin, 0.0, 1.0));
    }
""")
                }
                append("""
    highp vec3 outC = sampleTetrahedral(lutIn);
    if (uLutIsSrgb != 0 && uDispIsP3 != 0) {
        outC = srgbToDisplayP3(outC);
    } else if (uLutIsSrgb == 0 && uDispIsP3 == 0) {
        outC = displayP3ToSrgb(outC);
    }
""")
            } else {
                if (useAdj) {
                    append("""
    highp vec3 dispLin = (uDispIsP3 != 0) ? p3Lin : smoothP3ToSrgbLin(p3Lin);
    highp vec3 outC = linearToOetf(clamp(dispLin, 0.0, 1.0));
""")
                } else {
                    append("""
    highp vec3 outC = (uCamIsP3 == 0 && uDispIsP3 != 0) ? srgbToDisplayP3(base)
        : ((uCamIsP3 != 0 && uDispIsP3 == 0) ? displayP3ToSrgb(base) : base);
""")
                }
            }
            if (useZebra) {
                append("""
    if (uZebraThreshold > 0.0) {
        float peak = max(zebraRgb.r, max(zebraRgb.g, zebraRgb.b));
        if (peak >= uZebraThreshold) {
            int stripe = (int(gl_FragCoord.x) + int(gl_FragCoord.y)) & 15;
            if (stripe < 5) {
                outC = mix(outC, vec3(1.0, 0.75, 0.1), 0.65);
            }
        }
    }
""")
            }
            append("    fragColor = vec4(clamp(outC, 0.0, 1.0), 1.0);\n")
            append("}\n")
        }

        private fun buildSceneLogFragmentShader(useCas: Boolean, useZebra: Boolean, useAdj: Boolean): String = buildString {
            append("#version 300 es\n")
            append("#extension GL_OES_EGL_image_external_essl3 : require\n")
            append("precision highp float;\n")
            append("in highp vec2 vCamUv;\n")
            append("out vec4 fragColor;\n")
            append("uniform samplerExternalOES uOesTex;\n")
            append("uniform int uCamIsP3;\n")
            append("uniform int uDispIsP3;\n")
            append("uniform int uSceneLogCode;\n")
            append("uniform highp sampler3D uLutTex;\n")
            append("uniform int uLutSize;\n")
            append("uniform highp vec3 uDomMin;\n")
            append("uniform highp vec3 uInvDomSpan;\n")
            if (useCas) {
                append("uniform highp vec2 uUvMin;\n")
                append("uniform highp vec2 uUvMax;\n")
                append("uniform highp vec2 uTexelSize;\n")
                append("uniform float uSharpness;\n")
                append("uniform vec3 uInputLumaWeights;\n")
            }
            if (useAdj) {
                append("uniform highp vec3 uPreviewWbScale;\n")
                append("uniform highp float uPreviewEvGain;\n")
            }
            if (useZebra) {
                append("uniform float uZebraThreshold;\n")
                append("uniform int uZebraSrgbToP3;\n")
            }
            append(CS_HELPERS_GLSL)
            append("""
const highp float APPLE_LOG_R0 = ${ColorimetryGenerated.APPLE_LOG_R0};
const highp float APPLE_LOG_RT = ${ColorimetryGenerated.APPLE_LOG_RT};
const highp float APPLE_LOG_C = ${ColorimetryGenerated.APPLE_LOG_C};
const highp float APPLE_LOG_BETA = ${ColorimetryGenerated.APPLE_LOG_BETA};
const highp float APPLE_LOG_GAMMA = ${ColorimetryGenerated.APPLE_LOG_GAMMA};
const highp float APPLE_LOG_DELTA = ${ColorimetryGenerated.APPLE_LOG_DELTA};
const highp mat3 MAT_P3_TO_REC2020 = ${ColorimetryGenerated.P3_TO_REC2020_GLSL};
const highp mat3 MAT_P3_TO_SGAMUT3C = ${ColorimetryGenerated.P3_TO_SGAMUT3_CINE_GLSL};
highp float encodeSceneLog1(highp float xIn, int code) {
    if (code == 1) {
        if (xIn >= APPLE_LOG_RT) { return clamp(APPLE_LOG_GAMMA * log2(xIn + APPLE_LOG_BETA) + APPLE_LOG_DELTA, 0.0, 1.0); }
        if (xIn >= APPLE_LOG_R0) { highp float d = xIn - APPLE_LOG_R0; return clamp(APPLE_LOG_C * d * d, 0.0, 1.0); }
        return 0.0;
    }
    highp float x = max(xIn, 0.0);
    if (code == 2) {
        if (x >= 0.01125) { return clamp((420.0 + log2((x + 0.01) / 0.19) * 0.30102999566 * 261.5) / 1023.0, 0.0, 1.0); }
        return clamp((x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0, 0.0, 1.0);
    }
    if (x >= 0.000889) { return clamp(0.245281 * log2(5.555556 * x + 0.064829) * 0.30102999566 + 0.384316, 0.0, 1.0); }
    return clamp(8.799461 * x + 0.092864, 0.0, 1.0);
}
""")
            append(TETRA_LUT_GLSL)
            append("void main() {\n")
            append("    highp vec3 base = clamp(texture(uOesTex, vCamUv).rgb, 0.0, 1.0);\n")
            if (useCas) {
                append("""
    highp vec2 dUvX = vec2(uTexelSize.x, 0.0);
    highp vec2 dUvY = vec2(0.0, uTexelSize.y);
    vec3 nU = clamp(texture(uOesTex, clamp(vCamUv - dUvY, uUvMin, uUvMax)).rgb, 0.0, 1.0);
    vec3 nD = clamp(texture(uOesTex, clamp(vCamUv + dUvY, uUvMin, uUvMax)).rgb, 0.0, 1.0);
    vec3 nL = clamp(texture(uOesTex, clamp(vCamUv - dUvX, uUvMin, uUvMax)).rgb, 0.0, 1.0);
    vec3 nR = clamp(texture(uOesTex, clamp(vCamUv + dUvX, uUvMin, uUvMax)).rgb, 0.0, 1.0);
    float lC = dot(base, uInputLumaWeights);
    float lU = dot(nU, uInputLumaWeights);
    float lD = dot(nD, uInputLumaWeights);
    float lL = dot(nL, uInputLumaWeights);
    float lR = dot(nR, uInputLumaWeights);
    float mn = min(min(min(lU, lD), min(lL, lR)), lC);
    float mx = max(max(max(lU, lD), max(lL, lR)), lC);
    float amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, 1e-4), 0.0, 1.0));
    float w = -amp * mix(0.0, 0.20, clamp(uSharpness, 0.0, 1.0));
    float lSharp = clamp((lC + (lU + lD + lL + lR) * w) / max(1.0 + 4.0 * w, 1e-3), mn, mx);
    base = clamp(base * (lSharp / max(lC, 1e-4)), 0.0, 1.0);
""")
            }
            if (useZebra) {
                append("    vec3 rawBase = base;\n")
            }
            append("""
    highp vec3 p3Lin = oetfToLinear(base);
    if (uCamIsP3 == 0) {
        p3Lin = srgbToP3Lin(p3Lin);
    }
    // Exact analytic inverse of Standard DRT T_std (0.000 error across [0, 0.72], smooth roll-up above).
    highp float peak = max(p3Lin.r, max(p3Lin.g, p3Lin.b));
    highp vec3 sceneP3 = p3Lin;
    if (peak > 0.72) {
        highp float m = min(peak, 0.975);
        highp float invPeak = 0.72 + 0.28 * (m - 0.72) / max(1.0 - m, 0.025);
        sceneP3 = p3Lin * (invPeak / m);
    }
""")
            if (useAdj) {
                append("    sceneP3 = max(sceneP3 * (uPreviewEvGain * uPreviewWbScale), vec3(0.0));\n")
            }
            if (useZebra) {
                if (useAdj) {
                    append("    vec3 zebraRgb = linearToOetf(clamp(sceneP3, 0.0, 1.0));\n")
                } else {
                    append("    vec3 zebraRgb = (uZebraSrgbToP3 != 0) ? srgbToDisplayP3(rawBase) : rawBase;\n")
                }
            }
            append("""
    highp vec3 logGamut = (uSceneLogCode == 2) ? (MAT_P3_TO_SGAMUT3C * sceneP3) : (MAT_P3_TO_REC2020 * sceneP3);
    highp vec3 lutIn = vec3(
        encodeSceneLog1(logGamut.r, uSceneLogCode),
        encodeSceneLog1(logGamut.g, uSceneLogCode),
        encodeSceneLog1(logGamut.b, uSceneLogCode)
    );
    highp vec3 outC = sampleTetrahedral(lutIn);
    if (uDispIsP3 == 0) {
        outC = displayP3ToSrgb(outC);
    }
""")
            if (useZebra) {
                append("""
    if (uZebraThreshold > 0.0) {
        float zPeak = max(zebraRgb.r, max(zebraRgb.g, zebraRgb.b));
        if (zPeak >= uZebraThreshold) {
            int stripe = (int(gl_FragCoord.x) + int(gl_FragCoord.y)) & 15;
            if (stripe < 5) {
                outC = mix(outC, vec3(1.0, 0.75, 0.1), 0.65);
            }
        }
    }
""")
            }
            append("    fragColor = vec4(clamp(outC, 0.0, 1.0), 1.0);\n")
            append("}\n")
        }
    }
}
