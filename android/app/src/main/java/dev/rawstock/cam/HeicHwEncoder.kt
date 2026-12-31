package dev.rawstock.cam

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Build
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit

data class HeicEncoderCapability(
    val supported: Boolean,
    val codecName: String,
    val isHardware: Boolean,
    val supportsMain10P010: Boolean,
    val colorFormat: Int,
    val supportsCq: Boolean = false
)

data class HeicEncodeResult(
    val ok: Boolean,
    val codecName: String,
    val isHardware: Boolean,
    val bitDepth: Int,
    val bytes: Long,
    val elapsedMs: Long,
    val error: String? = null,
    val bitrateBps: Int = 0,
    val bitrateFallback: Boolean = false,
    val initMs: Long = 0L,
    val copyMs: Long = 0L,
    val hwEncodeMs: Long = 0L,
    val muxMs: Long = 0L,
    val reuseMode: String = "cold",
    val copyPath: String = "",
    val directUnsupported: Boolean = false,
    val rawStride: Int = 0,
    val strideBytes: Int = 0,
    val rawSliceH: Int = 0,
    val sliceH: Int = 0,
    val inBufCap: Int = 0,
    val pfdUntouched: Boolean = true,
    val fillFailed: Boolean = false
)

/**
 * Pure zero-dependency Android hardware ASIC HEIC encoder (`MediaCodec` HEVC Main10 `P010`
 * -> `MediaMuxer(MUXER_OUTPUT_FORMAT_HEIF)`).
 *
 * v1.0.6 Pareto upgrades (zero IQ compromise):
 * - Direct-to-MediaCodec zero-copy input (`encodeDirectP010ToFd`): Rust writes physically-rotated
 *   strided `P010` straight into Codec2's input `DirectByteBuffer` while GPU stripes execute
 *   (kills both the `75.5 MiB` `rgb10` buffer and the `37.7 MiB` `p010Pool` + `83 ms` Java copy!).
 * - 3-tier warm `MediaCodec` reuse (`prewarm` during HAL shutter wait -> `flush()` + IDR sync on
 *   consecutive shots -> `reset()` on size change -> `cold` fallback) with automatic fail-closed
 *   retry and instant non-blocking `releaseWarmCodec()` on pause/idle so background power = 0 mW.
 */
object HeicHwEncoder {
    private const val MIME_HEVC = MediaFormat.MIMETYPE_VIDEO_HEVC
    private const val COLOR_P010 = 0x36 // MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010 (API 33+)
    @Suppress("DEPRECATION")
    private const val COLOR_NV12_FALLBACK = MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar

    private data class CachedCodec(
        val cap: HeicEncoderCapability,
        val info: MediaCodecInfo?,
        val caps: MediaCodecInfo.CodecCapabilities?
    )

    private class WarmCodec(
        val codec: MediaCodec,
        val codecName: String,
        var width: Int,
        var height: Int,
        var use10: Boolean,
        var quality: Int,
        var appliedBitrate: Int,
        var bitrateFallback: Boolean,
        var hasEncodedFrame: Boolean = false,
        var cachedOutputFormat: MediaFormat? = null,
        var cachedCsd0: ByteArray? = null
    ) {
        fun matches(w: Int, h: Int, u10: Boolean, q: Int): Boolean =
            width == w && height == h && use10 == u10 && quality == q

        fun releaseQuietly() {
            try { codec.stop() } catch (_: Throwable) {}
            try { codec.release() } catch (_: Throwable) {}
        }
    }

    @Volatile private var cached: CachedCodec? = null
    @Volatile private var flushReuseSupported = true
    @Volatile private var directInputUnsupported = false

    private val stateLock = Any()
    private var warmCodec: WarmCodec? = null
    private var releaseGen: Long = 0L
    private var prewarmTokenSeq: Long = 0L
    private var inFlightPrewarmToken: Long = -1L
    private var inFlightPrewarmKey: String? = null
    private var inFlightPrewarmFuture: Future<*>? = null

    private val prewarmExec = java.util.concurrent.ThreadPoolExecutor(
        1, 1, 15L, java.util.concurrent.TimeUnit.SECONDS,
        java.util.concurrent.LinkedBlockingQueue()
    ) { r ->
        Thread({
            try { NativeBridge.pinCurrentThreadNonPrime() } catch (_: Throwable) {}
            r.run()
        }, "rawstock-heic-codec").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }

    fun probeCapability(): HeicEncoderCapability {
        cached?.let { return it.cap }
        val found = try {
            val list = MediaCodecList(MediaCodecList.REGULAR_CODECS)
            var bestHw8: CachedCodec? = null
            var bestSw: CachedCodec? = null
            var foundMain10: CachedCodec? = null
            for (info in list.codecInfos) {
                if (!info.isEncoder) continue
                if (!info.supportedTypes.any { it.equals(MIME_HEVC, ignoreCase = true) }) continue
                val caps = try { info.getCapabilitiesForType(MIME_HEVC) } catch (_: Exception) { continue }
                val isHw = if (Build.VERSION.SDK_INT >= 29) !info.isSoftwareOnly
                else !info.name.contains("OMX.google.", ignoreCase = true) && !info.name.contains("c2.android.", ignoreCase = true)
                val hasMain10 = caps.profileLevels.any {
                    it.profile == MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10 ||
                        it.profile == MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10HDR10
                }
                val hasP010 = Build.VERSION.SDK_INT >= 33 && caps.colorFormats.any { it == COLOR_P010 }
                val supportsCq = try {
                    caps.encoderCapabilities?.isBitrateModeSupported(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ) == true
                } catch (_: Exception) { false }
                if (isHw && hasMain10 && hasP010) {
                    foundMain10 = CachedCodec(HeicEncoderCapability(true, info.name, true, true, COLOR_P010, supportsCq), info, caps)
                    break
                }
                if (isHw && bestHw8 == null) {
                    val fmt = caps.colorFormats.firstOrNull {
                        it == COLOR_NV12_FALLBACK || it == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
                    } ?: COLOR_NV12_FALLBACK
                    bestHw8 = CachedCodec(HeicEncoderCapability(true, info.name, true, false, fmt, supportsCq), info, caps)
                } else if (bestSw == null) {
                    bestSw = CachedCodec(HeicEncoderCapability(true, info.name, false, false, COLOR_NV12_FALLBACK, supportsCq), info, caps)
                }
            }
            foundMain10 ?: bestHw8 ?: bestSw ?: CachedCodec(HeicEncoderCapability(false, "none", false, false, 0), null, null)
        } catch (_: Exception) {
            CachedCodec(HeicEncoderCapability(false, "error", false, false, 0), null, null)
        }
        cached = found
        return found.cap
    }

    /**
     * Checks whether the active hardware HEVC encoder advertises support for `(width, height)`,
     * used to gate physically-rotated upright portrait HEIC (`3072x4096`) without `irot` metadata.
     */
    fun supportsEncodedSize(width: Int, height: Int): Boolean {
        val cap = probeCapability()
        if (!cap.supported) return false
        val w = width and 1.inv()
        val h = height and 1.inv()
        if (w < 16 || h < 16) return false
        return try {
            cached?.caps?.videoCapabilities?.isSizeSupported(w, h) ?: (w >= h)
        } catch (_: Exception) {
            w >= h
        }
    }

    /**
     * Pre-warms a hardware HEVC `MediaCodec` asynchronously during the `~185 ms` Camera2 HAL
     * capture exposure/readout window so even the very first cold HEIC shot pays `~0 ms` init!
     * No-op when a matching codec is already warm or prewarming.
     */
    fun prewarmAsync(width: Int, height: Int, quality: Int = 92) {
        val w = width and 1.inv()
        val h = height and 1.inv()
        if (w < 16 || h < 16) return
        val key = "${w}x${h}x10x${quality}"
        val gen: Long
        val token: Long
        synchronized(stateLock) {
            val cur = warmCodec
            if (cur != null && cur.matches(w, h, true, quality)) return
            if (inFlightPrewarmKey == key && inFlightPrewarmFuture?.isDone == false) return
            gen = releaseGen
            token = ++prewarmTokenSeq
            inFlightPrewarmToken = token
            inFlightPrewarmKey = key
            inFlightPrewarmFuture = try {
                prewarmExec.submit {
                    try {
                        // Run MediaCodecList probe & size gate off the caller (`rawstock-cam2`) thread!
                        val cap = probeCapability()
                        if (!cap.supported || !cap.supportsMain10P010 || !supportsEncodedSize(w, h)) return@submit
                        val existing = synchronized(stateLock) {
                            if (releaseGen != gen) null
                            else warmCodec?.also { warmCodec = null }
                        }
                        if (synchronized(stateLock) { releaseGen != gen }) {
                            existing?.releaseQuietly()
                            return@submit
                        }
                        val created = if (existing != null) {
                            try {
                                reconfigureWarmCodec(existing, cap, w, h, use10 = true, quality = quality)
                            } catch (_: Throwable) {
                                existing.releaseQuietly()
                                createFreshWarmCodec(cap, w, h, use10 = true, quality = quality)
                            }
                        } else {
                            createFreshWarmCodec(cap, w, h, use10 = true, quality = quality)
                        }
                        var discard: WarmCodec? = null
                        synchronized(stateLock) {
                            if (releaseGen == gen && warmCodec == null) {
                                warmCodec = created
                            } else {
                                discard = created
                            }
                        }
                        discard?.releaseQuietly()
                    } catch (_: Throwable) {
                        // Ignore prewarm failures; capture path will cleanly create or fall back to JPG.
                    } finally {
                        synchronized(stateLock) {
                            if (inFlightPrewarmToken == token) {
                                inFlightPrewarmToken = -1L
                                inFlightPrewarmKey = null
                                inFlightPrewarmFuture = null
                            }
                        }
                    }
                }
            } catch (_: Throwable) {
                if (inFlightPrewarmToken == token) {
                    inFlightPrewarmToken = -1L
                    inFlightPrewarmKey = null
                    inFlightPrewarmFuture = null
                }
                null
            }
        }
    }

    /**
     * Releases any parked warm `MediaCodec` asynchronously off the caller/UI thread and invalidates
     * in-flight prewarms so background/idle hardware codec residency stays at 0 mW.
     */
    fun releaseWarmCodec() {
        val old: WarmCodec?
        synchronized(stateLock) {
            releaseGen++
            old = warmCodec
            warmCodec = null
            inFlightPrewarmToken = -1L
            inFlightPrewarmKey = null
            inFlightPrewarmFuture = null
        }
        if (old != null) {
            try {
                prewarmExec.execute { old.releaseQuietly() }
            } catch (_: Throwable) {
                old.releaseQuietly()
            }
        }
    }

    private fun buildEncodeFormat(
        cap: HeicEncoderCapability,
        w: Int,
        h: Int,
        use10: Boolean,
        quality: Int,
        bps: Int,
        wideGamutP3: Boolean,
        enableAdvancedOpts: Boolean = true,
        vendorParams: Set<String> = emptySet()
    ): MediaFormat {
        val bitrateMode = if (cap.supportsCq) {
            MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ
        } else {
            MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR
        }
        return MediaFormat.createVideoFormat(MIME_HEVC, w, h).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, if (use10) COLOR_P010 else cap.colorFormat)
            setInteger(
                MediaFormat.KEY_PROFILE,
                if (use10) MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10
                else MediaCodecInfo.CodecProfileLevel.HEVCProfileMain
            )
            setInteger(MediaFormat.KEY_BITRATE_MODE, bitrateMode)
            if (bitrateMode == MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ) {
                setInteger(MediaFormat.KEY_QUALITY, quality.coerceIn(70, 100))
            }
            setInteger(MediaFormat.KEY_FRAME_RATE, 1)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 0)
            if (Build.VERSION.SDK_INT >= 29) {
                setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
            }
            if (enableAdvancedOpts) {
                if (Build.VERSION.SDK_INT >= 26) {
                    setInteger(MediaFormat.KEY_LATENCY, 1)
                }
                val padW = ((w + 127) and 127.inv()).toLong()
                val padH = ((h + 63) and 63.inv()).toLong()
                val maxInBytes = (padW * padH * 3L + 1_048_576L).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, maxInBytes)
                if (Build.VERSION.SDK_INT >= 31 && use10 && !cap.supportsCq) {
                    setInteger(MediaFormat.KEY_VIDEO_QP_I_MIN, 10)
                    setInteger(MediaFormat.KEY_VIDEO_QP_I_MAX, 18)
                    // Qualcomm Codec2 single-frame VBR encodes frame 0 with firmware default init_qp_i (~34)
                    // unless vendor initial-QP / QP-range extensions are explicitly enabled (verified via supportedVendorParameters).
                    if ("vendor.qti-ext-enc-initial-qp.qp-i-enable" in vendorParams &&
                        "vendor.qti-ext-enc-initial-qp.qp-i" in vendorParams
                    ) {
                        setInteger("vendor.qti-ext-enc-initial-qp.qp-i-enable", 1)
                        setInteger("vendor.qti-ext-enc-initial-qp.qp-i", 16)
                    }
                    if ("vendor.qti-ext-enc-qp-range.qp-i-min" in vendorParams &&
                        "vendor.qti-ext-enc-qp-range.qp-i-max" in vendorParams
                    ) {
                        setInteger("vendor.qti-ext-enc-qp-range.qp-i-min", 10)
                        setInteger("vendor.qti-ext-enc-qp-range.qp-i-max", 18)
                    }
                }
            }
            setInteger(MediaFormat.KEY_BIT_RATE, bps)
            // Keep BT.709 limited-range VUI so YUV->RGB matrix inversion is exact; when wideGamutP3=true,
            // post-mux `patchHeifWithDisplayP3Icc()` injects ISO/IEC 23008-12 `colr` (`prof`) Display P3 ICC!
            @Suppress("UNUSED_EXPRESSION")
            wideGamutP3
            setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT709)
            setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_SDR_VIDEO)
            setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED)
        }
    }

    private fun computeBitrateTargets(cap: HeicEncoderCapability, w: Int, h: Int): Pair<Int, Int> {
        val rawTarget = if (!cap.supportsCq) {
            // Archival 10-bit still VBR (~12 bits/px budget, capped at 160 Mbps) so c2.qti.hevc.encoder
            // preserves fine texture instead of over-compressing to ~0.4 MB / 0.26 bpp!
            (w.toLong() * h.toLong() * 12L).coerceIn(24_000_000L, 160_000_000L).toInt()
        } else {
            (w.toLong() * h.toLong() * 2L).coerceIn(2_000_000L, 40_000_000L).toInt()
        }
        val rawFallback = (w.toLong() * h.toLong() * 5L).coerceIn(8_000_000L, 40_000_000L).toInt()
        val brRange = try { cached?.caps?.videoCapabilities?.bitrateRange } catch (_: Exception) { null }
        val target = if (brRange != null) rawTarget.coerceIn(brRange.lower, brRange.upper) else rawTarget
        val fallback = if (brRange != null) rawFallback.coerceIn(brRange.lower, brRange.upper) else rawFallback
        return target to fallback
    }

    private fun configureAndStart(
        codec: MediaCodec,
        cap: HeicEncoderCapability,
        w: Int,
        h: Int,
        use10: Boolean,
        quality: Int,
        wideGamutP3: Boolean = false
    ): Pair<Int, Boolean> {
        val (targetBitrate, fallbackBitrate) = computeBitrateTargets(cap, w, h)
        val vendorParams: Set<String> = if (Build.VERSION.SDK_INT >= 31 && use10 && !cap.supportsCq) {
            try { codec.supportedVendorParameters.toSet() } catch (_: Throwable) { emptySet() }
        } else emptySet()
        var appliedBitrate = targetBitrate
        var usedFallback = false
        try {
            codec.configure(
                buildEncodeFormat(cap, w, h, use10, quality, targetBitrate, wideGamutP3, enableAdvancedOpts = true, vendorParams = vendorParams),
                null, null, MediaCodec.CONFIGURE_FLAG_ENCODE
            )
            codec.start()
        } catch (_: Exception) {
            codec.reset()
            try {
                codec.configure(
                    buildEncodeFormat(cap, w, h, use10, quality, targetBitrate, wideGamutP3, enableAdvancedOpts = false),
                    null, null, MediaCodec.CONFIGURE_FLAG_ENCODE
                )
                codec.start()
            } catch (e: Exception) {
                if (fallbackBitrate == targetBitrate) throw e
                codec.reset()
                codec.configure(
                    buildEncodeFormat(cap, w, h, use10, quality, fallbackBitrate, wideGamutP3, enableAdvancedOpts = false),
                    null, null, MediaCodec.CONFIGURE_FLAG_ENCODE
                )
                codec.start()
                appliedBitrate = fallbackBitrate
                usedFallback = true
            }
        }
        return appliedBitrate to usedFallback
    }

    private fun createFreshWarmCodec(
        cap: HeicEncoderCapability,
        w: Int,
        h: Int,
        use10: Boolean,
        quality: Int,
        wideGamutP3: Boolean = false
    ): WarmCodec {
        val codec = MediaCodec.createByCodecName(cap.codecName)
        return try {
            val (bps, fb) = configureAndStart(codec, cap, w, h, use10, quality, wideGamutP3)
            WarmCodec(codec, cap.codecName, w, h, use10, quality, bps, fb, hasEncodedFrame = false)
        } catch (t: Throwable) {
            try { codec.release() } catch (_: Throwable) {}
            throw t
        }
    }

    private fun reconfigureWarmCodec(
        wc: WarmCodec,
        cap: HeicEncoderCapability,
        w: Int,
        h: Int,
        use10: Boolean,
        quality: Int,
        wideGamutP3: Boolean = false
    ): WarmCodec {
        wc.codec.reset()
        val (bps, fb) = configureAndStart(wc.codec, cap, w, h, use10, quality, wideGamutP3)
        wc.width = w
        wc.height = h
        wc.use10 = use10
        wc.quality = quality
        wc.appliedBitrate = bps
        wc.bitrateFallback = fb
        wc.hasEncodedFrame = false
        wc.cachedOutputFormat = null
        wc.cachedCsd0 = null
        return wc
    }

    private fun checkoutCodec(
        cap: HeicEncoderCapability,
        w: Int,
        h: Int,
        use10: Boolean,
        quality: Int,
        wideGamutP3: Boolean,
        forceCold: Boolean
    ): Triple<WarmCodec, String, Long> {
        val key = "${w}x${h}x${if (use10) 10 else 8}x${quality}"
        if (!forceCold) {
            val fut = synchronized(stateLock) {
                if (inFlightPrewarmKey == key) inFlightPrewarmFuture else null
            }
            if (fut != null) {
                try { fut.get(300L, TimeUnit.MILLISECONDS) } catch (_: Throwable) {}
            }
        }
        val parked: WarmCodec?
        val gen: Long
        synchronized(stateLock) {
            gen = releaseGen
            parked = if (forceCold) null else warmCodec?.also { warmCodec = null }
        }
        if (parked != null) {
            if (parked.matches(w, h, use10, quality)) {
                if (!parked.hasEncodedFrame) {
                    return Triple(parked, "prewarm", gen)
                }
                if (flushReuseSupported) {
                    try {
                        parked.codec.flush()
                        val syncParams = Bundle().apply {
                            putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0)
                        }
                        try { parked.codec.setParameters(syncParams) } catch (_: Throwable) {}
                        return Triple(parked, "flush", gen)
                    } catch (_: Throwable) {
                        flushReuseSupported = false
                    }
                }
                try {
                    return Triple(reconfigureWarmCodec(parked, cap, w, h, use10, quality, wideGamutP3), "reset", gen)
                } catch (_: Throwable) {
                    parked.releaseQuietly()
                }
            } else {
                try {
                    return Triple(reconfigureWarmCodec(parked, cap, w, h, use10, quality, wideGamutP3), "reset", gen)
                } catch (_: Throwable) {
                    parked.releaseQuietly()
                }
            }
        }
        return Triple(createFreshWarmCodec(cap, w, h, use10, quality, wideGamutP3), "cold", gen)
    }

    private fun releaseCodecAsync(wc: WarmCodec) {
        try {
            prewarmExec.execute {
                wc.releaseQuietly()
                try { NativeBridge.purgeNativeHeap() } catch (_: Throwable) {}
            }
        } catch (_: Throwable) {
            wc.releaseQuietly()
        }
    }

    private fun parkOrReleaseCodec(wc: WarmCodec?, genAtCheckout: Long, keepWarm: Boolean, healthy: Boolean) {
        if (wc == null) return
        if (!keepWarm || !healthy) {
            releaseCodecAsync(wc)
            return
        }
        var shouldRelease = false
        synchronized(stateLock) {
            if (releaseGen == genAtCheckout && warmCodec == null) {
                warmCodec = wc
            } else {
                shouldRelease = true
            }
        }
        if (shouldRelease) releaseCodecAsync(wc)
    }

    private fun cloneOutputFormatWithCsd(
        outFmt: MediaFormat?,
        fallbackFmt: MediaFormat?,
        fallbackCsd0: ByteArray?,
        w: Int,
        h: Int
    ): MediaFormat {
        val csdSrc = outFmt?.getByteBuffer("csd-0") ?: fallbackFmt?.getByteBuffer("csd-0")
        return MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_IMAGE_ANDROID_HEIC, w, h).apply {
            setInteger(MediaFormat.KEY_IS_DEFAULT, 1)
            val srcFmt = if (outFmt?.containsKey(MediaFormat.KEY_PROFILE) == true) outFmt else (fallbackFmt ?: outFmt)
            if (srcFmt != null) {
                if (srcFmt.containsKey(MediaFormat.KEY_PROFILE)) setInteger(MediaFormat.KEY_PROFILE, srcFmt.getInteger(MediaFormat.KEY_PROFILE))
                if (srcFmt.containsKey(MediaFormat.KEY_COLOR_STANDARD)) setInteger(MediaFormat.KEY_COLOR_STANDARD, srcFmt.getInteger(MediaFormat.KEY_COLOR_STANDARD))
                if (srcFmt.containsKey(MediaFormat.KEY_COLOR_TRANSFER)) setInteger(MediaFormat.KEY_COLOR_TRANSFER, srcFmt.getInteger(MediaFormat.KEY_COLOR_TRANSFER))
                if (srcFmt.containsKey(MediaFormat.KEY_COLOR_RANGE)) setInteger(MediaFormat.KEY_COLOR_RANGE, srcFmt.getInteger(MediaFormat.KEY_COLOR_RANGE))
            }
            if (csdSrc != null) {
                val dup = csdSrc.duplicate()
                val copy = ByteBuffer.allocateDirect(dup.remaining()).apply { put(dup).flip() }
                setByteBuffer("csd-0", copy)
            } else if (fallbackCsd0 != null && fallbackCsd0.isNotEmpty()) {
                val copy = ByteBuffer.allocateDirect(fallbackCsd0.size).apply { put(fallbackCsd0).flip() }
                setByteBuffer("csd-0", copy)
            }
        }
    }

    private data class DrainMuxResult(
        val ok: Boolean,
        val bytes: Long,
        val hwEncodeMs: Long,
        val muxMs: Long,
        val muxerStarted: Boolean,
        val pfdTouched: Boolean,
        val error: String? = null
    )

    private fun drainAndMuxHeic(
        wc: WarmCodec,
        pfd: ParcelFileDescriptor,
        w: Int,
        h: Int,
        orientationHintDeg: Int,
        tQueueDone: Long,
        requireKeyFrame: Boolean,
        wideGamutP3: Boolean,
        radiometryJson: String? = null
    ): DrainMuxResult {
        var muxer: MediaMuxer? = null
        var muxerStarted = false
        var pfdTouched = false
        var totalBytes = 0L
        var hwEncodeMs = 0L
        var muxMs = 0L
        var ok = false
        try {
            val normRot = ((orientationHintDeg % 360) + 360) % 360
            val info = MediaCodec.BufferInfo()
            var trackIdx = -1
            var observedFmt: MediaFormat? = null
            var codecConfigBytes: ByteArray? = null
            var done = false
            val deadlineMs = SystemClock.elapsedRealtime() + 5_000L
            while (!done && SystemClock.elapsedRealtime() < deadlineMs) {
                val outIdx = wc.codec.dequeueOutputBuffer(info, 250_000L)
                when {
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val fmt = wc.codec.outputFormat
                        observedFmt = fmt
                        // Never overwrite cached format that has csd-0 with one that omits csd-0!
                        if (fmt.getByteBuffer("csd-0") != null || wc.cachedOutputFormat == null) {
                            wc.cachedOutputFormat = fmt
                        }
                    }
                    outIdx >= 0 -> {
                        val outBuf = wc.codec.getOutputBuffer(outIdx)
                        val isConfig = (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                        if (outBuf != null && info.size > 0 && isConfig) {
                            val bytes = ByteArray(info.size)
                            outBuf.position(info.offset)
                            outBuf.limit(info.offset + info.size)
                            outBuf.get(bytes)
                            codecConfigBytes = bytes
                            wc.cachedCsd0 = bytes
                        } else if (outBuf != null && info.size > 0) {
                            if (!muxerStarted) {
                                // Defer BOTH MediaMuxer construction and start() until the first valid
                                // coded sample arrives so any flush-reuse rejection never touches `pfd`!
                                if (requireKeyFrame && (info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME) == 0) {
                                    wc.codec.releaseOutputBuffer(outIdx, false)
                                    return DrainMuxResult(
                                        false, 0L, (SystemClock.elapsedRealtime() - tQueueDone).coerceAtLeast(0L),
                                        0L, muxerStarted = false, pfdTouched = false, error = "HEIC flush 复用未输出关键帧"
                                    )
                                }
                                val curFmt = observedFmt ?: try { wc.codec.outputFormat } catch (_: Throwable) { null }
                                val trackFmt = cloneOutputFormatWithCsd(
                                    curFmt, wc.cachedOutputFormat, codecConfigBytes ?: wc.cachedCsd0, w, h
                                )
                                if (trackFmt.getByteBuffer("csd-0") == null) {
                                    wc.codec.releaseOutputBuffer(outIdx, false)
                                    return DrainMuxResult(
                                        false, 0L, (SystemClock.elapsedRealtime() - tQueueDone).coerceAtLeast(0L),
                                        0L, muxerStarted = false, pfdTouched = false, error = "HEIC 缺少 csd-0 序列头"
                                    )
                                }
                                pfdTouched = true
                                val m = MediaMuxer(pfd.fileDescriptor, MediaMuxer.OutputFormat.MUXER_OUTPUT_HEIF)
                                muxer = m
                                if (normRot == 90 || normRot == 180 || normRot == 270) {
                                    try { m.setOrientationHint(normRot) } catch (_: Throwable) {}
                                }
                                trackIdx = m.addTrack(trackFmt)
                                m.start()
                                muxerStarted = true
                            }
                            outBuf.position(info.offset)
                            outBuf.limit(info.offset + info.size)
                            muxer!!.writeSampleData(trackIdx, outBuf, info)
                            totalBytes += info.size.toLong()
                        }
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) done = true
                        wc.codec.releaseOutputBuffer(outIdx, false)
                    }
                }
            }
            val tMuxStart = SystemClock.elapsedRealtime()
            hwEncodeMs = (tMuxStart - tQueueDone).coerceAtLeast(0L)
            if (muxerStarted) {
                muxer?.stop()
                muxer?.release()
                muxer = null
            }
            ok = done && muxerStarted && totalBytes > 1024L
            var patchErr: String? = null
            if (ok && (wideGamutP3 || !radiometryJson.isNullOrEmpty())) {
                // CAM-05: Inject ISO/IEC 23008-12 `colr(prof)` Display P3 ICC + `colr(nclx: 12,13,1,0)`
                // AND EXIF 2.32 `Exif` item (`Orientation = 1`) in one zero-copy tail patch!
                // Fail closed if injection fails so Camera2 deletes the incomplete/untagged HEIC and falls back to UltraHDR JPG!
                val patchedSize = patchHeifWithDisplayP3IccAndExif(pfd, radiometryJson)
                if (patchedSize == null) {
                    ok = false
                    patchErr = if (!radiometryJson.isNullOrEmpty()) "Display P3 colr/EXIF 注入失败" else "Display P3 colr 注入失败"
                } else if (patchedSize > totalBytes) {
                    totalBytes = patchedSize
                }
            }
            muxMs = (SystemClock.elapsedRealtime() - tMuxStart).coerceAtLeast(0L)
            return DrainMuxResult(ok, totalBytes, hwEncodeMs, muxMs, muxerStarted, pfdTouched, error = patchErr)
        } catch (t: Throwable) {
            return DrainMuxResult(
                false, totalBytes, (SystemClock.elapsedRealtime() - tQueueDone).coerceAtLeast(0L),
                0L, muxerStarted = muxerStarted, pfdTouched = pfdTouched, error = t.message ?: t.javaClass.simpleName
            )
        } finally {
            try { muxer?.release() } catch (_: Throwable) {}
        }
    }

    private fun readFullyAt(ch: java.nio.channels.FileChannel, buf: ByteBuffer, startOffset: Long): Int {
        var total = 0
        var off = startOffset
        while (buf.hasRemaining()) {
            val n = ch.read(buf, off)
            if (n <= 0) break
            total += n
            off += n
        }
        return total
    }

    private fun writeFullyAt(ch: java.nio.channels.FileChannel, buf: ByteBuffer, startOffset: Long): Boolean {
        var off = startOffset
        while (buf.hasRemaining()) {
            val n = ch.write(buf, off)
            if (n <= 0) return false
            off += n
        }
        return true
    }

    /**
     * Injects Display P3 ICC `colr(prof)` + `colr(nclx)` AND ISO/IEC 23008-12 EXIF 2.32 `Exif` item
     * into a finalized HEIF file descriptor opened `"rw"`.
     * Fast path (Android `MediaMuxer` writes trailing `meta`): reads only the trailing `meta`, patches
     * via Rust `patchHeicTailWithDisplayP3IccAndExif` using exact `metaOff`, and writes only the new
     * tail with zero `mdat` copy. If tail patch rejects structurally BEFORE any write, falls back to
     * bounded (`<= 32 MiB`) full-file `injectHeicDisplayP3IccAndExif`. Fail-closed on any IO/write error.
     */
    private fun patchHeifWithDisplayP3IccAndExif(pfd: ParcelFileDescriptor, radiometryJson: String?): Long? {
        return try {
            // Do NOT close fis/fos: closing them closes pfd.fileDescriptor!
            val chIn = java.io.FileInputStream(pfd.fileDescriptor).channel
            val chOut = java.io.FileOutputStream(pfd.fileDescriptor).channel
            val fileSize = chIn.size()
            if (fileSize < 64L) return null
            val hdr = ByteBuffer.allocate(16).order(java.nio.ByteOrder.BIG_ENDIAN)
            var off = 0L
            var metaOff = -1L
            var metaSize = -1L
            while (off + 8L <= fileSize) {
                hdr.clear()
                hdr.limit(8)
                if (readFullyAt(chIn, hdr, off) != 8) break
                hdr.flip()
                val sz32 = hdr.int.toLong() and 0xFFFFFFFFL
                val type = hdr.int
                val boxSize = when (sz32) {
                    0L -> fileSize - off
                    1L -> {
                        if (off + 16L > fileSize) break
                        hdr.clear()
                        hdr.limit(8)
                        if (readFullyAt(chIn, hdr, off + 8L) != 8) break
                        hdr.flip()
                        hdr.long
                    }
                    else -> sz32
                }
                if (boxSize < 8L || boxSize > fileSize - off) break
                if (type == 0x6D657461 /* 'meta' */) {
                    metaOff = off
                    metaSize = boxSize
                    break
                }
                off += boxSize
            }
            if (metaOff < 0L || metaSize !in 16L..(2L * 1024L * 1024L)) return null
            val hasExif = !radiometryJson.isNullOrEmpty()
            if (metaOff + metaSize == fileSize) {
                val metaBytes = ByteArray(metaSize.toInt())
                if (readFullyAt(chIn, ByteBuffer.wrap(metaBytes), metaOff) != metaBytes.size) return null
                val patchedTail = if (hasExif) {
                    NativeBridge.patchHeicTailWithDisplayP3IccAndExif(metaBytes, metaOff, radiometryJson!!)
                } else {
                    NativeBridge.patchHeicMetaWithDisplayP3Icc(metaBytes)
                }
                if (patchedTail != null) {
                    if (!writeFullyAt(chOut, ByteBuffer.wrap(patchedTail), metaOff)) return null
                    val newSize = metaOff + patchedTail.size.toLong()
                    if (newSize < fileSize) chOut.truncate(newSize)
                    return newSize
                }
                // Tail patch rejected structurally BEFORE any write -> bounded full-file fallback.
            }
            if (fileSize <= 32L * 1024L * 1024L) {
                val fullBytes = ByteArray(fileSize.toInt())
                if (readFullyAt(chIn, ByteBuffer.wrap(fullBytes), 0L) != fullBytes.size) return null
                val patched = if (hasExif) {
                    NativeBridge.injectHeicDisplayP3IccAndExif(fullBytes, radiometryJson!!)
                } else {
                    NativeBridge.injectHeicDisplayP3Icc(fullBytes)
                } ?: return null
                if (!writeFullyAt(chOut, ByteBuffer.wrap(patched), 0L)) return null
                val newSize = patched.size.toLong()
                if (newSize < fileSize) chOut.truncate(newSize)
                newSize
            } else {
                null
            }
        } catch (t: Throwable) {
            android.util.Log.w("RawstockHeic", "Display P3 colr/EXIF injection skipped: ${t.message}")
            null
        }
    }

    /**
     * Direct-to-MediaCodec zero-copy 10-bit `P010` HEIC encode: acquires the Codec2 input
     * `DirectByteBuffer` FIRST and lets [fillP010] write physically-rotated strided Y/UV planes
     * directly from Rust GPU stripes (zero `75.5 MiB` `rgb10`, zero `37.7 MiB` `p010Pool`, zero copy!).
     *
     * Sets `directUnsupported = true` if the device lacks 10-bit P010 or exposes non-direct/small
     * input buffers, allowing seamless fallback to [encodeP010BufferToFd].
     */
    fun encodeDirectP010ToFd(
        width: Int,
        height: Int,
        pfd: ParcelFileDescriptor,
        quality: Int = 92,
        wideGamutP3: Boolean = false,
        orientationHintDeg: Int = 0,
        keepWarm: Boolean = true,
        radiometryJson: String? = null,
        fillP010: (yBuf: ByteBuffer, yOffset: Int, yStride: Int, uvBuf: ByteBuffer, uvOffset: Int, uvStride: Int) -> Boolean
    ): HeicEncodeResult {
        val w = width and 1.inv()
        val h = height and 1.inv()
        val cap = probeCapability()
        if (directInputUnsupported || !cap.supported || !cap.supportsMain10P010 || w < 16 || h < 16) {
            return HeicEncodeResult(
                false, cap.codecName, cap.isHardware, 0, 0L, 0L,
                error = "HEIC 10-bit 直写不可用", directUnsupported = true
            )
        }
        val first = runDirectAttempt(cap, w, h, pfd, quality, wideGamutP3, orientationHintDeg, keepWarm, forceCold = false, radiometryJson = radiometryJson, fillP010 = fillP010)
        // If warm `flush()` reuse failed BEFORE muxer touched `pfd`, disable flush reuse and retry once cold!
        if (!first.ok && !first.directUnsupported && !first.fillFailed && first.reuseMode == "flush" && first.pfdUntouched) {
            flushReuseSupported = false
            val second = runDirectAttempt(cap, w, h, pfd, quality, wideGamutP3, orientationHintDeg, keepWarm, forceCold = true, radiometryJson = radiometryJson, fillP010 = fillP010)
            return second.copy(
                elapsedMs = first.elapsedMs + second.elapsedMs,
                initMs = first.initMs + second.initMs,
                hwEncodeMs = first.hwEncodeMs + second.hwEncodeMs,
                muxMs = first.muxMs + second.muxMs
            )
        }
        return first
    }

    private fun runDirectAttempt(
        cap: HeicEncoderCapability,
        w: Int,
        h: Int,
        pfd: ParcelFileDescriptor,
        quality: Int,
        wideGamutP3: Boolean,
        orientationHintDeg: Int,
        keepWarm: Boolean,
        forceCold: Boolean,
        radiometryJson: String?,
        fillP010: (yBuf: ByteBuffer, yOffset: Int, yStride: Int, uvBuf: ByteBuffer, uvOffset: Int, uvStride: Int) -> Boolean
    ): HeicEncodeResult {
        val t0 = SystemClock.elapsedRealtime()
        var wc: WarmCodec? = null
        var gen = 0L
        var reuseMode = "cold"
        var healthy = false
        try {
            val checked = checkoutCodec(cap, w, h, use10 = true, quality = quality, wideGamutP3 = wideGamutP3, forceCold = forceCold)
            wc = checked.first
            reuseMode = checked.second
            gen = checked.third

            var inIdx = wc.codec.dequeueInputBuffer(500_000L)
            if (inIdx < 0 && reuseMode == "flush") {
                flushReuseSupported = false
                wc.releaseQuietly()
                wc = createFreshWarmCodec(cap, w, h, use10 = true, quality = quality, wideGamutP3 = wideGamutP3)
                reuseMode = "cold"
                inIdx = wc.codec.dequeueInputBuffer(500_000L)
            }
            if (inIdx < 0) throw IllegalStateException("MediaCodec input timeout")

            val inBuf = wc.codec.getInputBuffer(inIdx)
            val inBufCap = inBuf?.capacity() ?: 0
            val inFmt = try { wc.codec.inputFormat } catch (_: Exception) { null }
            val rawStride = inFmt?.takeIf { it.containsKey(MediaFormat.KEY_STRIDE) }?.getInteger(MediaFormat.KEY_STRIDE) ?: 0
            val rawSliceH = inFmt?.takeIf { it.containsKey(MediaFormat.KEY_SLICE_HEIGHT) }?.getInteger(MediaFormat.KEY_SLICE_HEIGHT) ?: 0
            val strideBytes = resolveStrideBytes(rawStride, w, 2)
            val sliceH = maxOf(rawSliceH, h)
            val uvRows = h / 2
            val uvOffset = strideBytes.toLong() * sliceH.toLong()
            val needed = uvOffset + strideBytes.toLong() * uvRows.toLong()
            val initMs = (SystemClock.elapsedRealtime() - t0).coerceAtLeast(0L)

            val writeLen: Int
            val copyPath: String
            var fillMs = 0L
            if (inBuf != null && inBuf.isDirect && needed <= inBufCap.toLong() && needed <= Int.MAX_VALUE.toLong()) {
                inBuf.clear()
                copyPath = "direct_buf"
                val tFill = SystemClock.elapsedRealtime()
                val filled = fillP010(inBuf, 0, strideBytes, inBuf, uvOffset.toInt(), strideBytes)
                fillMs = (SystemClock.elapsedRealtime() - tFill).coerceAtLeast(0L)
                if (!filled) {
                    // Release input buffer cleanly by discarding codec (unfilled buffer cannot be un-dequeued).
                    return HeicEncodeResult(
                        false, cap.codecName, cap.isHardware, 0, 0L,
                        (SystemClock.elapsedRealtime() - t0 - fillMs).coerceAtLeast(0L),
                        error = "P010 直写失败", bitrateBps = wc.appliedBitrate, bitrateFallback = wc.bitrateFallback,
                        initMs = initMs, copyMs = 0L, reuseMode = reuseMode, copyPath = copyPath,
                        rawStride = rawStride, strideBytes = strideBytes, rawSliceH = rawSliceH, sliceH = sliceH,
                        inBufCap = inBufCap, pfdUntouched = true, fillFailed = true
                    )
                }
                writeLen = needed.toInt()
            } else {
                // Path B: Check 2-plane disjoint DirectByteBuffer via getInputImage(inIdx)
                val img = try { wc.codec.getInputImage(inIdx) } catch (_: Throwable) { null }
                val planes = img?.planes
                val canImgDirect = inBufCap > 0 && planes != null && planes.size == 2 &&
                    planes[0].pixelStride == 2 && planes[0].buffer.isDirect &&
                    planes[1].pixelStride == 4 && planes[1].buffer.isDirect &&
                    planes[0].rowStride >= w * 2 && planes[1].rowStride >= w * 2 &&
                    planes[0].buffer.capacity().toLong() >= planes[0].rowStride.toLong() * h.toLong() &&
                    planes[1].buffer.capacity().toLong() >= planes[1].rowStride.toLong() * uvRows.toLong() &&
                    inBufCap.toLong() >= planes[0].rowStride.toLong() * h.toLong() + planes[1].rowStride.toLong() * uvRows.toLong() &&
                    planes[0].buffer !== planes[1].buffer
                if (canImgDirect) {
                    val imgNonNull = img!!
                    val planesNonNull = planes!!
                    copyPath = "direct_img"
                    val filled = try {
                        val tFill = SystemClock.elapsedRealtime()
                        val ok = fillP010(planesNonNull[0].buffer, 0, planesNonNull[0].rowStride, planesNonNull[1].buffer, 0, planesNonNull[1].rowStride)
                        fillMs = (SystemClock.elapsedRealtime() - tFill).coerceAtLeast(0L)
                        ok
                    } finally {
                        try { imgNonNull.close() } catch (_: Throwable) {}
                    }
                    if (!filled) {
                        return HeicEncodeResult(
                            false, cap.codecName, cap.isHardware, 0, 0L,
                            (SystemClock.elapsedRealtime() - t0 - fillMs).coerceAtLeast(0L),
                            error = "P010 Image 直写失败", bitrateBps = wc.appliedBitrate, bitrateFallback = wc.bitrateFallback,
                            initMs = initMs, copyMs = 0L, reuseMode = reuseMode, copyPath = copyPath,
                            rawStride = rawStride, strideBytes = strideBytes, rawSliceH = rawSliceH, sliceH = sliceH,
                            inBufCap = inBufCap, pfdUntouched = true, fillFailed = true
                        )
                    }
                    writeLen = inBufCap
                } else {
                    try { img?.close() } catch (_: Throwable) {}
                    directInputUnsupported = true
                    return HeicEncodeResult(
                        false, cap.codecName, cap.isHardware, 0, 0L, initMs,
                        error = "MediaCodec 需缓冲回退路径", directUnsupported = true,
                        bitrateBps = wc.appliedBitrate, bitrateFallback = wc.bitrateFallback,
                        initMs = initMs, reuseMode = reuseMode, copyPath = "fallback",
                        rawStride = rawStride, strideBytes = strideBytes, rawSliceH = rawSliceH, sliceH = sliceH, inBufCap = inBufCap
                    )
                }
            }

            val tQueue = SystemClock.elapsedRealtime()
            wc.codec.queueInputBuffer(inIdx, 0, writeLen, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            val drain = drainAndMuxHeic(wc, pfd, w, h, orientationHintDeg, tQueue, requireKeyFrame = (reuseMode == "flush"), wideGamutP3 = wideGamutP3, radiometryJson = radiometryJson)
            val heicOnlyElapsed = (initMs + drain.hwEncodeMs + drain.muxMs).coerceAtLeast(0L)
            if (drain.ok) {
                wc.hasEncodedFrame = true
                healthy = true
                return HeicEncodeResult(
                    true, cap.codecName, cap.isHardware, 10, drain.bytes, heicOnlyElapsed,
                    bitrateBps = wc.appliedBitrate, bitrateFallback = wc.bitrateFallback,
                    initMs = initMs, copyMs = 0L, hwEncodeMs = drain.hwEncodeMs, muxMs = drain.muxMs,
                    reuseMode = reuseMode, copyPath = copyPath,
                    rawStride = rawStride, strideBytes = strideBytes, rawSliceH = rawSliceH, sliceH = sliceH,
                    inBufCap = inBufCap, pfdUntouched = !drain.pfdTouched
                )
            }
            return HeicEncodeResult(
                false, cap.codecName, cap.isHardware, 0, drain.bytes, heicOnlyElapsed,
                error = drain.error ?: "HEIC 编码未输出有效帧", bitrateBps = wc.appliedBitrate, bitrateFallback = wc.bitrateFallback,
                initMs = initMs, copyMs = 0L, hwEncodeMs = drain.hwEncodeMs, muxMs = drain.muxMs,
                reuseMode = reuseMode, copyPath = copyPath,
                rawStride = rawStride, strideBytes = strideBytes, rawSliceH = rawSliceH, sliceH = sliceH,
                inBufCap = inBufCap, pfdUntouched = !drain.pfdTouched
            )
        } catch (t: Throwable) {
            return HeicEncodeResult(
                false, cap.codecName, cap.isHardware, 0, 0L,
                SystemClock.elapsedRealtime() - t0, t.message ?: t.javaClass.simpleName,
                reuseMode = reuseMode
            )
        } finally {
            parkOrReleaseCodec(wc, gen, keepWarm, healthy)
        }
    }

    /** Encodes a direct `ByteBuffer` `P010` frame (fallback / 8-bit NV12 / benchmark path) into a HEIF/HEIC FD. */
    fun encodeP010BufferToFd(
        p010Buf: ByteBuffer,
        width: Int,
        height: Int,
        pfd: ParcelFileDescriptor,
        quality: Int = 92,
        wideGamutP3: Boolean = false,
        orientationHintDeg: Int = 0,
        keepWarm: Boolean = false,
        radiometryJson: String? = null
    ): HeicEncodeResult {
        val t0 = SystemClock.elapsedRealtime()
        val w = width and 1.inv()
        val h = height and 1.inv()
        val cap = probeCapability()
        if (!cap.supported || w < 16 || h < 16) {
            return HeicEncodeResult(false, cap.codecName, cap.isHardware, 0, 0L, 0L, "HEIC 硬件编码不可用")
        }
        val expectedP010 = (w.toLong() * h.toLong() + (w / 2).toLong() * (h / 2).toLong() * 2L) * 2L
        if (expectedP010 > Int.MAX_VALUE.toLong() || p010Buf.remaining().toLong() < expectedP010) {
            return HeicEncodeResult(false, cap.codecName, cap.isHardware, 0, 0L, 0L, "P010 缓冲长度不足")
        }
        val first = runBufferedAttempt(cap, p010Buf, w, h, expectedP010, pfd, quality, wideGamutP3, orientationHintDeg, keepWarm, forceCold = !keepWarm, radiometryJson = radiometryJson)
        if (!first.ok && first.reuseMode == "flush" && first.pfdUntouched) {
            flushReuseSupported = false
            val second = runBufferedAttempt(cap, p010Buf, w, h, expectedP010, pfd, quality, wideGamutP3, orientationHintDeg, keepWarm, forceCold = true, radiometryJson = radiometryJson)
            return second.copy(
                elapsedMs = first.elapsedMs + second.elapsedMs,
                initMs = first.initMs + second.initMs,
                copyMs = first.copyMs + second.copyMs,
                hwEncodeMs = first.hwEncodeMs + second.hwEncodeMs,
                muxMs = first.muxMs + second.muxMs
            )
        }
        return first
    }

    private fun runBufferedAttempt(
        cap: HeicEncoderCapability,
        p010Buf: ByteBuffer,
        w: Int,
        h: Int,
        expectedP010: Long,
        pfd: ParcelFileDescriptor,
        quality: Int,
        wideGamutP3: Boolean,
        orientationHintDeg: Int,
        keepWarm: Boolean,
        forceCold: Boolean,
        radiometryJson: String?
    ): HeicEncodeResult {
        val t0 = SystemClock.elapsedRealtime()
        val use10 = cap.supportsMain10P010
        var wc: WarmCodec? = null
        var gen = 0L
        var reuseMode = "cold"
        var healthy = false
        try {
            val checked = checkoutCodec(cap, w, h, use10, quality, wideGamutP3, forceCold = forceCold)
            wc = checked.first
            reuseMode = checked.second
            gen = checked.third
            val tInitDone = SystemClock.elapsedRealtime()
            val initMs = (tInitDone - t0).coerceAtLeast(0L)

            var inIdx = wc.codec.dequeueInputBuffer(500_000L)
            if (inIdx < 0 && reuseMode == "flush") {
                flushReuseSupported = false
                wc.releaseQuietly()
                wc = createFreshWarmCodec(cap, w, h, use10, quality, wideGamutP3)
                reuseMode = "cold"
                inIdx = wc.codec.dequeueInputBuffer(500_000L)
            }
            if (inIdx < 0) throw IllegalStateException("MediaCodec input timeout")
            val inBuf: ByteBuffer = wc.codec.getInputBuffer(inIdx) ?: throw IllegalStateException("null input buffer")
            val inBufCap = inBuf.capacity()
            inBuf.clear()
            val bytesPerSample = if (use10) 2 else 1
            val inFmt = try { wc.codec.inputFormat } catch (_: Exception) { null }
            val rawStride = inFmt?.takeIf { it.containsKey(MediaFormat.KEY_STRIDE) }?.getInteger(MediaFormat.KEY_STRIDE) ?: 0
            val rawSliceH = inFmt?.takeIf { it.containsKey(MediaFormat.KEY_SLICE_HEIGHT) }?.getInteger(MediaFormat.KEY_SLICE_HEIGHT) ?: 0
            val strideBytes = resolveStrideBytes(rawStride, w, bytesPerSample)
            val sliceH = maxOf(rawSliceH, h)
            val basePos = p010Buf.position()
            val srcDup = p010Buf.duplicate().apply { position(basePos); limit(basePos + expectedP010.toInt()) }
            var copyPath = "unknown"
            val writeLen = if (use10) {
                val pair = copySemiPlanarBufToInput(srcDup, w, h, 2, inBuf, strideBytes, sliceH)
                if (pair != null) {
                    copyPath = pair.second
                    pair.first
                } else {
                    copyPath = "inputImage"
                    val arr = ByteArray(expectedP010.toInt()).also { srcDup.position(basePos); srcDup.get(it) }
                    copySemiPlanarViaInputImage(wc.codec, inIdx, arr, w, h, 2, inBufCap)
                }
            } else {
                copyPath = "nv12_stream"
                streamDownshiftP010BufToNv12Input(srcDup, basePos, w, h, inBuf, strideBytes, sliceH)
                    ?: run {
                        copyPath = "nv12_inputImage"
                        val arr = ByteArray(expectedP010.toInt()).also { srcDup.position(basePos); srcDup.get(it) }
                        val nv12 = downshiftP010ToNv12(arr, w, h)
                        copySemiPlanarViaInputImage(wc.codec, inIdx, nv12, w, h, 1, inBufCap)
                    }
            } ?: throw IllegalStateException(
                "MediaCodec input buffer too small (cap=$inBufCap rawStride=$rawStride strideBytes=$strideBytes rawSliceH=$rawSliceH sliceH=$sliceH w=$w h=$h bpp=$bytesPerSample)"
            )
            wc.codec.queueInputBuffer(inIdx, 0, writeLen, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            val tCopyDone = SystemClock.elapsedRealtime()
            val copyMs = (tCopyDone - tInitDone).coerceAtLeast(0L)

            val drain = drainAndMuxHeic(wc, pfd, w, h, orientationHintDeg, tCopyDone, requireKeyFrame = (reuseMode == "flush"), wideGamutP3 = wideGamutP3, radiometryJson = radiometryJson)
            val elapsed = SystemClock.elapsedRealtime() - t0
            if (drain.ok) {
                wc.hasEncodedFrame = true
                healthy = true
                return HeicEncodeResult(
                    true, cap.codecName, cap.isHardware, if (use10) 10 else 8, drain.bytes, elapsed,
                    bitrateBps = wc.appliedBitrate, bitrateFallback = wc.bitrateFallback,
                    initMs = initMs, copyMs = copyMs, hwEncodeMs = drain.hwEncodeMs, muxMs = drain.muxMs,
                    reuseMode = reuseMode, copyPath = copyPath,
                    rawStride = rawStride, strideBytes = strideBytes, rawSliceH = rawSliceH, sliceH = sliceH,
                    inBufCap = inBufCap, pfdUntouched = !drain.pfdTouched
                )
            }
            return HeicEncodeResult(
                false, cap.codecName, cap.isHardware, 0, drain.bytes, elapsed, drain.error ?: "HEIC 编码未输出帧",
                bitrateBps = wc.appliedBitrate, bitrateFallback = wc.bitrateFallback,
                initMs = initMs, copyMs = copyMs, hwEncodeMs = drain.hwEncodeMs, muxMs = drain.muxMs,
                reuseMode = reuseMode, copyPath = copyPath,
                rawStride = rawStride, strideBytes = strideBytes, rawSliceH = rawSliceH, sliceH = sliceH,
                inBufCap = inBufCap, pfdUntouched = !drain.pfdTouched
            )
        } catch (t: Throwable) {
            return HeicEncodeResult(
                false, cap.codecName, cap.isHardware, 0, 0L,
                SystemClock.elapsedRealtime() - t0, t.message ?: t.javaClass.simpleName,
                reuseMode = reuseMode
            )
        } finally {
            parkOrReleaseCodec(wc, gen, keepWarm, healthy)
        }
    }

    /** Encodes a `P010` frame byte array (wraps into ByteBuffer) directly into a HEIF/HEIC FD. */
    fun encodeP010ToFd(
        p010: ByteArray,
        width: Int,
        height: Int,
        pfd: ParcelFileDescriptor,
        quality: Int = 92,
        wideGamutP3: Boolean = false,
        orientationHintDeg: Int = 0
    ): HeicEncodeResult = encodeP010BufferToFd(ByteBuffer.wrap(p010), width, height, pfd, quality, wideGamutP3, orientationHintDeg)

    private fun fillSyntheticP010Strided(
        yBuf: ByteBuffer,
        yOffset: Int,
        yStride: Int,
        uvBuf: ByteBuffer,
        uvOffset: Int,
        uvStride: Int,
        w: Int,
        h: Int
    ): Boolean {
        val uvRows = h / 2
        if (yOffset.toLong() + yStride.toLong() * h.toLong() > yBuf.capacity().toLong() ||
            uvOffset.toLong() + uvStride.toLong() * uvRows.toLong() > uvBuf.capacity().toLong()
        ) return false
        val yRow = ShortArray(w)
        val yDup = yBuf.duplicate().order(java.nio.ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until h) {
            val base = 64 + (y * 820) / h
            val yMod = (y and 31) * 2 - 32
            for (x in 0 until w) {
                val tex = ((x * 3 + y * 5) and 15) - 8
                val wave = (((x shr 5) xor (y shr 5)) and 1) * 48 - 24
                yRow[x] = ((base + yMod + tex + wave).coerceIn(64, 940) shl 6).toShort()
            }
            yDup.position(yOffset + y * yStride)
            yDup.asShortBuffer().put(yRow)
        }
        val uvRow = ShortArray(w)
        val uvDup = uvBuf.duplicate().order(java.nio.ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until uvRows) {
            val uOff = ((y * 160) / uvRows) - 80
            for (x in 0 until w / 2) {
                val vOff = ((x * 160) / (w / 2)) - 80
                uvRow[x * 2] = ((512 + uOff).coerceIn(64, 960) shl 6).toShort()
                uvRow[x * 2 + 1] = ((512 + vOff).coerceIn(64, 960) shl 6).toShort()
            }
            uvDup.position(uvOffset + y * uvStride)
            uvDup.asShortBuffer().put(uvRow)
        }
        return true
    }

    /** Self-cleaning benchmark in `cacheDir` exercising both cold start and warm codec reuse. */
    fun benchmarkToJson(cacheDir: File, width: Int = 4096, height: Int = 3072): JSONObject {
        val cap = probeCapability()
        val w = width and 1.inv()
        val h = height and 1.inv()
        val out = JSONObject().apply {
            put("supported", cap.supported)
            put("codecName", cap.codecName)
            put("isHardware", cap.isHardware)
            put("supportsMain10P010", cap.supportsMain10P010)
            put("supportsCq", cap.supportsCq)
            put("bitrateMode", if (cap.supportsCq) "CQ" else "VBR")
            put("targetBitrateBps", computeBitrateTargets(cap, w, h).first)
            put("qualityUsed", 92)
            cached?.caps?.let { caps ->
                try {
                    val qr = caps.encoderCapabilities?.qualityRange
                    if (qr != null) put("qualityRange", "${qr.lower}..${qr.upper}")
                    val vc = caps.videoCapabilities
                    if (vc != null) {
                        put("supportedWidths", "${vc.supportedWidths.lower}..${vc.supportedWidths.upper}")
                        put("supportedHeights", "${vc.supportedHeights.lower}..${vc.supportedHeights.upper}")
                    }
                } catch (_: Exception) {}
            }
            put("benchSize", "${w}x${h}")
            put("supportsPortrait3072x4096", supportsEncodedSize(3072, 4096))
        }
        if (!cap.supported) {
            return out.put("ok", false).put("verdict_zh", "未检测到可用 HEIC 编码器，继续使用 UltraHDR JPG")
        }
        val tmp = File(cacheDir, "rawstock_heic_bench.tmp.heic")
        var p010OffHeap: OffHeapBuffer? = null
        // Clear any prior warm codec so Run 1 measures true cold init and Run 2 measures true warm reuse!
        releaseWarmCodec()
        try {
            val runDirect = cap.supportsMain10P010
            var coldRes: HeicEncodeResult
            var res: HeicEncodeResult
            if (runDirect) {
                coldRes = ParcelFileDescriptor.open(
                    tmp,
                    ParcelFileDescriptor.MODE_CREATE or ParcelFileDescriptor.MODE_TRUNCATE or ParcelFileDescriptor.MODE_READ_WRITE
                ).use { pfd ->
                    encodeDirectP010ToFd(w, h, pfd, quality = 92, wideGamutP3 = true, keepWarm = true) { yB, yO, yS, uB, uO, uS ->
                        fillSyntheticP010Strided(yB, yO, yS, uB, uO, uS, w, h)
                    }
                }
                if (coldRes.directUnsupported) {
                    coldRes = runBufferedBench(tmp, w, h) { p010OffHeap = it }
                    res = coldRes
                } else {
                    res = if (coldRes.ok) {
                        val warm = ParcelFileDescriptor.open(
                            tmp,
                            ParcelFileDescriptor.MODE_CREATE or ParcelFileDescriptor.MODE_TRUNCATE or ParcelFileDescriptor.MODE_READ_WRITE
                        ).use { pfd2 ->
                            encodeDirectP010ToFd(w, h, pfd2, quality = 92, wideGamutP3 = true, keepWarm = false) { yB, yO, yS, uB, uO, uS ->
                                fillSyntheticP010Strided(yB, yO, yS, uB, uO, uS, w, h)
                            }
                        }
                        if (warm.ok) warm else coldRes
                    } else coldRes
                }
            } else {
                coldRes = runBufferedBench(tmp, w, h) { p010OffHeap = it }
                res = coldRes
            }
            out.put("coldElapsedMs", coldRes.elapsedMs)
            out.put("coldInitMs", coldRes.initMs)
            out.put("coldCopyMs", coldRes.copyMs)
            out.put("coldHwEncodeMs", coldRes.hwEncodeMs)
            out.put("coldMuxMs", coldRes.muxMs)
            out.put("coldReuseMode", coldRes.reuseMode)
            out.put("ok", res.ok)
            out.put("bitDepth", res.bitDepth)
            out.put("bytes", res.bytes)
            out.put("elapsedMs", res.elapsedMs)
            out.put("initMs", res.initMs)
            out.put("copyMs", res.copyMs)
            out.put("hwEncodeMs", res.hwEncodeMs)
            out.put("muxMs", res.muxMs)
            out.put("reuseMode", res.reuseMode)
            out.put("copyPath", res.copyPath)
            out.put("rawStride", res.rawStride)
            out.put("strideBytes", res.strideBytes)
            out.put("rawSliceH", res.rawSliceH)
            out.put("sliceH", res.sliceH)
            out.put("inBufCap", res.inBufCap)
            out.put("flushReuseSupported", flushReuseSupported)
            if (res.bitrateBps > 0) out.put("appliedBitrateBps", res.bitrateBps)
            out.put("bitrateFallback", res.bitrateFallback)
            if (res.error != null) out.put("error", res.error)
            out.put(
                "verdict_zh",
                if (res.ok && res.isHardware && res.bitDepth == 10)
                    "硬件 HEIC 10-bit 可用（${res.codecName}，${res.copyPath}/${res.reuseMode}，冷态 ${coldRes.elapsedMs}ms / 热态 ${res.elapsedMs}ms [init ${res.initMs}+copy ${res.copyMs}+hw ${res.hwEncodeMs}+mux ${res.muxMs}ms]，${res.bytes / 1024}KB）"
                else if (res.ok)
                    "HEIC ${res.bitDepth}-bit 可用（${res.codecName}，热态 ${res.elapsedMs}ms）"
                else
                    "HEIC 硬件编码回退 JPG：${res.error ?: "失败"}"
            )
        } catch (t: Throwable) {
            out.put("ok", false).put("error", t.message ?: t.javaClass.simpleName)
                .put("verdict_zh", "HEIC 自检失败，已保持 JPG")
        } finally {
            releaseWarmCodec()
            p010OffHeap?.close()
            try { tmp.delete() } catch (_: Throwable) {}
        }
        return out
    }

    private fun runBufferedBench(
        tmp: File,
        w: Int,
        h: Int,
        onAlloc: (OffHeapBuffer) -> Unit
    ): HeicEncodeResult {
        val ySamples = w.toLong() * h.toLong()
        val uvRows = h / 2
        val p010BytesL = (ySamples + uvRows.toLong() * w.toLong()) * 2L
        if (p010BytesL > Int.MAX_VALUE.toLong()) {
            return HeicEncodeResult(false, probeCapability().codecName, false, 0, 0L, 0L, "P010 buffer overflow")
        }
        val p010Bytes = p010BytesL.toInt()
        val offHeap = OffHeapBuffer.allocate(p010Bytes)
            ?: return HeicEncodeResult(false, probeCapability().codecName, false, 0, 0L, 0L, "off-heap P010 alloc failed")
        onAlloc(offHeap)
        val buf = offHeap.buffer
        fillSyntheticP010Strided(buf, 0, w * 2, buf, (ySamples * 2L).toInt(), w * 2, w, h)
        buf.position(0)
        buf.limit(p010Bytes)
        return ParcelFileDescriptor.open(
            tmp,
            ParcelFileDescriptor.MODE_CREATE or ParcelFileDescriptor.MODE_TRUNCATE or ParcelFileDescriptor.MODE_READ_WRITE
        ).use { pfd ->
            encodeP010BufferToFd(buf, w, h, pfd, quality = 92, wideGamutP3 = true, keepWarm = false)
        }
    }

    /**
     * Resolves `MediaFormat.KEY_STRIDE` into BYTES.
     * Android defines `KEY_STRIDE` in bytes on Codec2 (`c2.qti.hevc.encoder` reports `3840` for
     * `1920`-wide `P010`), while older/quirky encoders occasionally report pixel/sample stride.
     */
    internal fun resolveStrideBytes(rawStride: Int, w: Int, bytesPerSample: Int): Int {
        val rowBytes = w * bytesPerSample
        return when {
            rawStride <= 0 -> rowBytes
            rawStride >= rowBytes -> rawStride
            rawStride >= w -> rawStride * bytesPerSample
            else -> rowBytes
        }
    }

    private fun copySemiPlanarBufToInput(
        src: ByteBuffer,
        w: Int,
        h: Int,
        bytesPerSample: Int,
        dst: ByteBuffer,
        strideBytes: Int,
        dstSliceH: Int
    ): Pair<Int, String>? {
        val rowBytes = w * bytesPerSample
        val uvRows = h / 2
        val needed = strideBytes.toLong() * dstSliceH.toLong() + strideBytes.toLong() * uvRows.toLong()
        if (needed > dst.remaining().toLong()) return null
        if (strideBytes == rowBytes && dstSliceH == h) {
            val tightBytes = needed.toInt()
            if (src.remaining() < tightBytes) return null
            val slice = src.duplicate().apply { limit(position() + tightBytes) }
            dst.put(slice)
            return tightBytes to "tight"
        }
        if (strideBytes == rowBytes && dstSliceH > h) {
            val basePos = src.position()
            val yBytes = h * rowBytes
            val uvBytes = uvRows * rowBytes
            if (src.remaining() < yBytes + uvBytes) return null
            val planeDup = src.duplicate()
            planeDup.limit(basePos + yBytes)
            planeDup.position(basePos)
            dst.position(0)
            dst.put(planeDup)
            planeDup.limit(basePos + yBytes + uvBytes)
            planeDup.position(basePos + yBytes)
            dst.position(dstSliceH * strideBytes)
            dst.put(planeDup)
            dst.position(needed.toInt())
            return needed.toInt() to "plane2"
        }
        val basePos = src.position()
        val rowDup = src.duplicate()
        for (y in 0 until h) {
            dst.position(y * strideBytes)
            rowDup.limit(basePos + (y + 1) * rowBytes)
            rowDup.position(basePos + y * rowBytes)
            dst.put(rowDup)
        }
        val uvSrcBase = basePos + h * rowBytes
        val uvDstBase = dstSliceH * strideBytes
        for (y in 0 until uvRows) {
            dst.position(uvDstBase + y * strideBytes)
            rowDup.limit(uvSrcBase + (y + 1) * rowBytes)
            rowDup.position(uvSrcBase + y * rowBytes)
            dst.put(rowDup)
        }
        dst.position(needed.toInt())
        return needed.toInt() to "row"
    }

    private fun streamDownshiftP010BufToNv12Input(
        src: ByteBuffer,
        basePos: Int,
        w: Int,
        h: Int,
        dst: ByteBuffer,
        strideBytes: Int,
        dstSliceH: Int
    ): Int? {
        val uvRows = h / 2
        val needed = strideBytes.toLong() * dstSliceH.toLong() + strideBytes.toLong() * uvRows.toLong()
        if (needed > dst.remaining().toLong()) return null
        val rowBytes = w * 2
        val rowTmp = ByteArray(w)
        val srcRow = ByteArray(rowBytes)
        val dup = src.duplicate()
        for (y in 0 until h) {
            dup.limit(basePos + (y + 1) * rowBytes)
            dup.position(basePos + y * rowBytes)
            dup.get(srcRow, 0, rowBytes)
            for (x in 0 until w) {
                val lo = srcRow[x * 2].toInt() and 0xFF
                val hi = srcRow[x * 2 + 1].toInt() and 0xFF
                val v16 = lo or (hi shl 8)
                rowTmp[x] = (((v16 + 128) ushr 8).coerceIn(0, 255)).toByte()
            }
            dst.position(y * strideBytes)
            dst.put(rowTmp, 0, w)
        }
        val uvSrcBase = basePos + h * rowBytes
        val uvDstBase = dstSliceH * strideBytes
        for (y in 0 until uvRows) {
            dup.limit(uvSrcBase + (y + 1) * rowBytes)
            dup.position(uvSrcBase + y * rowBytes)
            dup.get(srcRow, 0, rowBytes)
            for (x in 0 until w) {
                val lo = srcRow[x * 2].toInt() and 0xFF
                val hi = srcRow[x * 2 + 1].toInt() and 0xFF
                val v16 = lo or (hi shl 8)
                rowTmp[x] = (((v16 + 128) ushr 8).coerceIn(0, 255)).toByte()
            }
            dst.position(uvDstBase + y * strideBytes)
            dst.put(rowTmp, 0, w)
        }
        dst.position(needed.toInt())
        return needed.toInt()
    }

    private fun copySemiPlanarViaInputImage(
        codec: MediaCodec,
        inIdx: Int,
        src: ByteArray,
        w: Int,
        h: Int,
        bytesPerSample: Int,
        inBufCap: Int
    ): Int? {
        if (inBufCap <= 0) return null
        val image = try { codec.getInputImage(inIdx) } catch (_: Throwable) { null } ?: return null
        try {
            val planes = image.planes
            if (planes.size < 2) return null
            val rowBytes = w * bytesPerSample
            val uvRows = h / 2
            val uvPairs = w / 2
            val yPlane = planes[0]
            val yBuf = yPlane.buffer
            yBuf.clear()
            val yRowStride = yPlane.rowStride
            val yPixStride = yPlane.pixelStride
            if (yRowStride < rowBytes || yPixStride < bytesPerSample) return null
            if (yPixStride == bytesPerSample) {
                for (y in 0 until h) {
                    val dstPos = y.toLong() * yRowStride.toLong()
                    if (dstPos + rowBytes > yBuf.limit().toLong()) return null
                    yBuf.position(dstPos.toInt())
                    yBuf.put(src, y * rowBytes, rowBytes)
                }
            } else {
                for (y in 0 until h) {
                    val dstRow = y.toLong() * yRowStride.toLong()
                    val srcRow = y * rowBytes
                    for (x in 0 until w) {
                        val dstPos = dstRow + x.toLong() * yPixStride.toLong()
                        if (dstPos + bytesPerSample > yBuf.limit().toLong()) return null
                        yBuf.position(dstPos.toInt())
                        yBuf.put(src, srcRow + x * bytesPerSample, bytesPerSample)
                    }
                }
            }

            // Copy via explicit pixelStride/rowStride when planar (planes.size >= 3) or when
            // tight semi-planar U buffer ends before trailing V byte (avoids NV21 swap & false OOB).
            val uPlane = planes[1]
            val uBuf = uPlane.buffer
            uBuf.clear()
            val uRowStride = uPlane.rowStride
            val uPixStride = uPlane.pixelStride
            val uvSrcBase = h * rowBytes
            if (planes.size >= 3) {
                val vPlane = planes[2]
                val vBuf = vPlane.buffer
                if (uBuf !== vBuf) vBuf.clear()
                val vRowStride = vPlane.rowStride
                val vPixStride = vPlane.pixelStride
                val minUvRowBytes = (uvPairs - 1).toLong() * uPixStride.toLong() + bytesPerSample
                val minVRowBytes = (uvPairs - 1).toLong() * vPixStride.toLong() + bytesPerSample
                if (uRowStride.toLong() < minUvRowBytes || vRowStride.toLong() < minVRowBytes ||
                    uPixStride < bytesPerSample || vPixStride < bytesPerSample
                ) return null
                for (y in 0 until uvRows) {
                    val srcRow = uvSrcBase + y * rowBytes
                    for (x in 0 until uvPairs) {
                        val uDst = y.toLong() * uRowStride.toLong() + x.toLong() * uPixStride.toLong()
                        val vDst = y.toLong() * vRowStride.toLong() + x.toLong() * vPixStride.toLong()
                        if (uDst + bytesPerSample > uBuf.limit().toLong() || vDst + bytesPerSample > vBuf.limit().toLong()) return null
                        uBuf.position(uDst.toInt())
                        uBuf.put(src, srcRow + x * 2 * bytesPerSample, bytesPerSample)
                        vBuf.position(vDst.toInt())
                        vBuf.put(src, srcRow + (x * 2 + 1) * bytesPerSample, bytesPerSample)
                    }
                }
            } else if (uPixStride == bytesPerSample * 2 && uRowStride >= rowBytes) {
                for (y in 0 until uvRows) {
                    val dstPos = y.toLong() * uRowStride.toLong()
                    if (dstPos + rowBytes > uBuf.limit().toLong()) return null
                    uBuf.position(dstPos.toInt())
                    uBuf.put(src, uvSrcBase + y * rowBytes, rowBytes)
                }
            } else {
                return null
            }
            return inBufCap
        } catch (_: Throwable) {
            return null
        } finally {
            try { image.close() } catch (_: Throwable) {}
        }
    }

    private fun downshiftP010ToNv12(p010: ByteArray, w: Int, h: Int): ByteArray {
        val yPx = w * h
        val uvBytes = (w / 2) * (h / 2) * 2
        val nv12 = ByteArray(yPx + uvBytes)
        for (i in 0 until yPx) {
            val v16 = (p010[i * 2].toInt() and 0xFF) or ((p010[i * 2 + 1].toInt() and 0xFF) shl 8)
            nv12[i] = (((v16 + 128) ushr 8).coerceIn(0, 255)).toByte()
        }
        val uvOff = yPx * 2
        for (i in 0 until uvBytes) {
            val v16 = (p010[uvOff + i * 2].toInt() and 0xFF) or ((p010[uvOff + i * 2 + 1].toInt() and 0xFF) shl 8)
            nv12[yPx + i] = (((v16 + 128) ushr 8).coerceIn(0, 255)).toByte()
        }
        return nv12
    }
}
