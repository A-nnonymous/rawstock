package dev.rawstock.cam

import android.net.Uri
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.ln

internal enum class ShotPhase { IDLE, CAPTURING }

internal data class ShotState(
    val phase: ShotPhase = ShotPhase.IDLE,
    val activeSeq: Int = 0,
    val lastLoadedShotSeq: Int = 0,
    val lastPreviewShotSeq: Int = 0,
    val lastPhotoUri: Uri? = null,
    val lastBadge: String = "",
    val burstDone: Int = 0,
    val burstTotal: Int = 0,
    val pendingSaves: Int = 0,
    val developingCount: Int = 0,
    val developingHasUltra: Boolean = false
)

internal data class ParsedShotOutcome(
    val ok: Boolean,
    val toastMsg: String,
    val hudSummary: String,
    val actualHdr: Boolean,
    val badge: String,
    val framesMerged: Int,
    val totMs: Long,
    val cctK: Int,
    val fallbackReason: String?,
    val admissionBusy: Boolean = false,
    val cancelled: Boolean = false,
    val outW: Int = 0,
    val outH: Int = 0
)

/**
 * Single state owner for capture lifecycle, queue counts, per-shot ULTRA accent tracking,
 * monotonic thumbnail/preview sequencing, and persistent output badges (`HDR` / `HEIC` / `RAW` / `SR2x`).
 */
internal class CaptureUiCoordinator {
    private val lock = Any()
    private val seqGen = AtomicInteger(0)
    private val finishedSeqs = HashSet<Int>()
    private val developingMeta = HashMap<Int, Boolean>() // seq -> isUltra
    private val userCancelledSeqs = HashSet<Int>()
    @Volatile var state = ShotState()
        private set

    fun nextSeq(): Int = seqGen.incrementAndGet()
    fun currentSeq(): Int = seqGen.get()

    fun beginShot(expectedFrames: Int): Pair<Int, ShotState> = synchronized(lock) {
        val seq = nextSeq()
        val next = state.copy(
            phase = ShotPhase.CAPTURING,
            activeSeq = seq,
            burstDone = 0,
            burstTotal = if (expectedFrames > 1) expectedFrames else 0,
            pendingSaves = state.pendingSaves + 1
        )
        state = next
        seq to next
    }

    fun updateBurstProgress(seq: Int, done: Int, total: Int): ShotState? = synchronized(lock) {
        if (seq <= 0 || seq != state.activeSeq || state.phase != ShotPhase.CAPTURING) return null
        val next = state.copy(burstDone = done, burstTotal = total)
        state = next
        next
    }

    fun onFramesCaptured(seq: Int, ok: Boolean = true, isUltra: Boolean = false): ShotState? = synchronized(lock) {
        if (seq <= 0 || seq != state.activeSeq || state.phase != ShotPhase.CAPTURING) return null
        if (ok && !finishedSeqs.contains(seq)) {
            developingMeta[seq] = isUltra
        }
        val next = state.copy(
            phase = ShotPhase.IDLE,
            burstDone = 0,
            burstTotal = 0,
            developingCount = developingMeta.size,
            developingHasUltra = developingMeta.values.any { it }
        )
        state = next
        next
    }

    fun tryClaimInstantPreview(seq: Int): Boolean = synchronized(lock) {
        if (seq <= 0 || seq < state.lastLoadedShotSeq || seq < state.lastPreviewShotSeq) return false
        state = state.copy(lastPreviewShotSeq = seq)
        true
    }

    fun cancelActive(): ShotState = synchronized(lock) {
        val cancelledSeq = if (state.phase == ShotPhase.CAPTURING) state.activeSeq else 0
        if (cancelledSeq > 0) {
            userCancelledSeqs.add(cancelledSeq)
            if (userCancelledSeqs.size > 64) {
                userCancelledSeqs.removeAll { it < cancelledSeq - 32 }
            }
        }
        nextSeq()
        val next = state.copy(phase = ShotPhase.IDLE, activeSeq = 0, burstDone = 0, burstTotal = 0)
        state = next
        next
    }

    fun consumeUserCancelled(seq: Int): Boolean = synchronized(lock) {
        seq > 0 && userCancelledSeqs.remove(seq)
    }

    fun finishShot(seq: Int, uri: Uri?, badge: String): Pair<Boolean, ShotState> = synchronized(lock) {
        if (seq > 0 && !finishedSeqs.add(seq)) {
            return false to state
        }
        if (seq > 0) developingMeta.remove(seq)
        if (finishedSeqs.size > 128) {
            finishedSeqs.removeAll { it < seq - 64 }
        }
        val rem = (state.pendingSaves - 1).coerceAtLeast(0)
        val shouldApplyThumb = uri != null && seq >= state.lastLoadedShotSeq
        val next = state.copy(
            phase = if (state.activeSeq == seq) ShotPhase.IDLE else state.phase,
            burstDone = if (state.activeSeq == seq) 0 else state.burstDone,
            burstTotal = if (state.activeSeq == seq) 0 else state.burstTotal,
            pendingSaves = rem,
            developingCount = developingMeta.size,
            developingHasUltra = developingMeta.values.any { it },
            lastPhotoUri = if (shouldApplyThumb) uri else state.lastPhotoUri,
            lastLoadedShotSeq = if (shouldApplyThumb) seq else state.lastLoadedShotSeq,
            lastPreviewShotSeq = if (shouldApplyThumb) maxOf(state.lastPreviewShotSeq, seq) else state.lastPreviewShotSeq,
            lastBadge = if (shouldApplyThumb) badge else state.lastBadge
        )
        state = next
        shouldApplyThumb to next
    }

    fun canApplyColdBootThumb(): Boolean = synchronized(lock) {
        state.lastPhotoUri == null && state.lastLoadedShotSeq == 0
    }

    fun applyColdBootThumb(uri: Uri, badge: String = "") = synchronized(lock) {
        if (state.lastPhotoUri == null && state.lastLoadedShotSeq == 0) {
            state = state.copy(lastPhotoUri = uri, lastBadge = badge)
        }
    }

    fun badgeFor(
        isHeic: Boolean,
        hasDng: Boolean,
        isSr2x: Boolean,
        isHdr: Boolean,
        isUltra: Boolean = false
    ): String = when {
        hasDng && isUltra -> "RAW·极"
        isUltra -> "极致"
        hasDng && isSr2x -> "RAW·2×"
        hasDng -> "RAW"
        isHeic -> "HEIC"
        isSr2x -> "SR2x"
        isHdr -> "HDR"
        else -> ""
    }

    fun parseOutcome(
        outcome: CaptureOutcome,
        shotLutDisplay: String,
        shotDrtMode: String,
        shotMode: String
    ): ParsedShotOutcome = try {
        val j = org.json.JSONObject(outcome.statusJson)
        if (j.optBoolean("ok")) {
            val t = j.getJSONObject("timings")
            val totMs = t.optLong("total_us") / 1000
            val gpuMs = t.optLong("pass1_gpu_us") / 1000
            val mergeMs = t.optLong("merge_gpu_us") / 1000
            val jpgMs = t.optLong("jpeg_encode_us") / 1000
            val dngMs = t.optLong("dng_encode_us") / 1000
            val framesMerged = t.optInt("frames_merged", 1)
            val cct = t.optInt("estimated_cct_k", 0)
            val hdrStopsRep = t.optDouble("hdr_headroom_stops", 0.0)
            val hdrTag = if (hdrStopsRep > 0.0) String.format(java.util.Locale.US, " hdr+%.1fEV", hdrStopsRep) else ""
            val isHeic = j.optString("format") == "heic"
            val fallbackReason = j.optString("fallbackReason").takeIf { it.isNotEmpty() }
            val tm = when {
                isHeic -> "已保存 HEIC ${j.optInt("bitDepth", 10)}-bit · ${totMs}ms"
                fallbackReason != null -> "HEIC已回退JPG（$fallbackReason）· ${totMs}ms"
                outcome.dngUri != null -> "已保存 RAW+JPG · ${totMs}ms"
                shotMode == "HDR+" && framesMerged <= 1 -> "已保存（已回退单帧）· ${totMs}ms"
                else -> "已保存 · ${totMs}ms"
            }
            val appliedLut = j.optString("lut", shotLutDisplay)
            val appliedDrt = j.optString("drt", shotDrtMode)
            val baseEv = j.optDouble("baseEv", 0.0)
            val adrcG = t.optDouble("adrc_shadow_gain", 0.0)
            val adrcK = t.optDouble("adrc_exp_scale", 0.0)
            val adrcTag = buildString {
                if (adrcK > 0.01 && adrcG > 0.01) {
                    val adrcEv = ln(adrcK) / ln(2.0)
                    if (kotlin.math.abs(adrcEv) >= 0.05) append(String.format(java.util.Locale.US, " k%+.2fEV", adrcEv))
                    if (adrcG > 1.05 || adrcG < 0.95) append(String.format(java.util.Locale.US, " g%.2fx", adrcG))
                }
            }
            val mergeUs = t.optLong("merge_gpu_us")
            val isSrLike = shotMode == "SR2x" || shotMode == "ULTRA"
            val mergeTag = if (isSrLike && mergeUs == 0L && framesMerged > 1) "fused" else "mrg ${mergeMs}ms"
            val hs = String.format(
                java.util.Locale.US, "f16=%b %df %s/%s %+.2fEV%s%s | %s gpu %dms jpg %dms dng %dms tot %dms",
                t.optBoolean("used_f16"), framesMerged, appliedLut, appliedDrt, baseEv,
                adrcTag, hdrTag, mergeTag, gpuMs, jpgMs, dngMs, totMs
            )
            val badge = badgeFor(
                isHeic = isHeic,
                hasDng = outcome.dngUri != null,
                isSr2x = shotMode == "SR2x" && framesMerged > 1,
                isHdr = hdrStopsRep > 0.0,
                isUltra = shotMode == "ULTRA" && framesMerged > 1
            )
            val outW = j.optInt("out_w", 0)
            val outH = j.optInt("out_h", 0)
            ParsedShotOutcome(true, tm, hs, hdrStopsRep > 0.0, badge, framesMerged, totMs, cct, fallbackReason, outW = outW, outH = outH)
        } else {
            val err = j.optString("error", "未知错误")
            val isBusy = j.optBoolean("admissionBusy", false)
            val isCancelled = !isBusy && (err.startsWith("已取消") || err.startsWith("已暂停"))
            val msg = if (isBusy || isCancelled) err else "保存失败: $err"
            val hud = when {
                isBusy -> "BUSY: $err"
                isCancelled -> "CANCEL: $err"
                else -> "ERR: $err"
            }
            ParsedShotOutcome(
                false, msg, hud, false, "", 0, 0L, 0, null,
                admissionBusy = isBusy, cancelled = isCancelled
            )
        }
    } catch (_: Exception) {
        ParsedShotOutcome(false, "保存异常：状态解析失败", outcome.statusJson, false, "", 0, 0L, 0, null)
    }
}
