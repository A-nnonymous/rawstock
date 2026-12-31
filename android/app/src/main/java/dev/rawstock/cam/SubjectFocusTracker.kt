package dev.rawstock.cam

import android.graphics.Rect
import android.hardware.camera2.params.Face
import android.hardware.camera2.params.MeteringRectangle
import kotlin.math.abs

enum class SubjectFocusMode(val code: Int, val label: String, val desc: String) {
    OFF(
        0,
        "关·省电",
        "完全旁路硬件人脸与目标跟踪（省电零开销；智能/分区白平衡仍按需启用被动人脸）"
    ),
    FACE(
        1,
        "人脸",
        "仅用 ISP 硬件人脸检测驱动系统 AF/AE（无 CPU/NPU 额外开销）"
    ),
    FACE_AND_OBJECT(
        2,
        "人脸+目标",
        "自动锁人脸；点按非人脸可轻量跟踪目标（64×48，失锁/解锁恢复）"
    );

    companion object {
        fun fromCode(code: Int): SubjectFocusMode =
            entries.firstOrNull { it.code == code } ?: OFF
    }
}

/** Normalized preview-space box (`0..1`) rendered by [ViewfinderOverlayView]. */
data class SubjectBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val isPrimary: Boolean,
    val isObject: Boolean
)

/**
 * Zero-dependency, bypassable face AF/AE selector and ultra-lightweight `64×48` patch tracker.
 *
 * When [SubjectFocusMode.OFF] is active, callers skip both ISP FD requests and this tracker
 * completely (zero CPU, zero HAL churn, zero overlay redraws).
 */
internal class SubjectFocusTracker {
    companion object {
        const val METER_W = 64
        const val METER_H = 48
        private const val PATCH_R = 3 // 7x7 template
        private const val SEARCH_R = 7
        private const val FACE_KEEP_HYSTERESIS = 0.15f
        private const val OBJ_MIN_SIZE = 0.14f
        private const val OBJ_BAD_MATCH_SAD = 48f
    }

    private var lockedFaceId: Int = Face.ID_UNSUPPORTED
    private var lastPrimaryCx = 0.5f
    private var lastPrimaryCy = 0.5f

    // Reusable patch buffer for 7x7 RGB/Y template tracking (zero per-frame heap allocation).
    @Volatile private var hasTemplate = false
    private val tplY = IntArray((PATCH_R * 2 + 1) * (PATCH_R * 2 + 1))
    private val tplCr = IntArray((PATCH_R * 2 + 1) * (PATCH_R * 2 + 1))
    private val tplCb = IntArray((PATCH_R * 2 + 1) * (PATCH_R * 2 + 1))
    private var objCx = 0.5f
    private var objCy = 0.5f
    private var objMissCount = 0

    // Reusable scratch storage for face selection (zero intermediate Rect/Pair/Array churn).
    private val scratchRects = Array(5) { Rect() }
    private val scratchIds = IntArray(5)
    private val scratchBoxVals = FloatArray(5 * 4)

    // Preallocated state for throttled HAL AF/AE updates.
    private var lastAppliedCx = -1f
    private var lastAppliedCy = -1f
    private var lastAppliedW = -1f
    private var lastAppliedH = -1f
    private var lastPushMs = 0L

    fun reset() {
        lockedFaceId = Face.ID_UNSUPPORTED
        hasTemplate = false
        objMissCount = 0
        lastAppliedCx = -1f
        lastAppliedCy = -1f
        lastAppliedW = -1f
        lastAppliedH = -1f
        lastPushMs = 0L
    }

    fun hasActiveTemplate(): Boolean = hasTemplate

    fun clearThrottle() {
        lastAppliedCx = -1f
        lastAppliedCy = -1f
        lastAppliedW = -1f
        lastAppliedH = -1f
        lastPushMs = 0L
    }

    /** Clears last pushed coordinates while retaining `lastPushMs` to enforce cooldown after HAL clear. */
    fun clearLastAppliedCoords(nowMs: Long) {
        lastAppliedCx = -1f
        lastAppliedCy = -1f
        lastAppliedW = -1f
        lastAppliedH = -1f
        lastPushMs = nowMs
    }

    /** Anchors the lightweight object tracker onto a user-tapped normalized preview point (`y` flipped for GL PBO). */
    fun anchorObjectAt(normX: Float, normY: Float, rgba: ByteArray?, w: Int, h: Int) {
        if (!normX.isFinite() || !normY.isFinite() ||
            rgba == null || w != METER_W || h != METER_H || rgba.size < w * h * 4
        ) {
            hasTemplate = false
            return
        }
        val px = (normX.coerceIn(0f, 1f) * (w - 1)).toInt().coerceIn(PATCH_R, w - 1 - PATCH_R)
        val py = ((1f - normY.coerceIn(0f, 1f)) * (h - 1)).toInt().coerceIn(PATCH_R, h - 1 - PATCH_R)
        captureTemplate(rgba, w, h, px, py)
        objCx = px.toFloat() / (w - 1)
        objCy = py.toFloat() / (h - 1) // GL-space Y (0 = bottom)
        objMissCount = 0
        hasTemplate = true
    }

    /** Returns `true` when the new target center/size differs enough from the last pushed HAL rect. */
    fun shouldPushRegion(cx: Float, cy: Float, rw: Float, rh: Float, nowMs: Long): Boolean {
        if (nowMs - lastPushMs < 220L) return false
        val moved = lastAppliedCx < 0f ||
            abs(cx - lastAppliedCx) > 0.04f ||
            abs(cy - lastAppliedCy) > 0.04f ||
            (lastAppliedW > 0f && abs(rw - lastAppliedW) / lastAppliedW > 0.20f) ||
            (lastAppliedH > 0f && abs(rh - lastAppliedH) / lastAppliedH > 0.20f)
        if (moved) {
            lastAppliedCx = cx
            lastAppliedCy = cy
            lastAppliedW = rw
            lastAppliedH = rh
            lastPushMs = nowMs
        }
        return moved
    }

    /**
     * Picks the primary face with hysteresis and maps all valid faces into preview-space boxes
     * (exact inverse of `Camera2Controller.focusAt()`).
     */
    fun selectFaces(
        faces: Array<Face>?,
        activeArray: Rect,
        sensorOrientation: Int,
        isFront: Boolean,
        digitalZoom: Float
    ): Pair<MeteringRectangle?, List<SubjectBox>> {
        if (faces.isNullOrEmpty() || activeArray.width() <= 0 || activeArray.height() <= 0) {
            lockedFaceId = Face.ID_UNSUPPORTED
            return null to emptyList()
        }
        val z = if (digitalZoom.isFinite()) digitalZoom.coerceAtLeast(1.0f) else 1.0f
        var bestIdx = -1
        var bestRank = -1f
        var count = 0

        val n = minOf(faces.size, 5)
        for (i in 0 until n) {
            val f = faces[i] ?: continue
            val b = f.bounds ?: continue
            if (b.width() <= 0 || b.height() <= 0) continue
            if (b.right <= activeArray.left || b.left >= activeArray.right ||
                b.bottom <= activeArray.top || b.top >= activeArray.bottom
            ) continue
            val cl = scratchRects[count]
            cl.set(
                b.left.coerceIn(activeArray.left, activeArray.right - 1),
                b.top.coerceIn(activeArray.top, activeArray.bottom - 1),
                b.right.coerceIn(activeArray.left + 1, activeArray.right),
                b.bottom.coerceIn(activeArray.top + 1, activeArray.bottom)
            )
            val base = count * 4
            if (!sensorRectToPreviewBox(cl, activeArray, sensorOrientation, isFront, z, scratchBoxVals, base)) {
                continue
            }
            val bl = scratchBoxVals[base]
            val bt = scratchBoxVals[base + 1]
            val br = scratchBoxVals[base + 2]
            val bb = scratchBoxVals[base + 3]
            val cx = (bl + br) * 0.5f
            val cy = (bt + bb) * 0.5f
            val area = ((br - bl) * (bb - bt)).coerceIn(0f, 1f)
            val score = (f.score.coerceIn(1, 100)) / 100f
            val distCenter = kotlin.math.hypot(cx - 0.5f, cy - 0.5f)
            var rank = area * 2.2f + score * 0.8f - distCenter * 0.35f
            if (lockedFaceId != Face.ID_UNSUPPORTED && f.id == lockedFaceId) {
                rank += FACE_KEEP_HYSTERESIS
            } else if (lockedFaceId == Face.ID_UNSUPPORTED &&
                kotlin.math.hypot(cx - lastPrimaryCx, cy - lastPrimaryCy) < 0.14f
            ) {
                rank += 0.08f
            }
            if (rank > bestRank) {
                bestRank = rank
                bestIdx = count
            }
            scratchIds[count] = f.id
            count++
        }
        if (bestIdx < 0 || count == 0) {
            lockedFaceId = Face.ID_UNSUPPORTED
            return null to emptyList()
        }
        val boxes = ArrayList<SubjectBox>(count)
        for (i in 0 until count) {
            val base = i * 4
            boxes.add(
                SubjectBox(
                    scratchBoxVals[base], scratchBoxVals[base + 1],
                    scratchBoxVals[base + 2], scratchBoxVals[base + 3],
                    isPrimary = (i == bestIdx), isObject = false
                )
            )
        }
        val pb = boxes[bestIdx]
        lastPrimaryCx = (pb.left + pb.right) * 0.5f
        lastPrimaryCy = (pb.top + pb.bottom) * 0.5f
        // Note: face ID may be ID_UNSUPPORTED under SIMPLE mode on some HALs.
        lockedFaceId = scratchIds[bestIdx]
        val mr = MeteringRectangle(Rect(scratchRects[bestIdx]), MeteringRectangle.METERING_WEIGHT_MAX)
        return mr to boxes
    }

    /**
     * Tracks the anchored `7×7` subject patch inside the already-readback `64×48` RGBA metering buffer.
     * Returns `(meteringRect, box)` or `(null, null)` if lost / not anchored.
     */
    fun trackObjectFromMeter(
        rgba: ByteArray?,
        w: Int,
        h: Int,
        activeArray: Rect,
        sensorOrientation: Int,
        isFront: Boolean,
        digitalZoom: Float
    ): Pair<MeteringRectangle?, SubjectBox?> {
        if (!hasTemplate || rgba == null || w != METER_W || h != METER_H || rgba.size < w * h * 4 ||
            activeArray.width() <= 0 || activeArray.height() <= 0
        ) {
            return null to null
        }
        val curPx = (objCx * (w - 1)).toInt().coerceIn(PATCH_R, w - 1 - PATCH_R)
        val curPy = (objCy * (h - 1)).toInt().coerceIn(PATCH_R, h - 1 - PATCH_R)
        val xLo = (curPx - SEARCH_R).coerceAtLeast(PATCH_R)
        val xHi = (curPx + SEARCH_R).coerceAtMost(w - 1 - PATCH_R)
        val yLo = (curPy - SEARCH_R).coerceAtLeast(PATCH_R)
        val yHi = (curPy + SEARCH_R).coerceAtMost(h - 1 - PATCH_R)

        var bestSad = Float.MAX_VALUE
        var bestX = curPx
        var bestY = curPy
        val side = PATCH_R * 2 + 1
        val invCnt = 1f / (side * side).toFloat()

        for (cy in yLo..yHi) {
            for (cx in xLo..xHi) {
                var sad = 0
                var k = 0
                for (dy in -PATCH_R..PATCH_R) {
                    val row = (cy + dy) * w
                    for (dx in -PATCH_R..PATCH_R) {
                        val base = (row + cx + dx) * 4
                        val r = rgba[base].toInt() and 0xFF
                        val g = rgba[base + 1].toInt() and 0xFF
                        val b = rgba[base + 2].toInt() and 0xFF
                        val y = (r * 77 + g * 150 + b * 29) shr 8
                        val cr = r - y
                        val cb = b - y
                        sad += abs(y - tplY[k]) + ((abs(cr - tplCr[k]) + abs(cb - tplCb[k])) shr 1)
                        k++
                    }
                }
                val meanSad = sad * invCnt
                if (meanSad < bestSad) {
                    bestSad = meanSad
                    bestX = cx
                    bestY = cy
                }
            }
        }
        if (bestSad > OBJ_BAD_MATCH_SAD) {
            objMissCount++
            if (objMissCount >= 6) hasTemplate = false
            return null to null
        }
        objMissCount = 0
        // Gentle EMA keeps box steady without lag.
        val rawNx = bestX.toFloat() / (w - 1)
        val rawNy = bestY.toFloat() / (h - 1)
        objCx = objCx * 0.35f + rawNx * 0.65f
        objCy = objCy * 0.35f + rawNy * 0.65f
        // Slow template refresh only on very confident matches to resist drift.
        if (bestSad < 14f) {
            blendTemplate(rgba, w, bestX, bestY)
        }
        val half = OBJ_MIN_SIZE * 0.5f
        val dispCy = 1f - objCy // Convert GL-space Y (0=bottom) back to preview normalized Y (0=top)
        val left = (objCx - half).coerceIn(0f, 1f)
        val top = (dispCy - half).coerceIn(0f, 1f)
        val right = (objCx + half).coerceIn(left + 0.02f, 1f)
        val bottom = (dispCy + half).coerceIn(top + 0.02f, 1f)
        val mr = previewPointToMeterRect(objCx, dispCy, activeArray, sensorOrientation, isFront, digitalZoom)
            ?: return null to null
        return mr to SubjectBox(left, top, right, bottom, isPrimary = true, isObject = true)
    }

    private fun captureTemplate(rgba: ByteArray, w: Int, h: Int, cx: Int, cy: Int) {
        var k = 0
        for (dy in -PATCH_R..PATCH_R) {
            val row = (cy + dy).coerceIn(0, h - 1) * w
            for (dx in -PATCH_R..PATCH_R) {
                val base = (row + (cx + dx).coerceIn(0, w - 1)) * 4
                val r = rgba[base].toInt() and 0xFF
                val g = rgba[base + 1].toInt() and 0xFF
                val b = rgba[base + 2].toInt() and 0xFF
                val y = (r * 77 + g * 150 + b * 29) shr 8
                tplY[k] = y
                tplCr[k] = r - y
                tplCb[k] = b - y
                k++
            }
        }
    }

    private fun blendTemplate(rgba: ByteArray, w: Int, cx: Int, cy: Int) {
        var k = 0
        for (dy in -PATCH_R..PATCH_R) {
            val row = (cy + dy) * w
            for (dx in -PATCH_R..PATCH_R) {
                val base = (row + cx + dx) * 4
                val r = rgba[base].toInt() and 0xFF
                val g = rgba[base + 1].toInt() and 0xFF
                val b = rgba[base + 2].toInt() and 0xFF
                val y = (r * 77 + g * 150 + b * 29) shr 8
                // Symmetric integer rounding (+4 / ±4) prevents systematic darkening truncation drift!
                tplY[k] = (tplY[k] * 7 + y + 4) shr 3
                val crSum = tplCr[k] * 7 + (r - y)
                tplCr[k] = (crSum + if (crSum >= 0) 4 else -4) / 8
                val cbSum = tplCb[k] * 7 + (b - y)
                tplCb[k] = (cbSum + if (cbSum >= 0) 4 else -4) / 8
                k++
            }
        }
    }

    private fun sensorRectToPreviewBox(
        sr: Rect,
        active: Rect,
        sensorOrientation: Int,
        isFront: Boolean,
        digitalZoom: Float,
        out: FloatArray,
        offset: Int
    ): Boolean {
        val aw = active.width().toFloat()
        val ah = active.height().toFloat()
        val sx0 = (sr.left - active.left) / aw
        val sy0 = (sr.top - active.top) / ah
        val sx1 = (sr.right - active.left) / aw
        val sy1 = (sr.bottom - active.top) / ah
        var minX = 1f; var minY = 1f; var maxX = 0f; var maxY = 0f
        for (c in 0 until 4) {
            val sx = if ((c and 1) == 0) sx0 else sx1
            val sy = if (c < 2) sy0 else sy1
            val mx: Float
            val zy: Float
            when (sensorOrientation) {
                90 -> { mx = 1f - sy; zy = sx }
                180 -> { mx = 1f - sx; zy = 1f - sy }
                270 -> { mx = sy; zy = 1f - sx }
                else -> { mx = sx; zy = sy }
            }
            val zx = if (isFront) 1f - mx else mx
            val nx = (zx - 0.5f) * digitalZoom + 0.5f
            val ny = (zy - 0.5f) * digitalZoom + 0.5f
            if (nx < minX) minX = nx
            if (nx > maxX) maxX = nx
            if (ny < minY) minY = ny
            if (ny > maxY) maxY = ny
        }
        val cl = minX.coerceIn(0f, 1f)
        val ct = minY.coerceIn(0f, 1f)
        val cr = maxX.coerceIn(0f, 1f)
        val cb = maxY.coerceIn(0f, 1f)
        if (cr - cl < 0.02f || cb - ct < 0.02f) return false
        out[offset] = cl
        out[offset + 1] = ct
        out[offset + 2] = cr
        out[offset + 3] = cb
        return true
    }

    private fun previewPointToMeterRect(
        normX: Float,
        normY: Float,
        active: Rect,
        sensorOrientation: Int,
        isFront: Boolean,
        digitalZoom: Float
    ): MeteringRectangle? {
        if (!normX.isFinite() || !normY.isFinite() || active.width() <= 0 || active.height() <= 0) {
            return null
        }
        val z = if (digitalZoom.isFinite()) digitalZoom.coerceAtLeast(1.0f) else 1.0f
        val zx = ((normX.coerceIn(0f, 1f) - 0.5f) / z + 0.5f).coerceIn(0f, 1f)
        val zy = ((normY.coerceIn(0f, 1f) - 0.5f) / z + 0.5f).coerceIn(0f, 1f)
        val mx = if (isFront) 1f - zx else zx
        val (sx, sy) = when (sensorOrientation) {
            90 -> zy to (1f - mx)
            180 -> (1f - mx) to (1f - zy)
            270 -> (1f - zy) to mx
            else -> mx to zy
        }
        // Scale metering box inversely by crop zoom so pinpoint tracking stays constant in viewfinder space.
        val halfW = (active.width() * 0.075f / z).toInt().coerceAtLeast(32)
        val halfH = (active.height() * 0.075f / z).toInt().coerceAtLeast(32)
        val cx = active.left + (sx * active.width()).toInt()
        val cy = active.top + (sy * active.height()).toInt()
        return MeteringRectangle(
            Rect(
                (cx - halfW).coerceIn(active.left, active.right - 1),
                (cy - halfH).coerceIn(active.top, active.bottom - 1),
                (cx + halfW).coerceIn(active.left + 1, active.right),
                (cy + halfH).coerceIn(active.top + 1, active.bottom)
            ),
            MeteringRectangle.METERING_WEIGHT_MAX
        )
    }
}
