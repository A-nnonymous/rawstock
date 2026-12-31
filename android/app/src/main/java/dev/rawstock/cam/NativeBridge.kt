package dev.rawstock.cam

import java.nio.ByteBuffer

object NativeBridge {
    init {
        System.loadLibrary("rawstock")
    }

    external fun initEngine(): String
    external fun initEngineWithCache(cacheDir: String): String
    external fun allocOffHeapBuffer(bytes: Int): ByteBuffer?
    external fun freeOffHeapBuffer(buffer: ByteBuffer)
    external fun trimGpuMemory()
    external fun trimIdleGpuMemory()
    external fun trimSr2xGpuMemory()
    external fun trimMergeGpuMemory()
    external fun prewarmModePipelines(monoPro: Boolean, sr2x: Boolean, ultra: Boolean)
    external fun purgeNativeHeap()
    external fun setProfilerEnabled(enabled: Boolean)
    external fun pinCurrentThreadToEfficiencyCluster(): String
    external fun pinCurrentThreadNonPrime(): String
    external fun getHardwareProfileJson(): String
    external fun probeNpuRuntimeJson(nativeLibDir: String, cacheDir: String): String
    external fun setUseF16Compute(enabled: Boolean)
    external fun setF16Policy(policy: String, verifiedOk: Boolean)
    external fun runF16ParitySelfTest(): String
    external fun createBurstAlignSession(expectedFrames: Int): Long
    external fun pushBurstAlignFrame(
        sessionHandle: Long,
        rawBuffer: ByteBuffer,
        radiometryJson: String
    ): Int
    external fun destroyBurstAlignSession(sessionHandle: Long)
    external fun processRawBurstSessionFd(
        sessionHandle: Long,
        recipeJson: String,
        dngFd: Int,
        jpgFd: Int
    ): String
    external fun analyzeRawBitDepthJson(rawBuffer: ByteBuffer, radiometryJson: String): String
    external fun benchmarkGpuF16VsF32Json(
        rawBuffer: ByteBuffer,
        radiometryJson: String,
        recipeJson: String
    ): String
    external fun processRawToP010Buf(
        rawBuffer: ByteBuffer,
        radiometryJson: String,
        recipeJson: String,
        p010OutBuffer: ByteBuffer
    ): String
    external fun processRawToP010StridedBuf(
        rawBuffer: ByteBuffer,
        radiometryJson: String,
        recipeJson: String,
        yPlaneBuf: ByteBuffer,
        yOffset: Int,
        yStride: Int,
        uvPlaneBuf: ByteBuffer,
        uvOffset: Int,
        uvStride: Int
    ): String
    external fun getActiveLutRgba16f(): ByteArray?
    external fun getActiveLutInfo(): FloatArray?
    external fun computeManualWbGains(radiometryJson: String, kelvin: Float): FloatArray?
    external fun computeManualWbTransform(radiometryJson: String, kelvin: Float): FloatArray?
    external fun patchHeicMetaWithDisplayP3Icc(metaBox: ByteArray): ByteArray?
    external fun injectHeicDisplayP3Icc(heifFile: ByteArray): ByteArray?
    external fun patchHeicTailWithDisplayP3IccAndExif(
        metaBox: ByteArray,
        metaFileOffset: Long,
        radiometryJson: String
    ): ByteArray?
    external fun injectHeicDisplayP3IccAndExif(
        heifFile: ByteArray,
        radiometryJson: String
    ): ByteArray?
    external fun loadCalibrationJson(lensId: String, json: String): Boolean
    external fun listLutNames(): Array<String>
    external fun getAllLutAchromaticFlags(): BooleanArray?
    external fun getAllLutFilmFxMeta(): FloatArray?
    external fun preloadLutBytes(title: String, data: ByteArray): Int
    external fun preloadUserLutBytes(title: String, data: ByteArray): Int
    external fun loadLutBytes(title: String, data: ByteArray): Int
    external fun removeUserLut(rawName: String): Boolean
    external fun setActiveLut(index: Int): Boolean

    /** Parallel GPU ISP + 4:4:4 UltraHDR (`jpgFd`) // CPU Rayon Lossless JPEG DNG (`dngFd`). */
    external fun processRawCaptureFd(
        rawBuffer: ByteBuffer,
        radiometryJson: String,
        recipeJson: String,
        dngFd: Int,
        jpgFd: Int
    ): String

    /** Wave B (HDR+) & Wave C (SR 2x) multi-frame burst processor writing directly to MediaStore FDs. */
    external fun processRawBurstFd(
        rawBuffers: Array<ByteBuffer>,
        radiometryJsons: Array<String>,
        recipeJson: String,
        dngFd: Int,
        jpgFd: Int
    ): String
}
