package dev.rawstock.cam

import android.content.ContentResolver
import android.content.res.AssetManager
import android.net.Uri
import android.provider.DocumentsContract
import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

data class LutItem(
    val idx: Int,
    val rawName: String,
    val brand: String,
    val label: String,
    val isUserFile: Boolean = false
)

data class LutImportResult(
    val ok: Boolean,
    val activeIdx: Int = 0,
    val activeName: String = "Neutral",
    val displayTitle: String = "",
    val items: List<LutItem> = emptyList(),
    val errorMsg: String? = null
)

data class LutBatchImportResult(
    val importedCount: Int,
    val skippedCount: Int,
    val activeIdx: Int = -1,
    val activeName: String = "Neutral",
    val items: List<LutItem> = emptyList(),
    val errorMsg: String? = null
)

/**
 * Thread-safe owner for bundled clean-room spectral `.cube` stocks, procedural built-ins,
 * and user-imported Look Pack `.cube` LUT metadata, load sequencing, and preview synchronization.
 */
class LutCatalog {
    companion object {
        private const val TAG = "RawstockLutCatalog"
        private const val MAX_CUBE_BYTES = 16 * 1024 * 1024
        private const val MAX_BATCH_FILES = 64
        private const val MAX_SCAN_CANDIDATES = 256
        private const val MAX_TREE_DEPTH = 1
        private const val PACKED_LRU_CAPACITY = 6
        private const val BUNDLED_SPECTRAL_DIR = "luts/spectral"
    }

    private data class CachedLutPacket(
        val pkt: ByteArray?,
        val info: FloatArray?,
        val isAchromatic: Boolean,
        val sceneLogCode: Int
    )

    private val lock = Any()
    private val loadSeq = AtomicInteger(0)
    private val brandMap = LinkedHashMap<String, String>()
    private val labelMap = LinkedHashMap<String, String>()
    private val userFileMap = LinkedHashMap<String, File>()
    private val deletedRawNames = HashSet<String>()
    private val achromaticByName = java.util.concurrent.ConcurrentHashMap<String, Boolean>()
    private val sceneLogByName = java.util.concurrent.ConcurrentHashMap<String, Int>()
    private val filmFxByName = java.util.concurrent.ConcurrentHashMap<String, Pair<Float, Float>>()
    private val packedLru = object : LinkedHashMap<String, CachedLutPacket>(8, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, CachedLutPacket>?): Boolean =
            size > PACKED_LRU_CAPACITY
    }

    @Volatile var activeLutName: String = "Neutral"
        private set
    @Volatile var activeLutStrictlyAchromatic: Boolean = false
        private set
    @Volatile var activeLutSceneLogCode: Int = 0
        private set

    fun isLutStrictlyAchromatic(rawName: String): Boolean {
        if (rawName.equals("Neutral", ignoreCase = true)) return false
        achromaticByName[rawName]?.let { return it }
        return if (rawName == activeLutName) activeLutStrictlyAchromatic else false
    }

    /** Returns `true` when [rawName] declares an explicit scene-referred LogShaper. */
    fun isLutSceneLog(rawName: String): Boolean {
        if (rawName.equals("Neutral", ignoreCase = true)) return false
        sceneLogByName[rawName]?.let { return it != 0 }
        return if (rawName == activeLutName) activeLutSceneLogCode != 0 else false
    }

    /** Returns `(halation, grain)` declared by `# rawstock_film_fx:` (or legacy alias). */
    fun filmFxOf(rawName: String): Pair<Float, Float> {
        if (rawName.equals("Neutral", ignoreCase = true)) return 0f to 0f
        return filmFxByName[rawName] ?: (0f to 0f)
    }

    fun hasFilmFx(rawName: String): Boolean {
        val (h, g) = filmFxOf(rawName)
        return h > 1e-4f || g > 1e-4f
    }

    @Volatile
    var items: List<LutItem> = listOf(LutItem(0, "Neutral", "原片", "原片"))
        private set

    fun nextSeq(): Int = loadSeq.incrementAndGet()
    fun currentSeq(): Int = loadSeq.get()

    fun loadAllAndRestore(
        assets: AssetManager,
        filesDir: File,
        desiredName: String,
        glPreview: GlZeroCopyPreview
    ): Triple<List<LutItem>, Int, String> {
        val seq = loadSeq.incrementAndGet()
        synchronized(lock) {
            brandMap.clear()
            labelMap.clear()
            userFileMap.clear()
            deletedRawNames.clear()
            achromaticByName.clear()
            sceneLogByName.clear()
            filmFxByName.clear()
            packedLru.clear()
            achromaticByName["Neutral"] = false
            sceneLogByName["Neutral"] = 0
            filmFxByName["Neutral"] = 0f to 0f
            brandMap["Neutral"] = "原片"
            labelMap["Neutral"] = "原片"

            val names = try {
                assets.list(BUNDLED_SPECTRAL_DIR) ?: emptyArray()
            } catch (e: Exception) {
                Log.w(TAG, "assets.list($BUNDLED_SPECTRAL_DIR) failed: ${e.message}")
                emptyArray()
            }
            val sortedAssets = names
                .filter { it.endsWith(".cube", ignoreCase = true) }
                .sortedWith(compareBy({ filmRank(it) }, { it.lowercase(Locale.US) }))
            val metaByIdx = HashMap<Int, Triple<String, String, File?>>()
            for (name in sortedAssets) {
                try {
                    val bytes = assets.open("$BUNDLED_SPECTRAL_DIR/$name").use { it.readBytes() }
                    val clean = formatLutLabel(name)
                    val idx = NativeBridge.preloadLutBytes(clean, bytes)
                    if (idx >= 0) {
                        metaByIdx[idx] = Triple("物理胶片", clean, null)
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "preload spectral LUT $name failed: ${e.message}")
                }
            }

            val userDir = File(filesDir, "user_luts")
            userDir.listFiles()?.sortedBy { it.name }?.forEach { f ->
                if (f.isFile && f.name.endsWith(".cube", ignoreCase = true) && f.length() <= MAX_CUBE_BYTES.toLong()) {
                    try {
                        val rawNm = f.nameWithoutExtension
                        val idx = NativeBridge.preloadUserLutBytes(rawNm, f.readBytes())
                        if (idx >= 0) {
                            metaByIdx[idx] = Triple("我的", rawNm, f)
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "preload user LUT ${f.name} failed: ${e.message}")
                    }
                }
            }

            val allNames = NativeBridge.listLutNames().toList()
            refreshMetadataTablesLocked(allNames)
            for ((idx, meta) in metaByIdx) {
                val actualTitle = allNames.getOrNull(idx) ?: continue
                brandMap[actualTitle] = meta.first
                labelMap[actualTitle] = meta.second
                meta.third?.let { userFileMap[actualTitle] = it }
            }
            val built = rebuildItemsLocked(allNames)
            items = built
            val restoredIdx = allNames.indexOfFirst { it == desiredName }
                .takeIf { it >= 0 }
                ?: built.indexOfFirst { !it.isUserFile && it.label.equals(desiredName, ignoreCase = true) }
                    .takeIf { it >= 0 }?.let { built[it].idx }
                ?: built.indexOfFirst { it.label.equals(desiredName, ignoreCase = true) }
                    .takeIf { it >= 0 }?.let { built[it].idx }
                ?: 0
            val restoredName = allNames.getOrElse(restoredIdx) { "Neutral" }
            if (loadSeq.get() == seq) {
                activateAndSyncLocked(restoredIdx, restoredName, glPreview)
            }
            return Triple(built, restoredIdx, restoredName)
        }
    }

    fun selectAndSync(idx: Int, glPreview: GlZeroCopyPreview): Int {
        val seq = loadSeq.incrementAndGet()
        synchronized(lock) {
            if (loadSeq.get() != seq) return seq
            NativeBridge.setActiveLut(idx)
            val selName = items.firstOrNull { it.idx == idx }?.rawName ?: "Neutral"
            val cached = packedLru[selName]
            val pkt: ByteArray?
            val info: FloatArray?
            val isAch: Boolean
            val logCode: Int
            if (cached != null) {
                pkt = cached.pkt
                info = cached.info
                isAch = cached.isAchromatic
                logCode = cached.sceneLogCode
            } else {
                pkt = NativeBridge.getActiveLutRgba16f()
                info = NativeBridge.getActiveLutInfo()
                isAch = (info?.getOrNull(9) ?: 0f) > 0.5f
                logCode = Math.round(info?.getOrNull(10) ?: 0f).coerceIn(0, 3)
                packedLru[selName] = CachedLutPacket(pkt, info, isAch, logCode)
            }
            achromaticByName[selName] = isAch
            sceneLogByName[selName] = logCode
            if (loadSeq.get() == seq) {
                activeLutName = selName
                activeLutStrictlyAchromatic = isAch
                activeLutSceneLogCode = logCode
                glPreview.uploadLutRgba16f(pkt, info?.getOrNull(0) ?: 1.0f, info)
            }
        }
        return seq
    }

    fun syncPreviewOnly(glPreview: GlZeroCopyPreview) {
        synchronized(lock) {
            val pkt = NativeBridge.getActiveLutRgba16f()
            val info = NativeBridge.getActiveLutInfo()
            val isAch = (info?.getOrNull(9) ?: 0f) > 0.5f
            val logCode = Math.round(info?.getOrNull(10) ?: 0f).coerceIn(0, 3)
            achromaticByName[activeLutName] = isAch
            sceneLogByName[activeLutName] = logCode
            activeLutStrictlyAchromatic = isAch
            activeLutSceneLogCode = logCode
            glPreview.uploadLutRgba16f(pkt, info?.getOrNull(0) ?: 1.0f, info)
        }
    }

    fun importUserCube(
        resolver: ContentResolver,
        uri: Uri,
        title: String,
        filesDir: File,
        glPreview: GlZeroCopyPreview
    ): LutImportResult {
        val seq = loadSeq.incrementAndGet()
        val (bytes, err) = readCubeBytesBounded(resolver, uri)
        if (err != null || bytes == null) {
            return LutImportResult(ok = false, errorMsg = err ?: "读取 .cube 文件失败")
        }

        synchronized(lock) {
            if (loadSeq.get() != seq) {
                return LutImportResult(ok = false, errorMsg = null)
            }
            val idx = UiDispatch.safeGet(TAG, "loadLutBytes", -1) {
                NativeBridge.loadLutBytes(title, bytes)
            }
            if (idx < 0) {
                return LutImportResult(ok = false, errorMsg = "无效的 .cube 滤镜文件")
            }
            val dest = persistUserCubeBytes(filesDir, title, bytes)
            val allNames = NativeBridge.listLutNames().toList()
            val insertedName = allNames.getOrNull(idx) ?: title
            val prevFile = userFileMap.put(insertedName, dest)
            if (prevFile != null && prevFile.absolutePath != dest.absolutePath) {
                AtomicFileWriter.deleteQuietly(prevFile)
            }
            brandMap[insertedName] = "我的"
            labelMap[insertedName] = title
            deletedRawNames.remove(insertedName)
            refreshMetadataTablesLocked(allNames)
            val built = rebuildItemsLocked(allNames)
            items = built
            val pkt = NativeBridge.getActiveLutRgba16f()
            val info = NativeBridge.getActiveLutInfo()
            val isAch = (info?.getOrNull(9) ?: 0f) > 0.5f
            val logCode = Math.round(info?.getOrNull(10) ?: 0f).coerceIn(0, 3)
            achromaticByName[insertedName] = isAch
            sceneLogByName[insertedName] = logCode
            packedLru[insertedName] = CachedLutPacket(pkt, info, isAch, logCode)
            activeLutName = insertedName
            activeLutStrictlyAchromatic = isAch
            activeLutSceneLogCode = logCode
            glPreview.uploadLutRgba16f(pkt, info?.getOrNull(0) ?: 1.0f, info)
            return LutImportResult(
                ok = true,
                activeIdx = idx,
                activeName = insertedName,
                displayTitle = title,
                items = built
            )
        }
    }

    /**
     * Batch-imports all valid `.cube` files from a user-selected Look Pack folder via pure
     * Android SDK [DocumentsContract] (zero AndroidX dependencies). Traverses the selected
     * folder plus at most [MAX_TREE_DEPTH] nested directory level, capped at [MAX_BATCH_FILES]
     * files and [MAX_CUBE_BYTES] bytes per file.
     */
    fun importUserCubeFolder(
        resolver: ContentResolver,
        treeUri: Uri,
        filesDir: File,
        glPreview: GlZeroCopyPreview
    ): LutBatchImportResult {
        val seq = loadSeq.incrementAndGet()
        val rootDocId = try {
            DocumentsContract.getTreeDocumentId(treeUri)
        } catch (e: Exception) {
            return LutBatchImportResult(0, 0, errorMsg = "无法访问所选文件夹")
        }
        val found = ArrayList<Pair<String, Uri>>()
        collectCubeDocuments(resolver, treeUri, rootDocId, 0, found)
        if (found.isEmpty()) {
            return LutBatchImportResult(0, 0, errorMsg = "该文件夹中未找到 .cube 文件")
        }
        val allSorted = found.sortedBy { it.first.lowercase(Locale.US) }
        val sorted = allSorted.take(MAX_BATCH_FILES)
        var skipped = (allSorted.size - sorted.size).coerceAtLeast(0)
        var imported = 0
        var firstImportedTitle: String? = null
        var superseded = false

        // Read SAF bytes outside `synchronized(lock)` so IPC never blocks preview/shutter LUT reads.
        for ((rawTitle, docUri) in sorted) {
            if (loadSeq.get() != seq) {
                superseded = true
                break
            }
            val (bytes, err) = readCubeBytesBounded(resolver, docUri)
            if (err != null || bytes == null) {
                skipped++
                continue
            }
            val dest = persistUserCubeBytes(filesDir, rawTitle, bytes)
            synchronized(lock) {
                val idx = UiDispatch.safeGet(TAG, "preloadUserLutBytes", -1) {
                    NativeBridge.preloadUserLutBytes(rawTitle, bytes)
                }
                if (idx < 0) {
                    AtomicFileWriter.deleteQuietly(dest)
                    skipped++
                } else {
                    val allNamesNow = NativeBridge.listLutNames().toList()
                    val actualTitle = allNamesNow.getOrNull(idx) ?: rawTitle
                    val prev = userFileMap.put(actualTitle, dest)
                    if (prev != null && prev.absolutePath != dest.absolutePath) {
                        AtomicFileWriter.deleteQuietly(prev)
                    }
                    brandMap[actualTitle] = "我的"
                    labelMap[actualTitle] = rawTitle
                    deletedRawNames.remove(actualTitle)
                    packedLru.remove(actualTitle)
                    sceneLogByName.remove(actualTitle)
                    achromaticByName.remove(actualTitle)
                    filmFxByName.remove(actualTitle)
                    if (firstImportedTitle == null) firstImportedTitle = actualTitle
                    imported++
                }
            }
        }

        if (imported == 0) {
            return LutBatchImportResult(
                0,
                skipped,
                errorMsg = if (superseded) null else "未找到有效的 .cube 滤镜文件"
            )
        }

        synchronized(lock) {
            val allNames = NativeBridge.listLutNames().toList()
            refreshMetadataTablesLocked(allNames)
            val built = rebuildItemsLocked(allNames)
            items = built
            val targetName = firstImportedTitle ?: "Neutral"
            val targetIdx = allNames.indexOf(targetName).takeIf { it >= 0 } ?: 0
            if (!superseded && loadSeq.get() == seq) {
                activateAndSyncLocked(targetIdx, targetName, glPreview)
            }
            return LutBatchImportResult(
                importedCount = imported,
                skippedCount = skipped,
                activeIdx = if (!superseded && loadSeq.get() == seq) targetIdx else -1,
                activeName = if (!superseded && loadSeq.get() == seq) targetName else activeLutName,
                items = built
            )
        }
    }

    private fun collectCubeDocuments(
        resolver: ContentResolver,
        treeUri: Uri,
        parentDocId: String,
        depth: Int,
        out: MutableList<Pair<String, Uri>>
    ) {
        if (out.size >= MAX_SCAN_CANDIDATES) return
        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId)
        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE
        )
        try {
            resolver.query(childrenUri, projection, null, null, null)?.use { c ->
                val idIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val nameIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                val mimeIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                while (c.moveToNext() && out.size < MAX_SCAN_CANDIDATES) {
                    val docId = if (idIdx >= 0) c.getString(idIdx) else null ?: continue
                    val name = if (nameIdx >= 0) c.getString(nameIdx) else null ?: continue
                    val mime = if (mimeIdx >= 0) c.getString(mimeIdx) ?: "" else ""
                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                        if (depth < MAX_TREE_DEPTH) {
                            collectCubeDocuments(resolver, treeUri, docId, depth + 1, out)
                        }
                    } else if (name.endsWith(".cube", ignoreCase = true)) {
                        val title = name.replace(Regex("(?i)\\.cube$"), "").ifBlank { "custom" }
                        val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
                        out.add(title to docUri)
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "collectCubeDocuments failed at depth=$depth: ${e.message}")
        }
    }

    private fun readCubeBytesBounded(resolver: ContentResolver, uri: Uri): Pair<ByteArray?, String?> {
        var tooLarge = false
        val bytes = try {
            resolver.openInputStream(uri)?.use { ins ->
                val out = ByteArrayOutputStream()
                val buf = ByteArray(16384)
                var total = 0
                while (true) {
                    val r = ins.read(buf)
                    if (r <= 0) break
                    total += r
                    if (total > MAX_CUBE_BYTES) {
                        tooLarge = true
                        return@use null
                    }
                    out.write(buf, 0, r)
                }
                out.toByteArray()
            }
        } catch (e: Exception) {
            Log.w(TAG, "read .cube failed: ${e.message}")
            return null to "读取 .cube 文件失败"
        }
        if (tooLarge) return null to "文件超过 16MB 上限"
        if (bytes == null || bytes.isEmpty()) return null to "文件为空或无法读取"
        return bytes to null
    }

    private fun persistUserCubeBytes(filesDir: File, title: String, bytes: ByteArray): File {
        val safeName = title.replace(Regex("[^A-Za-z0-9_\\-\\u4e00-\\u9fa5]"), "_")
            .take(48).ifEmpty { "custom" }
        val userDir = File(filesDir, "user_luts").apply { mkdirs() }
        var dest = File(userDir, "$safeName.cube")
        var suffix = 2
        while (dest.exists() && suffix <= 99) {
            dest = File(userDir, "${safeName}_$suffix.cube")
            suffix++
        }
        if (!AtomicFileWriter.writeBytes(dest, bytes)) {
            Log.w(TAG, "atomic persist user LUT failed: ${dest.name}")
        }
        return dest
    }

    private fun refreshMetadataTablesLocked(allNames: List<String>) {
        val achFlags = UiDispatch.safeGet(TAG, "getAllLutAchromaticFlags", null) {
            NativeBridge.getAllLutAchromaticFlags()
        }
        if (achFlags != null) {
            val n = minOf(allNames.size, achFlags.size)
            for (i in 0 until n) {
                achromaticByName[allNames[i]] = achFlags[i]
            }
        }
        val fxMeta = UiDispatch.safeGet(TAG, "getAllLutFilmFxMeta", null) {
            NativeBridge.getAllLutFilmFxMeta()
        }
        if (fxMeta != null) {
            val n = minOf(allNames.size, fxMeta.size / 2)
            for (i in 0 until n) {
                filmFxByName[allNames[i]] = fxMeta[i * 2] to fxMeta[i * 2 + 1]
            }
        }
    }

    private fun activateAndSyncLocked(idx: Int, name: String, glPreview: GlZeroCopyPreview) {
        NativeBridge.setActiveLut(idx)
        val pkt = NativeBridge.getActiveLutRgba16f()
        val info = NativeBridge.getActiveLutInfo()
        val isAch = (info?.getOrNull(9) ?: 0f) > 0.5f
        val logCode = Math.round(info?.getOrNull(10) ?: 0f).coerceIn(0, 3)
        achromaticByName[name] = isAch
        sceneLogByName[name] = logCode
        packedLru[name] = CachedLutPacket(pkt, info, isAch, logCode)
        activeLutName = name
        activeLutStrictlyAchromatic = isAch
        activeLutSceneLogCode = logCode
        glPreview.uploadLutRgba16f(pkt, info?.getOrNull(0) ?: 1.0f, info)
    }

    /** Removes a user-imported `.cube` file & unregisters it from Rust; resets to Neutral ONLY if [wasActive]. */
    fun deleteUserLut(rawName: String, wasActive: Boolean, glPreview: GlZeroCopyPreview): Triple<Boolean, List<LutItem>, Int> {
        val seq = loadSeq.incrementAndGet()
        synchronized(lock) {
            val file = userFileMap.remove(rawName) ?: return Triple(false, items, -1)
            AtomicFileWriter.deleteQuietly(file)
            NativeBridge.removeUserLut(rawName)
            brandMap.remove(rawName)
            labelMap.remove(rawName)
            deletedRawNames.remove(rawName)
            achromaticByName.remove(rawName)
            sceneLogByName.remove(rawName)
            filmFxByName.remove(rawName)
            packedLru.remove(rawName)
            val allNames = NativeBridge.listLutNames().toList()
            val rebuilt = rebuildItemsLocked(allNames)
            items = rebuilt
            if (wasActive && loadSeq.get() == seq) {
                activateAndSyncLocked(0, "Neutral", glPreview)
                return Triple(true, rebuilt, 0)
            }
            return Triple(true, rebuilt, -1)
        }
    }

    fun isUserLut(rawName: String): Boolean = synchronized(lock) { userFileMap.containsKey(rawName) }

    fun displayNameOf(rawName: String): String = synchronized(lock) {
        if (rawName.equals("Neutral", ignoreCase = true)) "原片"
        else labelMap[rawName] ?: rawName
    }

    private fun rebuildItemsLocked(names: List<String>): List<LutItem> {
        val src = if (names.isNotEmpty()) names else listOf("Neutral")
        return src.mapIndexedNotNull { i, n ->
            if (i > 0 && n in deletedRawNames) return@mapIndexedNotNull null
            val brand = if (i == 0 || n.equals("Neutral", ignoreCase = true)) {
                "原片"
            } else {
                brandMap[n] ?: if (n.startsWith("Rawstock ")) "内置" else "我的"
            }
            val label = labelMap[n] ?: displayNameFallback(n)
            LutItem(i, n, brand, label, isUserFile = userFileMap.containsKey(n))
        }
    }

    private fun displayNameFallback(raw: String): String =
        if (raw.equals("Neutral", ignoreCase = true)) "原片" else raw

    private fun filmRank(fileName: String): Int = when (fileName.lowercase(Locale.US)) {
        "spectral_daylight_print_p3.cube" -> 0
        "spectral_warm_portrait_p3.cube" -> 1
        "spectral_cine_print_p3.cube" -> 2
        "spectral_vivid_positive_p3.cube" -> 3
        "spectral_silver_pan_p3.cube" -> 4
        "spectral_portrait_160_p3.cube" -> 5
        "spectral_portrait_400_p3.cube" -> 6
        "spectral_portrait_800_p3.cube" -> 7
        "spectral_studio_color_800_p3.cube" -> 8
        "spectral_editorial_scan_800_p3.cube" -> 9
        "spectral_documentary_matte_p3.cube" -> 10
        "spectral_urban_split_neg_p3.cube" -> 11
        "spectral_deep_silver_mono_p3.cube" -> 12
        "spectral_crisp_positive_p3.cube" -> 13
        else -> 50
    }

    fun swatchColorOf(label: String, brand: String): Int = when (label) {
        "原片" -> android.graphics.Color.parseColor("#FFECEFF3")
        "日光负片" -> android.graphics.Color.parseColor("#FF58B088")
        "人像暖负" -> android.graphics.Color.parseColor("#FFE09B72")
        "电影印片" -> android.graphics.Color.parseColor("#FF4A8C96")
        "鲜明正片" -> android.graphics.Color.parseColor("#FFD9534F")
        "全色银盐" -> android.graphics.Color.parseColor("#FFB9C0CC")
        "柔和人像 160" -> android.graphics.Color.parseColor("#FFEBC7B2")
        "暖金人像 400" -> android.graphics.Color.parseColor("#FFE5A66E")
        "高感人像 800" -> android.graphics.Color.parseColor("#FFD47E4A")
        "影棚彩负 800" -> android.graphics.Color.parseColor("#FF4D88C8")
        "纪实扫描 800" -> android.graphics.Color.parseColor("#FF2E869E")
        "纪实低饱和" -> android.graphics.Color.parseColor("#FF6E7F8A")
        "街头青橙" -> android.graphics.Color.parseColor("#FF3E8C84")
        "深银高反差" -> android.graphics.Color.parseColor("#FF7D8590")
        "明快反转" -> android.graphics.Color.parseColor("#FFDC6E3C")
        "Rawstock Mute" -> android.graphics.Color.parseColor("#FF5A87A1")
        "Rawstock Amber" -> android.graphics.Color.parseColor("#FFD4844C")
        "Rawstock Ortho Mono" -> android.graphics.Color.parseColor("#FFD0D5DD")
        else -> when (brand) {
            "内置" -> android.graphics.Color.parseColor("#FF5A87A1")
            else -> CameraTheme.ACCENT
        }
    }

    private fun formatLutLabel(rawName: String): String = when (rawName.lowercase(Locale.US)) {
        "spectral_daylight_print_p3.cube" -> "日光负片"
        "spectral_warm_portrait_p3.cube" -> "人像暖负"
        "spectral_cine_print_p3.cube" -> "电影印片"
        "spectral_vivid_positive_p3.cube" -> "鲜明正片"
        "spectral_silver_pan_p3.cube" -> "全色银盐"
        "spectral_portrait_160_p3.cube" -> "柔和人像 160"
        "spectral_portrait_400_p3.cube" -> "暖金人像 400"
        "spectral_portrait_800_p3.cube" -> "高感人像 800"
        "spectral_studio_color_800_p3.cube" -> "影棚彩负 800"
        "spectral_editorial_scan_800_p3.cube" -> "纪实扫描 800"
        "spectral_documentary_matte_p3.cube" -> "纪实低饱和"
        "spectral_urban_split_neg_p3.cube" -> "街头青橙"
        "spectral_deep_silver_mono_p3.cube" -> "深银高反差"
        "spectral_crisp_positive_p3.cube" -> "明快反转"
        else -> {
            val base = rawName
                .removePrefix("spectral_")
                .removeSuffix("_p3.cube")
                .removeSuffix("_srgb.cube")
                .removeSuffix(".cube")
                .replace('_', ' ')
                .trim()
            if (base.equals("Neutral", ignoreCase = true) || base.isEmpty()) "原片"
            else base.split(' ')
                .filter { it.isNotEmpty() }
                .joinToString(" ") { w -> w.replaceFirstChar { it.titlecase(Locale.US) } }
        }
    }
}
