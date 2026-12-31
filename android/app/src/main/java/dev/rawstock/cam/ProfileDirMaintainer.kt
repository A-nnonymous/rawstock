package dev.rawstock.cam

import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.DocumentsContract
import android.provider.MediaStore
import java.io.File
import java.io.FileOutputStream
import java.io.IOException

/**
 * Unified lifecycle & deduplication manager for `Documents/Rawstock/` diagnostic artifacts
 * (`profile`, `probe`, `autotune`, `crash`, `tombstone`).
 *
 * Prevents MediaStore `(1)..(8)` duplicate buildup via in-place `"wt"` overwrite, performs
 * quiet upgrade/startup sweeps keeping at most 1 canonical file per prefix, and provides a
 * strictly-scoped SAF cleaner for legacy cross-signature orphans that MediaStore forbids
 * this signing key from overwriting or deleting directly.
 */
internal object ProfileDirMaintainer {
    const val PREFIX_PROFILE = "rawstock_profile_"
    const val PREFIX_PROBE = "rawstock_probe_"
    const val PREFIX_AUTOTUNE = "rawstock_autotune_"
    const val PREFIX_CRASH = "rawstock_crash_"
    const val PREFIX_TOMBSTONE = "rawstock_tombstone_"

    val JSON_PREFIXES = listOf(PREFIX_PROFILE, PREFIX_PROBE, PREFIX_AUTOTUNE)
    val CRASH_PREFIXES = listOf(PREFIX_CRASH, PREFIX_TOMBSTONE)
    val ALL_PREFIXES = listOf(PREFIX_PROFILE, PREFIX_PROBE, PREFIX_AUTOTUNE, PREFIX_CRASH, PREFIX_TOMBSTONE)

    private const val PREFS_NAME = "rawstock_dir_hygiene"
    private const val KEY_LAST_VC = "last_maintained_version_code"
    private const val KEY_SAF_TREE_URI = "saf_tree_uri"
    private const val CRASH_RETENTION_MS = 3L * 24L * 60L * 60L * 1000L
    private const val DOCS_REL_PATH = "Documents/Rawstock"
    private val VERSION_CODE_REGEX = Regex("\"versionCode\"\\s*:\\s*(\\d+)")

    data class DirHealth(
        val totalFiles: Int,
        val totalBytes: Long,
        val duplicateCount: Int,
        val staleCrashCount: Int,
        val unownedOrphans: List<String>
    )

    data class WriteResult(
        val displayPath: String,
        val purgedCount: Int,
        val unownedOrphans: List<String>
    )

    data class MaintenanceResult(
        val deletedCount: Int,
        val didUpgradeSweep: Boolean,
        val health: DirHealth
    )

    private data class MsEntry(
        val uri: Uri,
        val name: String,
        val sizeBytes: Long,
        val dateModifiedSec: Long
    )

    fun canonicalNameForPrefix(prefix: String): String = when (prefix.lowercase()) {
        PREFIX_PROFILE -> "${PREFIX_PROFILE}latest.json"
        PREFIX_PROBE -> "${PREFIX_PROBE}latest.json"
        PREFIX_AUTOTUNE -> "${PREFIX_AUTOTUNE}latest.json"
        PREFIX_CRASH -> "${PREFIX_CRASH}latest.txt"
        PREFIX_TOMBSTONE -> "${PREFIX_TOMBSTONE}latest.pb"
        else -> "${prefix}latest.json"
    }

    fun prefixForFileName(name: String): String? =
        ALL_PREFIXES.firstOrNull { name.startsWith(it, ignoreCase = true) }

    fun isRawstockDir(relPath: String?): Boolean {
        val norm = relPath?.trim()?.trimEnd('/') ?: return false
        return norm.equals(DOCS_REL_PATH, ignoreCase = true) ||
            norm.endsWith("/$DOCS_REL_PATH", ignoreCase = true)
    }

    fun isManagedFile(name: String, prefixes: List<String>): Boolean {
        if (prefixes.none { name.startsWith(it, ignoreCase = true) }) return false
        val low = name.lowercase()
        return low.endsWith(".json") || low.endsWith(".txt") || low.endsWith(".pb") || low.endsWith(".tmp")
    }

    private fun queryManagedMediaStore(context: Context, prefixes: List<String>): List<MsEntry> {
        val out = mutableListOf<MsEntry>()
        try {
            val col = MediaStore.Files.getContentUri("external")
            val proj = arrayOf(
                MediaStore.MediaColumns._ID,
                MediaStore.MediaColumns.DISPLAY_NAME,
                MediaStore.MediaColumns.RELATIVE_PATH,
                MediaStore.MediaColumns.SIZE,
                MediaStore.MediaColumns.DATE_MODIFIED
            )
            val sel = "${MediaStore.MediaColumns.RELATIVE_PATH} LIKE ?"
            val args = arrayOf("%$DOCS_REL_PATH%")
            context.contentResolver.query(col, proj, sel, args, null)?.use { c ->
                val idIdx = c.getColumnIndexOrThrow(MediaStore.MediaColumns._ID)
                val nameIdx = c.getColumnIndexOrThrow(MediaStore.MediaColumns.DISPLAY_NAME)
                val relIdx = c.getColumnIndexOrThrow(MediaStore.MediaColumns.RELATIVE_PATH)
                val sizeIdx = c.getColumnIndexOrThrow(MediaStore.MediaColumns.SIZE)
                val modIdx = c.getColumnIndexOrThrow(MediaStore.MediaColumns.DATE_MODIFIED)
                while (c.moveToNext()) {
                    val nm = c.getString(nameIdx) ?: continue
                    val rel = c.getString(relIdx)
                    if (!isRawstockDir(rel)) continue
                    if (!isManagedFile(nm, prefixes)) continue
                    val uri = ContentUris.withAppendedId(col, c.getLong(idIdx))
                    val sz = c.getLong(sizeIdx).coerceAtLeast(0L)
                    val dm = c.getLong(modIdx).coerceAtLeast(0L)
                    out.add(MsEntry(uri, nm, sz, dm))
                }
            }
        } catch (_: Throwable) {}
        return out
    }

    private fun isWritableMediaStore(context: Context, uri: Uri): Boolean {
        return try {
            context.contentResolver.openFileDescriptor(uri, "rw")?.use { true } ?: false
        } catch (_: SecurityException) {
            false
        } catch (_: Throwable) {
            false
        }
    }

    private fun tryDeleteMediaStore(context: Context, uri: Uri): Int {
        return try {
            context.contentResolver.delete(uri, null, null)
        } catch (_: SecurityException) {
            -1
        } catch (_: Throwable) {
            0
        }
    }

    private fun appPrivateDirs(context: Context): List<File> =
        listOfNotNull(context.getExternalFilesDir(null), context.filesDir)
            .distinctBy { it.absolutePath }

    private fun writeFallbackAtomic(context: Context, canonicalName: String, bytes: ByteArray): File {
        val baseDir = context.getExternalFilesDir(null) ?: context.filesDir
        val fallback = File(baseDir, canonicalName)
        val tmp = File(baseDir, "$canonicalName.tmp")
        try {
            FileOutputStream(tmp).use { fos ->
                fos.write(bytes)
                fos.flush()
                try { fos.fd.sync() } catch (_: Throwable) {}
            }
            if (!tmp.renameTo(fallback)) {
                fallback.delete()
                if (!tmp.renameTo(fallback)) {
                    fallback.writeBytes(bytes)
                    tmp.delete()
                }
            }
        } catch (_: Throwable) {
            try { tmp.delete() } catch (_: Throwable) {}
            try { fallback.writeBytes(bytes) } catch (_: Throwable) {}
        }
        return fallback
    }

    private fun purgeAppPrivate(
        context: Context,
        prefixes: List<String>,
        keepFile: File? = null
    ): Int {
        var deleted = 0
        val keepPath = keepFile?.absolutePath
        for (dir in appPrivateDirs(context)) {
            val files = try { dir.listFiles() } catch (_: Throwable) { null } ?: continue
            for (f in files) {
                if (!f.isFile || f.absolutePath == keepPath) continue
                if (isManagedFile(f.name, prefixes)) {
                    if (try { f.delete() } catch (_: Throwable) { false }) deleted++
                }
            }
        }
        return deleted
    }

    private fun getPersistedSafTree(context: Context): Uri? {
        val raw = try {
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getString(KEY_SAF_TREE_URI, null)
        } catch (_: Throwable) { null } ?: return null
        val uri = try { Uri.parse(raw) } catch (_: Throwable) { return null }
        if (!isValidRawstockTreeUri(uri)) return null
        val stillGranted = try {
            context.contentResolver.persistedUriPermissions.any {
                it.uri == uri && it.isReadPermission && it.isWritePermission
            }
        } catch (_: Throwable) { false }
        return if (stillGranted) uri else null
    }

    fun savePersistedSafTree(context: Context, uri: Uri) {
        try {
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                .putString(KEY_SAF_TREE_URI, uri.toString())
                .apply()
        } catch (_: Throwable) {}
    }

    /**
     * Atomically replaces the canonical file for `prefix` in `Documents/Rawstock/`, preferring
     * in-place `"wt"` overwrite so MediaStore never increments `(1)..(8)` suffixes. If the
     * canonical name is locked by a prior uninstalled signing key, overwrites an existing
     * app-owned entry for `prefix` in place and reports the unowned orphan name.
     */
    fun writeCanonicalFile(
        context: Context,
        prefix: String,
        canonicalName: String,
        mime: String,
        bytes: ByteArray
    ): WriteResult {
        val orphans = LinkedHashSet<String>()
        val existing = queryManagedMediaStore(context, listOf(prefix))

        // 1. Prefer exact canonical name overwrite in place.
        val canonicalEntry = existing.firstOrNull { it.name.equals(canonicalName, ignoreCase = true) }
        if (canonicalEntry != null) {
            try {
                val os = context.contentResolver.openOutputStream(canonicalEntry.uri, "wt")
                    ?: throw IOException("openOutputStream(wt) returned null")
                os.use { it.write(bytes) }
                val (purged, remOrphans) = purgeArtifacts(context, listOf(prefix), keepUri = canonicalEntry.uri)
                orphans.addAll(remOrphans)
                return WriteResult("$DOCS_REL_PATH/${canonicalEntry.name}", purged, orphans.toList())
            } catch (_: SecurityException) {
                orphans.add(canonicalEntry.name)
            } catch (_: Throwable) {}
        }

        // 2. Overwrite newest existing app-owned entry for this prefix in place (no new `(N)` suffix).
        val candidates = existing
            .filter { it.uri != canonicalEntry?.uri }
            .sortedByDescending { it.dateModifiedSec }
        for (entry in candidates) {
            try {
                val os = context.contentResolver.openOutputStream(entry.uri, "wt")
                    ?: throw IOException("openOutputStream(wt) returned null")
                os.use { it.write(bytes) }
                val (purged, remOrphans) = purgeArtifacts(context, listOf(prefix), keepUri = entry.uri)
                orphans.addAll(remOrphans)
                return WriteResult("$DOCS_REL_PATH/${entry.name}", purged, orphans.toList())
            } catch (_: SecurityException) {
                orphans.add(entry.name)
            } catch (_: Throwable) {}
        }

        // 3. No writable entry exists yet: insert a new pending entry and publish once.
        val col = MediaStore.Files.getContentUri("external")
        val cv = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, canonicalName)
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOCUMENTS + "/Rawstock")
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val insertedUri = try {
            context.contentResolver.insert(col, cv)
        } catch (_: Throwable) { null }
        if (insertedUri != null) {
            try {
                val os = context.contentResolver.openOutputStream(insertedUri)
                    ?: throw IOException("openOutputStream returned null")
                os.use { it.write(bytes) }
                val publish = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
                val rows = context.contentResolver.update(insertedUri, publish, null, null)
                if (rows <= 0) throw IOException("IS_PENDING publish updated 0 rows")
                val (purged, remOrphans) = purgeArtifacts(context, listOf(prefix), keepUri = insertedUri)
                orphans.addAll(remOrphans)
                val actualName = try {
                    context.contentResolver.query(
                        insertedUri, arrayOf(MediaStore.MediaColumns.DISPLAY_NAME), null, null, null
                    )?.use { c -> if (c.moveToFirst()) c.getString(0) else null }
                } catch (_: Throwable) { null } ?: canonicalName
                return WriteResult("$DOCS_REL_PATH/$actualName", purged, orphans.toList())
            } catch (_: Throwable) {
                try { context.contentResolver.delete(insertedUri, null, null) } catch (_: Throwable) {}
            }
        }

        // 4. Final fallback: app-private atomic write.
        val fallback = writeFallbackAtomic(context, canonicalName, bytes)
        val purged = purgeAppPrivate(context, listOf(prefix), keepFile = fallback)
        return WriteResult(fallback.absolutePath, purged, orphans.toList())
    }

    /**
     * Deletes app-owned diagnostic artifacts matching `prefixes` across MediaStore
     * `Documents/Rawstock`, app-private directories, and any persisted SAF tree grant.
     * Returns `(deletedCount, unownedOrphanNames)`.
     */
    fun purgeArtifacts(
        context: Context,
        prefixes: List<String> = ALL_PREFIXES,
        keepUri: Uri? = null,
        keepFile: File? = null
    ): Pair<Int, List<String>> {
        var deleted = 0
        val orphans = LinkedHashSet<String>()
        for (entry in queryManagedMediaStore(context, prefixes)) {
            if (entry.uri == keepUri) continue
            val res = tryDeleteMediaStore(context, entry.uri)
            if (res > 0) {
                deleted += res
            } else if (res < 0 || !isWritableMediaStore(context, entry.uri)) {
                orphans.add(entry.name)
            }
        }
        deleted += purgeAppPrivate(context, prefixes, keepFile = keepFile)

        // If the user previously granted SAF access to Documents/Rawstock and requested a full purge
        // (no keepUri/keepFile), clean matching files inside the SAF tree as well.
        if (keepUri == null && keepFile == null) {
            val safTree = getPersistedSafTree(context)
            if (safTree != null) {
                val (safDel, _) = cleanViaSafTree(
                    context, safTree, keepFreshCrash = false, purgeAll = true, prefixes = prefixes
                )
                deleted += safDel
                orphans.clear()
            }
        }
        return deleted to orphans.toList()
    }

    fun inspectDirHealth(context: Context): DirHealth {
        val entries = queryManagedMediaStore(context, ALL_PREFIXES)
        var totalBytes = 0L
        var duplicateCount = 0
        var staleCrashCount = 0
        val orphans = LinkedHashSet<String>()
        val nowSec = System.currentTimeMillis() / 1000L

        for (prefix in ALL_PREFIXES) {
            val group = entries.filter { it.name.startsWith(prefix, ignoreCase = true) }
            if (group.size > 1) {
                duplicateCount += group.size - 1
            }
            for (e in group) {
                totalBytes += e.sizeBytes
                if (!isWritableMediaStore(context, e.uri)) {
                    orphans.add(e.name)
                }
                if (prefix in CRASH_PREFIXES && (nowSec - e.dateModifiedSec) * 1000L > CRASH_RETENTION_MS) {
                    staleCrashCount++
                }
            }
        }
        return DirHealth(
            totalFiles = entries.size,
            totalBytes = totalBytes,
            duplicateCount = duplicateCount,
            staleCrashCount = staleCrashCount,
            unownedOrphans = orphans.toList()
        )
    }

    /**
     * Performs automatic startup/upgrade maintenance (and explicit user-initiated cleanup).
     * Deduplicates `(N)` copies, sweeps old crash dumps (> 3 days, on upgrade, or when forced),
     * clears stale probe JSON on upgrade, and automatically reuses any persisted SAF grant.
     */
    fun runMaintenance(
        context: Context,
        currentVersionCode: Long,
        keepFreshCrash: Boolean,
        forcePurgeCrashes: Boolean = false
    ): MaintenanceResult {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val lastVc = prefs.getLong(KEY_LAST_VC, -1L)
        val isUpgrade = currentVersionCode > 0L && currentVersionCode != lastVc
        var deleted = 0
        val nowSec = System.currentTimeMillis() / 1000L

        val entries = queryManagedMediaStore(context, ALL_PREFIXES)
        for (prefix in ALL_PREFIXES) {
            val group = entries.filter { it.name.startsWith(prefix, ignoreCase = true) }
            if (group.isEmpty()) continue
            val canonical = canonicalNameForPrefix(prefix)

            val shouldDropAllForPrefix = when {
                prefix == PREFIX_PROBE && isUpgrade -> true
                prefix in CRASH_PREFIXES && !keepFreshCrash && (isUpgrade || forcePurgeCrashes) -> true
                else -> false
            }
            if (shouldDropAllForPrefix) {
                for (e in group) {
                    val r = tryDeleteMediaStore(context, e.uri)
                    if (r > 0) deleted += r
                }
                continue
            }

            if (prefix in CRASH_PREFIXES && !keepFreshCrash) {
                // Keep at most 1 newest crash/tombstone younger than CRASH_RETENTION_MS.
                val fresh = group
                    .filter { (nowSec - it.dateModifiedSec) * 1000L <= CRASH_RETENTION_MS }
                    .sortedWith(compareByDescending<MsEntry> { it.dateModifiedSec }.thenByDescending { it.name.equals(canonical, ignoreCase = true) })
                val keep = fresh.firstOrNull { isWritableMediaStore(context, it.uri) } ?: fresh.firstOrNull()
                for (e in group) {
                    if (e.uri != keep?.uri) {
                        val r = tryDeleteMediaStore(context, e.uri)
                        if (r > 0) deleted += r
                    }
                }
                continue
            }

            if (group.size > 1) {
                val ranked = group.sortedWith(
                    compareByDescending<MsEntry> { it.dateModifiedSec }
                        .thenByDescending { it.name.equals(canonical, ignoreCase = true) }
                        .thenByDescending { it.sizeBytes }
                )
                val keep = ranked.firstOrNull { isWritableMediaStore(context, it.uri) } ?: ranked.first()
                for (e in group) {
                    if (e.uri != keep.uri) {
                        val r = tryDeleteMediaStore(context, e.uri)
                        if (r > 0) deleted += r
                    }
                }
            }
        }

        // Clean leftover `.tmp` files and duplicates in app-private storage.
        for (dir in appPrivateDirs(context)) {
            val files = try { dir.listFiles() } catch (_: Throwable) { null } ?: continue
            for (f in files) {
                if (!f.isFile) continue
                if (isManagedFile(f.name, ALL_PREFIXES) && f.name.endsWith(".tmp", ignoreCase = true)) {
                    if (try { f.delete() } catch (_: Throwable) { false }) deleted++
                }
            }
        }

        // If the user previously granted SAF access to Documents/Rawstock, clean legacy orphans too.
        val safTree = getPersistedSafTree(context)
        if (safTree != null) {
            val (safDel, _) = cleanViaSafTree(
                context,
                safTree,
                keepFreshCrash = keepFreshCrash,
                purgeAll = false,
                dropProbes = isUpgrade,
                forcePurgeCrashes = forcePurgeCrashes || isUpgrade
            )
            deleted += safDel
        }

        if (currentVersionCode > 0L && lastVc != currentVersionCode) {
            try { prefs.edit().putLong(KEY_LAST_VC, currentVersionCode).apply() } catch (_: Throwable) {}
        }
        return MaintenanceResult(deleted, isUpgrade, inspectDirHealth(context))
    }

    fun buildOpenRawstockTreeIntent(): Intent {
        return Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).apply {
            addFlags(
                Intent.FLAG_GRANT_READ_URI_PERMISSION or
                    Intent.FLAG_GRANT_WRITE_URI_PERMISSION or
                    Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION
            )
            if (Build.VERSION.SDK_INT >= 26) {
                val initUri = DocumentsContract.buildDocumentUri(
                    "com.android.externalstorage.documents",
                    "primary:$DOCS_REL_PATH"
                )
                putExtra(DocumentsContract.EXTRA_INITIAL_URI, initUri)
            }
        }
    }

    fun isValidRawstockTreeUri(treeUri: Uri): Boolean {
        val docId = try { DocumentsContract.getTreeDocumentId(treeUri) } catch (_: Throwable) { return false }
        val norm = docId.trim().trimEnd('/')
        if (norm.equals("primary:", ignoreCase = true) || norm.equals("primary", ignoreCase = true)) {
            return false
        }
        if (norm.equals("primary:Documents", ignoreCase = true)) {
            return false
        }
        return norm.endsWith(":$DOCS_REL_PATH", ignoreCase = true)
    }

    private fun readVersionCodeHint(context: Context, docUri: Uri, name: String): Long {
        if (!name.endsWith(".json", ignoreCase = true)) return -1L
        return try {
            context.contentResolver.openInputStream(docUri)?.use { ins ->
                val buf = ByteArray(4096)
                val n = ins.read(buf)
                if (n <= 0) return@use -1L
                val head = String(buf, 0, n, Charsets.UTF_8)
                VERSION_CODE_REGEX.find(head)?.groupValues?.getOrNull(1)?.toLongOrNull() ?: -1L
            } ?: -1L
        } catch (_: Throwable) {
            -1L
        }
    }

    /**
     * Cleans legacy cross-signature orphans strictly inside a user-granted `Documents/Rawstock`
     * SAF tree. Returns `(deletedCount, renamedCount)`.
     */
    fun cleanViaSafTree(
        context: Context,
        treeUri: Uri,
        keepFreshCrash: Boolean,
        purgeAll: Boolean,
        prefixes: List<String> = ALL_PREFIXES,
        dropProbes: Boolean = false,
        forcePurgeCrashes: Boolean = true
    ): Pair<Int, Int> {
        if (!isValidRawstockTreeUri(treeUri)) return 0 to 0
        val cr = context.contentResolver
        val treeDocId = try { DocumentsContract.getTreeDocumentId(treeUri) } catch (_: Throwable) { return 0 to 0 }
        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, treeDocId)

        data class SafDoc(val docId: String, val uri: Uri, val name: String, val lastModMs: Long, val size: Long)

        val docs = mutableListOf<SafDoc>()
        try {
            val proj = arrayOf(
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_LAST_MODIFIED,
                DocumentsContract.Document.COLUMN_SIZE
            )
            cr.query(childrenUri, proj, null, null, null)?.use { c ->
                val idIdx = c.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val nmIdx = c.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                val modIdx = c.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_LAST_MODIFIED)
                val szIdx = c.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_SIZE)
                while (c.moveToNext()) {
                    val did = c.getString(idIdx) ?: continue
                    val nm = c.getString(nmIdx) ?: continue
                    if (!isManagedFile(nm, prefixes)) continue
                    val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, did)
                    val lm = c.getLong(modIdx).coerceAtLeast(0L)
                    val sz = c.getLong(szIdx).coerceAtLeast(0L)
                    docs.add(SafDoc(did, docUri, nm, lm, sz))
                }
            }
        } catch (_: Throwable) {
            return 0 to 0
        }

        var deleted = 0
        var renamed = 0
        for (prefix in prefixes) {
            val group = docs.filter { it.name.startsWith(prefix, ignoreCase = true) }
            if (group.isEmpty()) continue
            val canonical = canonicalNameForPrefix(prefix)

            val removeAll = purgeAll ||
                (prefix == PREFIX_PROBE && dropProbes) ||
                (prefix in CRASH_PREFIXES && !keepFreshCrash && forcePurgeCrashes)
            if (removeAll) {
                for (d in group) {
                    if (try { DocumentsContract.deleteDocument(cr, d.uri) } catch (_: Throwable) { false }) {
                        deleted++
                    }
                }
                continue
            }

            // Pick surviving file: newest lastModifiedMs, then highest embedded versionCode (handles
            // restored/zip-copied files sharing timestamps), then largest size, then canonical name.
            val keep = if (group.size == 1) {
                group.first()
            } else {
                val vcMap = group.associate { it.docId to readVersionCodeHint(context, it.uri, it.name) }
                group.maxWith(
                    compareBy<SafDoc> { it.lastModMs }
                        .thenBy { vcMap[it.docId] ?: -1L }
                        .thenBy { it.size }
                        .thenBy { if (it.name.equals(canonical, ignoreCase = true)) 1 else 0 }
                )
            }
            for (d in group) {
                if (d.docId != keep.docId) {
                    if (try { DocumentsContract.deleteDocument(cr, d.uri) } catch (_: Throwable) { false }) {
                        deleted++
                    }
                }
            }
            if (!keep.name.equals(canonical, ignoreCase = true)) {
                try {
                    val renamedUri = DocumentsContract.renameDocument(cr, keep.uri, canonical)
                    if (renamedUri != null) renamed++
                } catch (_: Throwable) {}
            }
        }
        return deleted to renamed
    }
}
