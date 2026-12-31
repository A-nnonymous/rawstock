package dev.rawstock.cam

import android.app.Activity
import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.graphics.Typeface
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.util.TypedValue
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Zero-USB crash forensics and cold-boot breadcrumb guard.
 *
 * - Installs a chaining [Thread.UncaughtExceptionHandler] that synchronously persists any Java/Kotlin
 *   crash stack trace + recent boot breadcrumbs to `filesDir/rawstock_last_crash.txt`.
 * - Harvests Android 11–17 [ActivityManager.getHistoricalProcessExitReasons] (`REASON_CRASH`,
 *   `REASON_CRASH_NATIVE`, `REASON_ANR`, `REASON_SIGNALED`), decoding AOSP `tombstone.proto`
 *   binary payloads directly into crashing thread, signal, fault address, cause, abort message,
 *   and full backtrace frames (`rel_pc`, `file_name`, `function_name`, `function_offset`, `build_id`).
 * - Exports the text report (`rawstock_crash_latest.txt`) and raw binary protobuf
 *   (`rawstock_tombstone_latest.pb`) to `Documents/Rawstock/`, and displays an in-app dark dialog
 *   with one-tap clipboard copy.
 */
internal object BootCrashGuard {
    private const val TAG = "RawstockCrashGuard"
    private const val PREFS_NAME = "rawstock_crash_guard"
    private const val KEY_LAST_STAGE = "last_boot_stage"
    private const val KEY_LAST_STAGE_TS = "last_boot_stage_ts"
    private const val KEY_PREV_BOOT_COMPLETE = "boot_completed"
    private const val KEY_JAVA_CRASH_PENDING = "java_crash_pending"
    // Bumped to v2 in v1.5.2 so previously truncated v1.5.0/v1.5.1 protobuf tombstones are re-decoded cleanly.
    private const val KEY_LAST_SEEN_EXIT_TS = "last_seen_exit_ts_v2"
    private const val CRASH_FILE_NAME = "rawstock_last_crash.txt"
    private const val NATIVE_STAGE_FILE_NAME = "rawstock_init_stage.txt"
    private const val EXPORT_TEXT_NAME = "rawstock_crash_latest.txt"
    private const val EXPORT_PB_NAME = "rawstock_tombstone_latest.pb"

    private val handlerInstalled = AtomicBoolean(false)
    @Volatile var harvestedCrashThisBoot: Boolean = false
    @Volatile private var cachedPrevBootEngineCrash: Boolean? = null
    private val breadcrumbLock = Any()
    private val breadcrumbs = ArrayDeque<String>(24)
    private val nonFatalLock = Any()
    private val nonFatalErrors = ArrayDeque<String>(8)

    private fun computePrevBootEngineCrash(appCtx: Context): Boolean {
        return try {
            val prefs = appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val bootComplete = prefs.getBoolean(KEY_PREV_BOOT_COMPLETE, true)
            if (bootComplete) return false
            val stage = prefs.getString(KEY_LAST_STAGE, null) ?: ""
            stage.startsWith("INIT_ENGINE_") || stage.startsWith("F16_SELFTEST_") || stage == "ENGINE_START"
        } catch (_: Throwable) {
            false
        }
    }

    fun installUncaughtHandler(context: Context) {
        val appCtx = context.applicationContext ?: context
        if (cachedPrevBootEngineCrash == null) {
            cachedPrevBootEngineCrash = computePrevBootEngineCrash(appCtx)
        }
        if (!handlerInstalled.compareAndSet(false, true)) return
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            try {
                val report = formatJavaCrash(appCtx, thread.name, throwable)
                writeInternalCrashFile(appCtx, report)
                appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                    .putBoolean(KEY_JAVA_CRASH_PENDING, true)
                    .commit()
            } catch (_: Throwable) {}
            prev?.uncaughtException(thread, throwable)
        }
    }

    fun markBootStart(context: Context, versionLabel: String) {
        val appCtx = context.applicationContext ?: context
        if (cachedPrevBootEngineCrash == null) {
            cachedPrevBootEngineCrash = computePrevBootEngineCrash(appCtx)
        }
        recordBreadcrumb(appCtx, "BOOT_START($versionLabel)", persist = true)
        try {
            appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                .putBoolean(KEY_PREV_BOOT_COMPLETE, false)
                .commit()
        } catch (_: Throwable) {}
    }

    fun markBootComplete(context: Context) {
        val appCtx = context.applicationContext ?: context
        recordBreadcrumb(appCtx, "BOOT_COMPLETE", persist = true)
        try {
            appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                .putBoolean(KEY_PREV_BOOT_COMPLETE, true)
                .apply()
        } catch (_: Throwable) {}
    }

    fun recordBreadcrumb(context: Context, stage: String, persist: Boolean = false) {
        val stamp = SimpleDateFormat("HH:mm:ss.SSS", Locale.US).format(Date())
        val line = "$stamp $stage"
        synchronized(breadcrumbLock) {
            if (breadcrumbs.size >= 24) breadcrumbs.removeFirst()
            breadcrumbs.addLast(line)
        }
        if (persist) {
            try {
                val appCtx = context.applicationContext ?: context
                appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                    .putString(KEY_LAST_STAGE, stage)
                    .putLong(KEY_LAST_STAGE_TS, System.currentTimeMillis())
                    .commit()
            } catch (_: Throwable) {}
        }
    }

    fun recordNonFatal(context: Context, tag: String, t: Throwable) {
        val msg = "$tag: ${t.javaClass.simpleName}: ${t.message ?: ""}"
        Log.e(TAG, msg, t)
        val sw = StringWriter()
        t.printStackTrace(PrintWriter(sw))
        val entry = "$msg\n${sw.toString().take(1500)}"
        synchronized(nonFatalLock) {
            if (nonFatalErrors.size >= 8) nonFatalErrors.removeFirst()
            nonFatalErrors.addLast(entry)
        }
        recordBreadcrumb(context, "NONFATAL:$tag:${t.javaClass.simpleName}", persist = false)
    }

    /**
     * Reads any pending Java crash file AND any unseen Android 11–17 [ApplicationExitInfo]
     * crash/tombstone (including crashes from immediately preceding installs).
     * Returns a formatted diagnostic report string if a new crash was detected, else `null`.
     */
    fun harvestPreviousCrash(context: Context): String? {
        harvestedCrashThisBoot = false
        val appCtx = context.applicationContext ?: context
        val prefs = appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val sections = ArrayList<String>(4)

        val prevStage = prefs.getString(KEY_LAST_STAGE, null)
        val prevStageTs = prefs.getLong(KEY_LAST_STAGE_TS, 0L)
        val prevBootComplete = prefs.getBoolean(KEY_PREV_BOOT_COMPLETE, true)
        val prevNativeStage = readNativeInitStage(appCtx)

        if (prefs.getBoolean(KEY_JAVA_CRASH_PENDING, false)) {
            val f = File(appCtx.filesDir, CRASH_FILE_NAME)
            val txt = try { if (f.exists()) f.readText(Charsets.UTF_8) else null } catch (_: Throwable) { null }
            prefs.edit().putBoolean(KEY_JAVA_CRASH_PENDING, false).apply()
            if (!txt.isNullOrBlank()) {
                sections.add("=== JAVA/KOTLIN UNCAUGHT EXCEPTION ===\n$txt")
            }
        }

        if (Build.VERSION.SDK_INT >= 30) {
            val lastSeenExitTs = prefs.getLong(KEY_LAST_SEEN_EXIT_TS, 0L)
            val exitSection = harvestHistoricalExitReasons(appCtx, lastSeenExitTs)
            if (exitSection != null) {
                val (newestTs, text) = exitSection
                if (newestTs > lastSeenExitTs) {
                    prefs.edit().putLong(KEY_LAST_SEEN_EXIT_TS, newestTs).apply()
                }
                sections.add(text)
            }
        }

        if (sections.isEmpty() && !prevBootComplete && !prevStage.isNullOrBlank()) {
            val whenStr = if (prevStageTs > 0L) formatTs(prevStageTs) else "unknown"
            sections.add(
                "=== INCOMPLETE PREVIOUS BOOT ===\n" +
                    "Last persisted stage: $prevStage (@ $whenStr)\n" +
                    "(Process exited before BOOT_COMPLETE without Java handler)"
            )
        }

        if (sections.isEmpty()) return null

        val appVer = try {
            appCtx.packageManager.getPackageInfo(appCtx.packageName, 0).versionName ?: "unknown"
        } catch (_: Throwable) {
            "unknown"
        }
        val header = buildString {
            append("Rawstock Crash Report (v$appVer decoder)\n")
            append("Device: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE})\n")
            append("Android: ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})\n")
            append("Build: ${Build.FINGERPRINT}\n")
            if (!prevStage.isNullOrBlank()) {
                append("PrevLastStage: $prevStage (${formatTs(prevStageTs)}, bootComplete=$prevBootComplete)\n")
            }
            if (!prevNativeStage.isNullOrBlank()) {
                append("PrevNativeInitStage: $prevNativeStage\n")
            }
            append("HarvestedAt: ${formatTs(System.currentTimeMillis())}\n")
        }
        val full = (listOf(header) + sections).joinToString("\n\n")
        harvestedCrashThisBoot = true
        exportFileToDocuments(appCtx, EXPORT_TEXT_NAME, "text/plain", full.toByteArray(Charsets.UTF_8))
        return full
    }

    private fun readNativeInitStage(context: Context): String? {
        return try {
            val f = File(context.cacheDir, NATIVE_STAGE_FILE_NAME)
            if (f.exists()) f.readText(Charsets.UTF_8).trim().ifEmpty { null } else null
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Returns true if the previous launch died inside Rust/Vulkan engine initialization or FP16 self-test
     * (so Camera2 `VendorKeyTrialController` does NOT falsely blame LOFIC/ISZ vendor keys for a Vulkan crash).
     * Latched synchronously before `markBootStart` can overwrite `KEY_LAST_STAGE`.
     */
    fun wasLastBootEngineCrash(context: Context): Boolean {
        cachedPrevBootEngineCrash?.let { return it }
        val appCtx = context.applicationContext ?: context
        return computePrevBootEngineCrash(appCtx).also { cachedPrevBootEngineCrash = it }
    }

    fun showCrashReportDialog(activity: Activity, report: String) {
        if (activity.isDestroyed || activity.isFinishing) return
        val preview = if (report.length > 12000) {
            report.take(12000) + "\n…（完整内容已复制或保存到 Documents/Rawstock/$EXPORT_TEXT_NAME）"
        } else {
            report
        }
        val tv = TextView(activity).apply {
            text = preview
            setTextColor(CameraTheme.INK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            typeface = Typeface.MONOSPACE
            setTextIsSelectable(true)
            setPadding(CameraTheme.dp(activity, 14), CameraTheme.dp(activity, 10), CameraTheme.dp(activity, 14), CameraTheme.dp(activity, 10))
        }
        val scroll = ScrollView(activity).apply {
            addView(tv)
        }
        try {
            CameraViews.darkDialog(activity)
                .setTitle("检测到上次闪退日志")
                .setView(scroll)
                .setPositiveButton("复制完整日志") { _, _ ->
                    try {
                        val cm = activity.getSystemService(ClipboardManager::class.java)
                        cm?.setPrimaryClip(ClipData.newPlainText("Rawstock Crash Log", report))
                        Toast.makeText(activity, "已复制崩溃日志，可直接粘贴发送", Toast.LENGTH_LONG).show()
                    } catch (_: Throwable) {
                        Toast.makeText(activity, "复制失败，可在 Documents/Rawstock/ 查看", Toast.LENGTH_LONG).show()
                    }
                }
                .setNegativeButton("关闭", null)
                .show()
        } catch (_: Throwable) {}
    }

    private fun harvestHistoricalExitReasons(context: Context, lastSeenTs: Long): Pair<Long, String>? {
        if (Build.VERSION.SDK_INT < 30) return null
        val am = context.getSystemService(ActivityManager::class.java) ?: return null
        val list = try {
            am.getHistoricalProcessExitReasons(context.packageName, 0, 8)
        } catch (t: Throwable) {
            Log.w(TAG, "getHistoricalProcessExitReasons failed: ${t.message}")
            return null
        }
        if (list.isEmpty()) return null

        val interesting = list.filter { info ->
            info.timestamp > lastSeenTs && info.reason in setOf(
                ApplicationExitInfo.REASON_CRASH,
                ApplicationExitInfo.REASON_CRASH_NATIVE,
                ApplicationExitInfo.REASON_ANR,
                ApplicationExitInfo.REASON_SIGNALED,
                ApplicationExitInfo.REASON_LOW_MEMORY
            )
        }
        if (interesting.isEmpty()) return null

        val newestTs = interesting.maxOf { it.timestamp }
        val sb = StringBuilder("=== ANDROID APPLICATION EXIT REASONS ===\n")
        var exportedRawPb = false
        // Prefer the newest native crash first (paired JAVA_CRASH+NATIVE_CRASH on Android 17 often have status=0 on JAVA_CRASH).
        val ordered = interesting.sortedWith(
            compareByDescending<ApplicationExitInfo> { it.reason == ApplicationExitInfo.REASON_CRASH_NATIVE }
                .thenByDescending { it.timestamp }
        )
        for ((idx, info) in ordered.take(2).withIndex()) {
            sb.append("#${idx + 1} time=${formatTs(info.timestamp)} pid=${info.pid} proc=${info.processName}\n")
            sb.append("reason=${exitReasonName(info.reason)} (${info.reason}) status=${info.status} (${signalName(info.status)})\n")
            if (!info.description.isNullOrBlank()) {
                sb.append("description=${info.description}\n")
            }
            sb.append("pssKb=${info.pss} rssKb=${info.rss}\n")
            val (traceText, rawBytes) = readExitTraceSummary(info)
            if (!exportedRawPb && rawBytes != null && info.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) {
                exportedRawPb = true
                exportFileToDocuments(context, EXPORT_PB_NAME, "application/octet-stream", rawBytes)
            }
            if (!traceText.isNullOrBlank()) {
                sb.append("--- trace/tombstone ---\n")
                sb.append(traceText)
                sb.append("\n")
            }
        }
        return newestTs to sb.toString()
    }

    private fun readExitTraceSummary(info: ApplicationExitInfo): Pair<String?, ByteArray?> {
        if (Build.VERSION.SDK_INT < 30) return null to null
        val raw = try {
            info.traceInputStream?.use { ins ->
                val out = ByteArrayOutputStream()
                val buf = ByteArray(16384)
                var total = 0
                val maxBytes = 1024 * 1024
                while (total < maxBytes) {
                    val n = ins.read(buf, 0, minOf(buf.size, maxBytes - total))
                    if (n <= 0) break
                    out.write(buf, 0, n)
                    total += n
                }
                out.toByteArray()
            }
        } catch (_: Throwable) {
            null
        } ?: return null to null
        if (raw.isEmpty()) return null to null

        if (info.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) {
            // Android 12–17 native tombstones are binary `tombstone.proto` protobufs whose header strings
            // make naive printable-ratio heuristics false-positive; only treat as plain text on classic headers.
            val head = String(raw, 0, minOf(raw.size, 128), Charsets.ISO_8859_1)
            if (head.startsWith("*** ") || head.contains("Build fingerprint: '")) {
                return String(raw, 0, minOf(raw.size, 10000), Charsets.UTF_8) to null
            }
            return decodeTombstoneProtobufSummary(raw) to raw
        }
        if (looksLikePlainText(raw)) {
            return String(raw, 0, minOf(raw.size, 8000), Charsets.UTF_8) to null
        }
        return decodeTombstoneProtobufSummary(raw) to raw
    }

    private fun looksLikePlainText(data: ByteArray): Boolean {
        val sample = minOf(data.size, 256)
        if (sample == 0) return false
        var printable = 0
        for (i in 0 until sample) {
            val b = data[i].toInt() and 0xFF
            if (b == 0) return false
            if (b == 9 || b == 10 || b == 13 || b in 32..126) printable++
        }
        return printable >= (sample * 90) / 100
    }

    private data class ParsedThread(
        val id: Long,
        val name: String,
        val frames: List<String>
    )

    /**
     * Schema-exact wire parser for AOSP `system/core/debuggerd/proto/tombstone.proto` (Android 12–17).
     * Extracts signal, fault address, cause, abort message, crashing thread (`Tombstone.tid`), and
     * full `BacktraceFrame`s without external protobuf dependencies.
     */
    private fun decodeTombstoneProtobufSummary(data: ByteArray): String {
        fun readVarint(buf: ByteArray, start: Int, limit: Int): Pair<Long, Int>? {
            var pos = start
            var shift = 0
            var result = 0L
            while (pos < limit && shift < 64) {
                val b = buf[pos++].toInt() and 0xFF
                result = result or ((b and 0x7F).toLong() shl shift)
                if ((b and 0x80) == 0) return result to pos
                shift += 7
            }
            return null
        }

        fun skipField(buf: ByteArray, pos0: Int, limit: Int, wireType: Int): Int {
            return when (wireType) {
                0 -> readVarint(buf, pos0, limit)?.second ?: limit
                1 -> minOf(pos0 + 8, limit)
                2 -> {
                    val lp = readVarint(buf, pos0, limit) ?: return limit
                    val len = lp.first.toInt()
                    if (len < 0 || lp.second + len > limit) limit else lp.second + len
                }
                5 -> minOf(pos0 + 4, limit)
                else -> limit
            }
        }

        fun readCleanString(buf: ByteArray, start: Int, len: Int): String {
            if (len <= 0 || start + len > buf.size) return ""
            return String(buf, start, len, Charsets.UTF_8).replace('\u0000', ' ').trim()
        }

        fun parseBacktraceFrame(buf: ByteArray, start: Int, end: Int): String? {
            var pos = start
            var relPc = -1L
            var funcOff = -1L
            var funcName = ""
            var fileName = ""
            var buildId = ""
            while (pos < end) {
                val tp = readVarint(buf, pos, end) ?: break
                pos = tp.second
                val fieldNum = (tp.first ushr 3).toInt()
                val wireType = (tp.first and 7L).toInt()
                when {
                    wireType == 0 && fieldNum == 1 -> {
                        val v = readVarint(buf, pos, end) ?: break
                        relPc = v.first; pos = v.second
                    }
                    wireType == 0 && fieldNum == 5 -> {
                        val v = readVarint(buf, pos, end) ?: break
                        funcOff = v.first; pos = v.second
                    }
                    wireType == 2 && (fieldNum == 4 || fieldNum == 6 || fieldNum == 8) -> {
                        val lp = readVarint(buf, pos, end) ?: break
                        val len = lp.first.toInt(); pos = lp.second
                        if (len < 0 || pos + len > end) break
                        val s = readCleanString(buf, pos, len)
                        when (fieldNum) {
                            4 -> funcName = s
                            6 -> fileName = s
                            8 -> buildId = s
                        }
                        pos += len
                    }
                    else -> pos = skipField(buf, pos, end, wireType)
                }
            }
            if (relPc < 0L && fileName.isEmpty() && funcName.isEmpty()) return null
            val pcHex = if (relPc >= 0L) java.lang.Long.toHexString(relPc).padStart(16, '0') else "?"
            val shortFile = if (fileName.isNotEmpty()) fileName else "<unknown>"
            val fnPart = if (funcName.isNotEmpty()) {
                val off = if (funcOff >= 0L) "+$funcOff" else ""
                " ($funcName$off)"
            } else ""
            val bidPart = if (buildId.isNotEmpty()) " [BuildId:${buildId.take(12)}]" else ""
            return "pc $pcHex  $shortFile$fnPart$bidPart"
        }

        fun parseThread(buf: ByteArray, start: Int, end: Int): ParsedThread {
            var pos = start
            var tid = -1L
            var name = ""
            val frames = ArrayList<String>(48)
            while (pos < end) {
                val tp = readVarint(buf, pos, end) ?: break
                pos = tp.second
                val fieldNum = (tp.first ushr 3).toInt()
                val wireType = (tp.first and 7L).toInt()
                when {
                    wireType == 0 && fieldNum == 1 -> {
                        val v = readVarint(buf, pos, end) ?: break
                        tid = v.first; pos = v.second
                    }
                    wireType == 2 && fieldNum == 2 -> {
                        val lp = readVarint(buf, pos, end) ?: break
                        val len = lp.first.toInt(); pos = lp.second
                        if (len < 0 || pos + len > end) break
                        name = readCleanString(buf, pos, len)
                        pos += len
                    }
                    wireType == 2 && fieldNum == 4 -> {
                        val lp = readVarint(buf, pos, end) ?: break
                        val len = lp.first.toInt(); pos = lp.second
                        if (len < 0 || pos + len > end) break
                        if (frames.size < 48) {
                            parseBacktraceFrame(buf, pos, pos + len)?.let { frames.add(it) }
                        }
                        pos += len
                    }
                    else -> pos = skipField(buf, pos, end, wireType)
                }
            }
            return ParsedThread(tid, name, frames)
        }

        var timestamp = ""
        var pid = -1L
        var crashingTid = -1L
        var sigNum = -1L
        var sigName = ""
        var sigCodeName = ""
        var hasFaultAddr = false
        var faultAddr = 0L
        var abortMsg = ""
        val causes = ArrayList<String>(4)
        var crashingThread: ParsedThread? = null
        val extraThreads = ArrayList<ParsedThread>(4)
        var totalThreadsParsed = 0

        var pos = 0
        val end = data.size
        try {
            while (pos < end) {
                val tp = readVarint(data, pos, end) ?: break
                pos = tp.second
                val fieldNum = (tp.first ushr 3).toInt()
                val wireType = (tp.first and 7L).toInt()
                when {
                    wireType == 0 && fieldNum == 5 -> {
                        val v = readVarint(data, pos, end) ?: break
                        pid = v.first; pos = v.second
                    }
                    wireType == 0 && fieldNum == 6 -> {
                        val v = readVarint(data, pos, end) ?: break
                        crashingTid = v.first; pos = v.second
                    }
                    wireType == 2 && fieldNum == 4 -> {
                        val lp = readVarint(data, pos, end) ?: break
                        val len = lp.first.toInt(); pos = lp.second
                        if (len < 0 || pos + len > end) break
                        timestamp = readCleanString(data, pos, len)
                        pos += len
                    }
                    wireType == 2 && fieldNum == 10 -> { // Signal
                        val lp = readVarint(data, pos, end) ?: break
                        val len = lp.first.toInt(); pos = lp.second
                        if (len < 0 || pos + len > end) break
                        var sp = pos
                        val se = pos + len
                        while (sp < se) {
                            val stp = readVarint(data, sp, se) ?: break
                            sp = stp.second
                            val sf = (stp.first ushr 3).toInt()
                            val sw = (stp.first and 7L).toInt()
                            when {
                                sw == 0 && sf == 1 -> { val v = readVarint(data, sp, se) ?: break; sigNum = v.first; sp = v.second }
                                sw == 2 && sf == 2 -> { val sl = readVarint(data, sp, se) ?: break; val n = sl.first.toInt(); sp = sl.second; if (n < 0 || sp + n > se) break; sigName = readCleanString(data, sp, n); sp += n }
                                sw == 2 && sf == 4 -> { val sl = readVarint(data, sp, se) ?: break; val n = sl.first.toInt(); sp = sl.second; if (n < 0 || sp + n > se) break; sigCodeName = readCleanString(data, sp, n); sp += n }
                                sw == 0 && sf == 8 -> { val v = readVarint(data, sp, se) ?: break; hasFaultAddr = v.first != 0L; sp = v.second }
                                sw == 0 && sf == 9 -> { val v = readVarint(data, sp, se) ?: break; faultAddr = v.first; sp = v.second }
                                else -> sp = skipField(data, sp, se, sw)
                            }
                        }
                        pos = se
                    }
                    wireType == 2 && fieldNum == 14 -> { // abort_message
                        val lp = readVarint(data, pos, end) ?: break
                        val len = lp.first.toInt(); pos = lp.second
                        if (len < 0 || pos + len > end) break
                        abortMsg = readCleanString(data, pos, len)
                        pos += len
                    }
                    wireType == 2 && fieldNum == 15 -> { // Cause
                        val lp = readVarint(data, pos, end) ?: break
                        val len = lp.first.toInt(); pos = lp.second
                        if (len < 0 || pos + len > end) break
                        var cp = pos
                        val ce = pos + len
                        while (cp < ce) {
                            val ctp = readVarint(data, cp, ce) ?: break
                            cp = ctp.second
                            val cf = (ctp.first ushr 3).toInt()
                            val cw = (ctp.first and 7L).toInt()
                            if (cw == 2 && cf == 1) {
                                val cl = readVarint(data, cp, ce) ?: break
                                val n = cl.first.toInt(); cp = cl.second
                                if (n < 0 || cp + n > ce) break
                                val cs = readCleanString(data, cp, n)
                                if (cs.isNotEmpty() && causes.size < 4) causes.add(cs)
                                cp += n
                            } else {
                                cp = skipField(data, cp, ce, cw)
                            }
                        }
                        pos = ce
                    }
                    wireType == 2 && fieldNum == 16 -> { // map<uint32, Thread> entry
                        val lp = readVarint(data, pos, end) ?: break
                        val len = lp.first.toInt(); pos = lp.second
                        if (len < 0 || pos + len > end) break
                        var mp = pos
                        val me = pos + len
                        var entryKey = -1L
                        var parsed: ParsedThread? = null
                        while (mp < me) {
                            val mtp = readVarint(data, mp, me) ?: break
                            mp = mtp.second
                            val mf = (mtp.first ushr 3).toInt()
                            val mw = (mtp.first and 7L).toInt()
                            when {
                                mw == 0 && mf == 1 -> {
                                    val v = readVarint(data, mp, me) ?: break
                                    entryKey = v.first; mp = v.second
                                }
                                mw == 2 && mf == 2 -> {
                                    val tl = readVarint(data, mp, me) ?: break
                                    val n = tl.first.toInt(); mp = tl.second
                                    if (n < 0 || mp + n > me) break
                                    val th = parseThread(data, mp, mp + n)
                                    parsed = if (th.id < 0L && entryKey >= 0L) th.copy(id = entryKey) else th
                                    mp += n
                                }
                                else -> mp = skipField(data, mp, me, mw)
                            }
                        }
                        if (parsed != null) {
                            totalThreadsParsed++
                            val effTid = if (parsed.id >= 0L) parsed.id else entryKey
                            if (crashingTid >= 0L && effTid == crashingTid) {
                                crashingThread = parsed
                            } else if (
                                extraThreads.size < 3 &&
                                (parsed.name.contains("rawstock-engine", true) ||
                                    parsed.name.contains("rawstock-gl", true) ||
                                    parsed.frames.any {
                                        it.contains("librawstock") ||
                                            it.contains("vulkan") ||
                                            it.contains("adreno") ||
                                            it.contains("mali") ||
                                            it.contains("powervr") ||
                                            it.contains("xclipse") ||
                                            it.contains("qgl")
                                    })
                            ) {
                                extraThreads.add(parsed)
                            }
                        }
                        pos = me
                    }
                    else -> pos = skipField(data, pos, end, wireType)
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "tombstone protobuf parse partial: ${t.message}")
        }

        return buildString {
            append("[protobuf tombstone ${data.size} bytes, threadsParsed=$totalThreadsParsed]\n")
            if (timestamp.isNotEmpty()) append("Timestamp: $timestamp\n")
            if (pid >= 0L || crashingTid >= 0L) append("pid=$pid crashingTid=$crashingTid\n")
            if (sigName.isNotEmpty() || sigNum >= 0L) {
                val fa = if (hasFaultAddr) " fault_addr=0x${java.lang.Long.toHexString(faultAddr)}" else ""
                append("Signal: $sigName ($sigNum) code=$sigCodeName$fa\n")
            }
            if (causes.isNotEmpty()) append("Cause: ${causes.joinToString("; ")}\n")
            if (abortMsg.isNotEmpty()) append("Abort: $abortMsg\n")
            val ct = crashingThread
            if (ct != null) {
                append("\nCrashing Thread: tid=${ct.id} name=\"${ct.name}\" (${ct.frames.size} frames)\n")
                for ((i, f) in ct.frames.withIndex()) {
                    append(String.format(Locale.US, "  #%02d %s\n", i, f))
                }
            } else {
                append("\n(Crashing thread tid=$crashingTid not found in first ${data.size} bytes)\n")
            }
            for (et in extraThreads) {
                if (ct != null && et.id == ct.id) continue
                append("\nRelated Thread: tid=${et.id} name=\"${et.name}\" (${et.frames.size} frames)\n")
                for ((i, f) in et.frames.take(16).withIndex()) {
                    append(String.format(Locale.US, "  #%02d %s\n", i, f))
                }
            }
        }
    }

    private fun formatJavaCrash(context: Context, threadName: String, t: Throwable): String {
        val sw = StringWriter()
        t.printStackTrace(PrintWriter(sw))
        val crumbs = synchronized(breadcrumbLock) { breadcrumbs.toList() }
        val nonFatals = synchronized(nonFatalLock) { nonFatalErrors.toList() }
        return buildString {
            append("Time: ${formatTs(System.currentTimeMillis())}\n")
            append("Thread: $threadName\n")
            append("Exception: ${t.javaClass.name}: ${t.message}\n\n")
            append(sw.toString())
            if (crumbs.isNotEmpty()) {
                append("\n--- Boot Breadcrumbs ---\n")
                for (c in crumbs) append(c).append('\n')
            }
            if (nonFatals.isNotEmpty()) {
                append("\n--- Recent Non-Fatals ---\n")
                for (nf in nonFatals) append(nf).append("\n---\n")
            }
        }
    }

    private fun writeInternalCrashFile(context: Context, text: String) {
        val f = File(context.filesDir, CRASH_FILE_NAME)
        val tmp = File(context.filesDir, "$CRASH_FILE_NAME.tmp")
        FileOutputStream(tmp).use { fos ->
            fos.write(text.toByteArray(Charsets.UTF_8))
            fos.flush()
            try { fos.fd.sync() } catch (_: Throwable) {}
        }
        if (!tmp.renameTo(f)) {
            f.writeText(text, Charsets.UTF_8)
            tmp.delete()
        }
    }

    private fun exportFileToDocuments(context: Context, name: String, mime: String, bytes: ByteArray) {
        val prefix = if (name.endsWith(".pb", ignoreCase = true)) {
            ProfileDirMaintainer.PREFIX_TOMBSTONE
        } else {
            ProfileDirMaintainer.PREFIX_CRASH
        }
        ProfileDirMaintainer.writeCanonicalFile(context, prefix, name, mime, bytes)
    }

    private fun formatTs(ms: Long): String =
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(Date(ms))

    private fun exitReasonName(reason: Int): String = when (reason) {
        ApplicationExitInfo.REASON_CRASH -> "JAVA_CRASH"
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "NATIVE_CRASH"
        ApplicationExitInfo.REASON_ANR -> "ANR"
        ApplicationExitInfo.REASON_SIGNALED -> "SIGNALED"
        ApplicationExitInfo.REASON_LOW_MEMORY -> "LOW_MEMORY"
        else -> "OTHER($reason)"
    }

    private fun signalName(status: Int): String = when (status) {
        4 -> "SIGILL"
        6 -> "SIGABRT"
        7 -> "SIGBUS"
        8 -> "SIGFPE"
        9 -> "SIGKILL"
        11 -> "SIGSEGV"
        else -> "status=$status"
    }
}
