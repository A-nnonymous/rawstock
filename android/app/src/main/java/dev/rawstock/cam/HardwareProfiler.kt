package dev.rawstock.cam

import android.app.ActivityManager
import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.Environment
import android.os.PowerManager
import android.os.SystemClock
import android.provider.MediaStore
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileNotFoundException
import java.io.FileOutputStream
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs

/**
 * Toggleable End-to-End Camera Performance, Power & SoC Telemetry Profiler.
 *
 * Strictly zero-overhead when `mode == MODE_OFF`:
 * - Zero `/sys` or `/proc` reads
 * - Zero ring-buffer writes, threads, or UI redraws
 * - All disk I/O runs asynchronously on a lazy single-thread daemon executor with atomic rename
 * - Gracefully handles SELinux denials on non-rooted HyperOS/Android devices (reports exact status honestly).
 */
class HardwareProfiler(private val context: Context) {
    companion object {
        const val MODE_OFF = 0
        const val MODE_COLLECT = 1
        const val MODE_OVERLAY = 2
        private const val MAX_TRACES = 50
        private val WS_REGEX = Regex("\\s+")
        private val INTERESTING_THERMAL_REGEX = Regex("(?i)cpu|gpu|soc|skin|batt|cam|nsp|ddr|therm|quiet|xo|shell")

        fun modeBadge(mode: Int): String = when (mode) {
            MODE_COLLECT -> "后台采集"
            MODE_OVERLAY -> "采集+悬浮窗"
            else -> "关闭"
        }

        /**
         * Deletes app-owned diagnostic JSON exports (and leftover `*.json.tmp` files) matching
         * any of `prefixes` across MediaStore `Documents/Rawstock`, `getExternalFilesDir(null)`,
         * and `filesDir`. Only keeps `keepUri`/`keepFile` when specified.
         */
        fun purgeJsonArtifacts(
            context: Context,
            prefixes: List<String>,
            keepUri: Uri? = null,
            keepFile: File? = null
        ): Int = ProfileDirMaintainer.purgeArtifacts(context, prefixes, keepUri, keepFile).first

        /**
         * Replaces all prior exports sharing `prefix` with a single canonical artifact in
         * `Documents/Rawstock` via in-place overwrite.
         */
        internal fun writeLatestJsonExportDetailed(
            context: Context,
            prefix: String,
            report: JSONObject
        ): ProfileDirMaintainer.WriteResult {
            val name = ProfileDirMaintainer.canonicalNameForPrefix(prefix)
            val bytes = report.toString().toByteArray(Charsets.UTF_8)
            return ProfileDirMaintainer.writeCanonicalFile(context, prefix, name, "application/json", bytes)
        }

        fun writeLatestJsonExport(context: Context, prefix: String, report: JSONObject): Pair<String, Int> {
            val res = writeLatestJsonExportDetailed(context, prefix, report)
            return res.displayPath to res.purgedCount
        }
    }

    @Volatile
    var mode: Int = MODE_OFF
        private set

    private val lock = Any()
    private val clearGen = AtomicInteger(0)
    private val tracesFile by lazy { File(context.filesDir, "profiler_traces_v20.json") }
    private val traces = mutableListOf<JSONObject>()
    @Volatile
    private var loaded = false

    val sessionId: String = SimpleDateFormat("yyyyMMdd'T'HHmmss'Z'", Locale.US).apply {
        timeZone = TimeZone.getTimeZone("UTC")
    }.format(Date()) + "-" + java.util.UUID.randomUUID().toString().take(8)

    val appVersionName: String by lazy {
        try {
            @Suppress("DEPRECATION")
            context.packageManager.getPackageInfo(context.packageName, 0).versionName ?: "unknown"
        } catch (_: Throwable) { "unknown" }
    }

    val appVersionCode: Long by lazy {
        try {
            val pi = context.packageManager.getPackageInfo(context.packageName, 0)
            if (Build.VERSION.SDK_INT >= 28) pi.longVersionCode else @Suppress("DEPRECATION") pi.versionCode.toLong()
        } catch (_: Throwable) { -1L }
    }

    fun tagShotTrace(trace: JSONObject) {
        trace.put("sessionId", sessionId)
        trace.put("versionName", appVersionName)
        trace.put("versionCode", appVersionCode)
    }

    @Volatile
    private var efficiencyAffinityStatus = "not_started"
    @Volatile
    private var latestIdleBaseline: JSONObject? = null
    @Volatile
    var idleBaselineStatus: String = "pending_quiet"
        private set
    private val idleWindowGen = AtomicInteger(0)
    private var idleSeedWindowGen = -1
    private var idleSeedClearGen = -1
    private var idleSeedTicks = -1L
    private var idleSeedElapsedMs = -1L
    private var idleSeedThreadTicks: Map<Int, Pair<String, Long>> = emptyMap()

    @Volatile
    private var diskExecCreated = false
    private val diskExec: ExecutorService by lazy {
        diskExecCreated = true
        java.util.concurrent.ThreadPoolExecutor(
            1, 1, 6L, java.util.concurrent.TimeUnit.SECONDS,
            java.util.concurrent.LinkedBlockingQueue()
        ) { r ->
            Thread({
                try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND) } catch (_: Throwable) {}
                efficiencyAffinityStatus = try {
                    NativeBridge.pinCurrentThreadToEfficiencyCluster()
                } catch (t: Throwable) {
                    "err:${t.javaClass.simpleName}"
                }
                r.run()
            }, "rawstock-prof-io").apply { isDaemon = true }
        }.apply { allowCoreThreadTimeOut(true) }
    }

    private val deniedPaths = ConcurrentHashMap.newKeySet<String>()
    @Volatile
    private var cachedCpuPolicyBases: List<Pair<String, String>>? = null // (cpusLabel, cpufreqDir)
    @Volatile
    private var thermalDirDenied = false

    private val clkTck: Long by lazy {
        try {
            Os.sysconf(OsConstants._SC_CLK_TCK).takeIf { it > 0L } ?: 100L
        } catch (_: Throwable) {
            100L
        }
    }

    private val powerManager = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
    private val batteryManager = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
    private val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager

    private val prevProcByCaller = HashMap<String, Pair<Long, Long>>()
    @Volatile
    var lastShotSummary: JSONObject? = null
        private set

    fun getClearGen(): Int = clearGen.get()

    fun setMode(nextMode: Int) {
        val clamped = nextMode.coerceIn(MODE_OFF, MODE_OVERLAY)
        val prev = mode
        mode = clamped
        if (clamped == MODE_OFF) {
            synchronized(lock) {
                prevProcByCaller.clear()
            }
        } else if (!loaded && prev == MODE_OFF) {
            // Never block UI thread on disk I/O
            submitDisk { ensureLoadedOnWorker() }
        }
    }

    fun isCollecting(): Boolean = mode != MODE_OFF

    fun shutdown() {
        if (diskExecCreated) {
            try { diskExec.shutdown() } catch (_: Throwable) {}
        }
    }

    private fun submitDisk(task: () -> Unit) {
        try {
            if (!diskExecCreated || !diskExec.isShutdown) {
                diskExec.execute(task)
            }
        } catch (_: RejectedExecutionException) {}
    }

    private fun ensureLoadedOnWorker() {
        if (loaded) return
        val genAtStart = clearGen.get()
        val parsed = mutableListOf<JSONObject>()
        var fileReadOk = true
        try {
            if (tracesFile.exists()) {
                val arr = JSONArray(tracesFile.readText())
                for (i in 0 until arr.length()) {
                    arr.optJSONObject(i)?.let { parsed.add(it) }
                }
            }
        } catch (_: Throwable) {
            fileReadOk = false
        }
        synchronized(lock) {
            if (loaded || clearGen.get() != genAtStart) return
            loaded = true
            if (fileReadOk && parsed.isNotEmpty()) {
                // Keep any newly recorded traces after any historical entries
                val merged = (parsed + traces).takeLast(MAX_TRACES)
                traces.clear()
                traces.addAll(merged)
                lastShotSummary = traces.lastOrNull()?.let { JSONObject(it.toString()) }
            }
        }
    }

    private fun writeTracesAtomicLocked(snapshotJson: String) {
        val tmp = File(tracesFile.parentFile, "${tracesFile.name}.tmp")
        try {
            FileOutputStream(tmp).use { fos ->
                fos.write(snapshotJson.toByteArray(Charsets.UTF_8))
                fos.flush()
                try { fos.fd.sync() } catch (_: Throwable) {}
            }
            if (!tmp.renameTo(tracesFile)) {
                tracesFile.delete()
                if (!tmp.renameTo(tracesFile)) {
                    tracesFile.writeText(snapshotJson)
                    tmp.delete()
                }
            }
        } catch (_: Throwable) {
            try { tmp.delete() } catch (_: Throwable) {}
        }
    }

    fun clearTraces() {
        clearGen.incrementAndGet()
        idleWindowGen.incrementAndGet()
        latestIdleBaseline = null
        idleBaselineStatus = "pending_quiet"
        synchronized(lock) {
            loaded = true
            traces.clear()
            lastShotSummary = null
            prevProcByCaller.clear()
            idleSeedWindowGen = -1
            idleSeedClearGen = -1
            idleSeedTicks = -1L
            idleSeedElapsedMs = -1L
            idleSeedThreadTicks = emptyMap()
        }
        submitDisk {
            try {
                if (tracesFile.exists()) tracesFile.delete()
                val tmp = File(tracesFile.parentFile, "${tracesFile.name}.tmp")
                if (tmp.exists()) tmp.delete()
            } catch (_: Throwable) {}
            purgeJsonArtifacts(context, ProfileDirMaintainer.ALL_PREFIXES)
        }
    }

    /**
     * Retains all traces from the current `appVersionCode` plus at most the newest
     * `maxPriorVersionTraces` traces from older builds so upgrade reports stay lean.
     */
    fun trimOldVersionTraces(maxPriorVersionTraces: Int = 10) {
        val gen = clearGen.get()
        submitDisk {
            if (clearGen.get() != gen) return@submitDisk
            ensureLoadedOnWorker()
            val payloadToPersist: String? = synchronized(lock) {
                if (clearGen.get() != gen) return@submitDisk
                val keepCap = maxPriorVersionTraces.coerceAtLeast(0)
                val prior = traces.filter { it.optLong("versionCode", -1L) != appVersionCode }
                if (prior.size <= keepCap) return@synchronized null
                val keepPriorSet = prior.takeLast(keepCap).toSet()
                val trimmed = traces.filter {
                    it.optLong("versionCode", -1L) == appVersionCode || keepPriorSet.contains(it)
                }
                traces.clear()
                traces.addAll(trimmed.takeLast(MAX_TRACES))
                val arr = JSONArray()
                for (t in traces) arr.put(t)
                arr.toString()
            }
            if (payloadToPersist != null && clearGen.get() == gen) {
                writeTracesAtomicLocked(payloadToPersist)
            }
        }
    }

    fun traceCount(): Int = synchronized(lock) { traces.size }

    fun recordShotTrace(trace: JSONObject) {
        if (mode == MODE_OFF) return
        val gen = clearGen.get()
        // Deep-clone on insert so subsequent mutations never tear JSON exports
        val frozen = try { JSONObject(trace.toString()) } catch (_: Throwable) { return }
        val needsLoad: Boolean
        val payloadToPersist: String?
        synchronized(lock) {
            if (mode == MODE_OFF || clearGen.get() != gen) return
            traces.add(frozen)
            while (traces.size > MAX_TRACES) traces.removeAt(0)
            lastShotSummary = frozen
            needsLoad = !loaded
            payloadToPersist = if (loaded) {
                val arr = JSONArray()
                for (t in traces) arr.put(t)
                arr.toString()
            } else null
        }
        submitDisk {
            if (clearGen.get() != gen) return@submitDisk
            if (needsLoad) {
                ensureLoadedOnWorker()
                val snap = synchronized(lock) {
                    if (clearGen.get() != gen) return@submitDisk
                    val arr = JSONArray()
                    for (t in traces) arr.put(t)
                    arr.toString()
                }
                writeTracesAtomicLocked(snap)
            } else if (payloadToPersist != null) {
                writeTracesAtomicLocked(payloadToPersist)
            }
        }
    }

    private fun isPermissionDenied(t: Throwable): Boolean {
        if (t is SecurityException) return true
        val cause = t.cause
        if (t is ErrnoException && (t.errno == OsConstants.EACCES || t.errno == OsConstants.EPERM)) return true
        if (cause is ErrnoException && (cause.errno == OsConstants.EACCES || cause.errno == OsConstants.EPERM)) return true
        val msg = t.message ?: ""
        return msg.contains("Permission denied", ignoreCase = true) ||
            msg.contains("EACCES", ignoreCase = true) ||
            msg.contains("EPERM", ignoreCase = true)
    }

    private fun readSysText(path: String): String? {
        if (deniedPaths.contains(path)) return "SELINUX_DENIED"
        return try {
            File(path).readText().trim().takeIf { it.isNotEmpty() }
        } catch (e: FileNotFoundException) {
            if (isPermissionDenied(e)) {
                deniedPaths.add(path)
                "SELINUX_DENIED"
            } else {
                null
            }
        } catch (e: SecurityException) {
            deniedPaths.add(path)
            "SELINUX_DENIED"
        } catch (e: IOException) {
            if (isPermissionDenied(e)) {
                deniedPaths.add(path)
                "SELINUX_DENIED"
            } else {
                "UNREADABLE"
            }
        } catch (_: Throwable) {
            "UNREADABLE"
        }
    }

    private fun isBadSysVal(v: String?): Boolean = v == null || v == "SELINUX_DENIED" || v == "UNREADABLE"

    private fun readProcSelfStatTicks(): Long {
        val line = readSysText("/proc/self/stat") ?: return -1L
        if (isBadSysVal(line)) return -1L
        val closeParen = line.lastIndexOf(')')
        if (closeParen < 0 || closeParen + 2 >= line.length) return -1L
        val parts = line.substring(closeParen + 2).trim().split(WS_REGEX)
        if (parts.size < 13) return -1L
        val utime = parts[11].toLongOrNull() ?: return -1L
        val stime = parts[12].toLongOrNull() ?: return -1L
        return utime + stime
    }

    private fun readProcStatus(): JSONObject {
        val o = JSONObject()
        val txt = readSysText("/proc/self/status") ?: return o
        if (txt == "SELINUX_DENIED" || txt == "UNREADABLE") {
            o.put("error", txt)
            return o
        }
        for (line in txt.lineSequence()) {
            when {
                line.startsWith("VmRSS:") -> o.put("vmRssKb", line.substringAfter(':').trim().substringBefore(' ').toLongOrNull() ?: 0L)
                line.startsWith("VmHWM:") -> o.put("vmHwmKb", line.substringAfter(':').trim().substringBefore(' ').toLongOrNull() ?: 0L)
                line.startsWith("VmSize:") -> o.put("vmSizeKb", line.substringAfter(':').trim().substringBefore(' ').toLongOrNull() ?: 0L)
                line.startsWith("Threads:") -> o.put("threads", line.substringAfter(':').trim().toIntOrNull() ?: 0)
                line.startsWith("voluntary_ctxt_switches:") -> o.put("volCtxtSw", line.substringAfter(':').trim().toLongOrNull() ?: 0L)
                line.startsWith("nonvoluntary_ctxt_switches:") -> o.put("nonVolCtxtSw", line.substringAfter(':').trim().toLongOrNull() ?: 0L)
            }
        }
        return o
    }

    private fun discoverCpuPolicies(coreCount: Int): List<Pair<String, String>> {
        cachedCpuPolicyBases?.let { return it }
        val discovered = mutableListOf<Pair<String, String>>()
        val seen = HashSet<String>()
        for (cpu in 0 until coreCount.coerceAtMost(16)) {
            val base = "/sys/devices/system/cpu/cpu$cpu/cpufreq"
            val related = readSysText("$base/related_cpus")
            if (related == "SELINUX_DENIED" || related == "UNREADABLE") continue
            val key = related ?: "cpu$cpu"
            if (!seen.add(key)) continue
            val maxChk = readSysText("$base/scaling_max_freq")
            val curChk = readSysText("$base/scaling_cur_freq")
            if (!isBadSysVal(maxChk) || !isBadSysVal(curChk)) {
                discovered.add(key to base)
            }
        }
        cachedCpuPolicyBases = discovered
        return discovered
    }

    private fun readCpuClusters(): JSONObject {
        val coreCount = Runtime.getRuntime().availableProcessors()
        val policies = discoverCpuPolicies(coreCount)
        val clusters = JSONArray()
        var readableCount = 0
        for ((key, base) in policies) {
            val curKhz = readSysText("$base/scaling_cur_freq")?.toLongOrNull()
            val maxKhz = readSysText("$base/scaling_max_freq")?.toLongOrNull()
            val minKhz = readSysText("$base/scaling_min_freq")?.toLongOrNull()
            val hwMinKhz = readSysText("$base/cpuinfo_min_freq")?.toLongOrNull()
            val hwMaxKhz = readSysText("$base/cpuinfo_max_freq")?.toLongOrNull()
            val gov = readSysText("$base/scaling_governor")
            if (curKhz != null || maxKhz != null) {
                readableCount++
                clusters.put(JSONObject().apply {
                    put("cpus", key)
                    if (curKhz != null) put("curMhz", curKhz / 1000)
                    if (minKhz != null) put("minMhz", minKhz / 1000)
                    if (maxKhz != null) put("maxMhz", maxKhz / 1000)
                    if (hwMinKhz != null) put("hwMinMhz", hwMinKhz / 1000)
                    if (hwMaxKhz != null) put("hwMaxMhz", hwMaxKhz / 1000)
                    if (!isBadSysVal(gov)) put("gov", gov)
                })
            }
        }
        return JSONObject().apply {
            put("cores", coreCount)
            put("readableClusters", readableCount)
            put("clusters", clusters)
        }
    }

    private fun parseGpuBusyRatio(raw: String?): String? {
        if (isBadSysVal(raw)) return null
        val parts = raw!!.trim().split(WS_REGEX)
        if (parts.size < 2) return null
        val busy = parts[0].toDoubleOrNull() ?: return null
        val total = parts[1].toDoubleOrNull() ?: return null
        if (total <= 0.0) return "0.0%"
        return String.format(Locale.US, "%.1f%%", (busy / total * 100.0).coerceIn(0.0, 100.0))
    }

    private fun readKgslGpu(): JSONObject {
        val o = JSONObject()
        val base = "/sys/class/kgsl/kgsl-3d0"
        val curClk = readSysText("$base/gpuclk")
        val maxClk = readSysText("$base/max_gpuclk")
        val busyPct = readSysText("$base/gpu_busy_percentage")
        val busyRaw = readSysText("$base/gpubusy")
        val temp = readSysText("$base/temp")
        val pwrLevel = readSysText("$base/cur_pwrlevel")
        o.put("gpuclkHz", curClk?.toLongOrNull() ?: (curClk ?: "none"))
        o.put("maxGpuclkHz", maxClk?.toLongOrNull() ?: (maxClk ?: "none"))
        val cleanBusy = when {
            !isBadSysVal(busyPct) -> busyPct!!
            else -> parseGpuBusyRatio(busyRaw) ?: (busyPct ?: busyRaw ?: "none")
        }
        o.put("busyPct", cleanBusy)
        o.put("temp", temp ?: "none")
        o.put("pwrLevel", pwrLevel ?: "none")
        val readable = listOf(curClk, maxClk, busyPct, busyRaw).any { !isBadSysVal(it) }
        o.put("sysfsReadable", readable)
        return o
    }

    private fun readThermalZones(maxZones: Int = 24): JSONArray {
        val out = JSONArray()
        if (thermalDirDenied) {
            out.put(JSONObject().put("status", "SELINUX_DENIED"))
            return out
        }
        val zoneDirs = try {
            File("/sys/class/thermal").listFiles { f -> f.name.startsWith("thermal_zone") }
        } catch (e: SecurityException) {
            thermalDirDenied = true
            out.put(JSONObject().put("status", "SELINUX_DENIED"))
            return out
        } catch (_: Throwable) {
            null
        }
        val dirs = zoneDirs?.sortedBy { it.name.removePrefix("thermal_zone").toIntOrNull() ?: Int.MAX_VALUE }
            ?: (0 until 120).map { File("/sys/class/thermal/thermal_zone$it") }

        val preferred = mutableListOf<JSONObject>()
        val fallback = mutableListOf<JSONObject>()
        for (dir in dirs) {
            val zIdx = dir.name.removePrefix("thermal_zone").toIntOrNull() ?: -1
            val type = readSysText("${dir.path}/type") ?: continue
            if (type == "SELINUX_DENIED" || type == "UNREADABLE") {
                if (zIdx == 0 && preferred.isEmpty() && fallback.isEmpty()) {
                    out.put(JSONObject().put("status", type))
                    return out
                }
                continue
            }
            val rawTempStr = readSysText("${dir.path}/temp") ?: continue
            val rawTemp = rawTempStr.toDoubleOrNull() ?: continue
            val tempC = when {
                abs(rawTemp) >= 1000.0 -> rawTemp / 1000.0
                abs(rawTemp) >= 150.0 -> rawTemp / 10.0
                else -> rawTemp
            }
            if (tempC !in -30.0..150.0) continue
            val entry = JSONObject().apply {
                put("zone", zIdx)
                put("type", type)
                put("tempC", Math.round(tempC * 10.0) / 10.0)
            }
            if (INTERESTING_THERMAL_REGEX.containsMatchIn(type)) {
                preferred.add(entry)
                if (preferred.size >= maxZones) break
            } else if (fallback.size < 8) {
                fallback.add(entry)
            }
        }
        for (e in preferred) {
            if (out.length() >= maxZones) break
            out.put(e)
        }
        for (e in fallback) {
            if (out.length() >= maxZones) break
            out.put(e)
        }
        return out
    }

    private data class ThreadStatSample(
        val tid: Int,
        val name: String,
        val totalTicks: Long,
        val nice: Int,
        val lastCpu: Int,
        val state: String
    )

    private fun classifyThreadGroup(name: String): String = when {
        name.startsWith("rawstock-gl") || name == "rawstock-cam2" || name.startsWith("rawstock-cap") ||
            name == "rawstock-engine" || name.startsWith("rawstock-rayon") ||
            name == "RenderThread" || name == "dev.rawstock.cam" -> "app_hot"
        name.startsWith("rawstock-") -> "app_bg"
        name.startsWith("binder:") || name.startsWith("HwBinder:") ||
            name.startsWith("Camera") || name.contains("camx", ignoreCase = true) ||
            name.contains("chi", ignoreCase = true) -> "binder_hal"
        name.startsWith("Codec") || name.startsWith("MediaCodec") ||
            name.startsWith("c2.") || name.contains("hevc", ignoreCase = true) ||
            name.contains("OMX") -> "media_codec"
        else -> "other"
    }

    private fun readAllThreadStats(): List<ThreadStatSample> {
        val taskDir = File("/proc/self/task")
        val entries = try { taskDir.listFiles() } catch (_: Throwable) { null } ?: return emptyList()
        val out = ArrayList<ThreadStatSample>(entries.size.coerceAtMost(128))
        for (entry in entries) {
            val tid = entry.name.toIntOrNull() ?: continue
            val statLine = try { File(entry, "stat").readText() } catch (_: Throwable) { continue }
            val lp = statLine.indexOf('(')
            val rp = statLine.lastIndexOf(')')
            if (lp < 0 || rp <= lp || rp + 2 >= statLine.length) continue
            val comm = statLine.substring(lp + 1, rp).trim()
            val rest = statLine.substring(rp + 2).trim().split(WS_REGEX)
            // After ") ", state=0, utime=11 (field 14), stime=12 (field 15), nice=16 (field 19), processor=36 (field 39).
            if (rest.size <= 36) continue
            val utime = rest[11].toLongOrNull() ?: continue
            val stime = rest[12].toLongOrNull() ?: continue
            val nice = rest[16].toIntOrNull() ?: 0
            val lastCpu = rest[36].toIntOrNull() ?: -1
            out.add(ThreadStatSample(tid, comm, utime + stime, nice, lastCpu, rest[0]))
        }
        return out
    }

    /** Cancels any in-flight idle baseline window (on user interaction, shot, lens switch, or pause). */
    fun invalidateIdleWindow(reason: String = "cancelled_by_touch") {
        idleWindowGen.incrementAndGet()
        if (latestIdleBaseline == null) {
            idleBaselineStatus = reason
        }
        synchronized(lock) {
            idleSeedWindowGen = -1
            idleSeedClearGen = -1
            idleSeedTicks = -1L
            idleSeedElapsedMs = -1L
            idleSeedThreadTicks = emptyMap()
        }
    }

    /**
     * Seeds a zero-touch 1-second idle window on the low-priority profiler thread (zero sleep!).
     * Invokes [onSeeded] on the worker thread strictly AFTER the seed timestamp/ticks are recorded
     * so `diskExec` cold thread respawn latency never shrinks the measurement window below 800 ms.
     */
    fun seedIdleBaselineAsync(onSeeded: ((winGen: Int, seeded: Boolean) -> Unit)? = null): Int {
        if (mode == MODE_OFF) return -1
        val winGen = idleWindowGen.incrementAndGet()
        val cGen = clearGen.get()
        if (latestIdleBaseline == null) idleBaselineStatus = "sampling"
        try {
            diskExec.execute {
                var seeded = false
                try {
                    if (winGen != idleWindowGen.get() || cGen != clearGen.get()) return@execute
                    val now = SystemClock.elapsedRealtime()
                    val ticks = readProcSelfStatTicks()
                    val ts = readAllThreadStats()
                    synchronized(lock) {
                        if (winGen == idleWindowGen.get() && cGen == clearGen.get()) {
                            idleSeedWindowGen = winGen
                            idleSeedClearGen = cGen
                            idleSeedTicks = ticks
                            idleSeedElapsedMs = now
                            idleSeedThreadTicks = ts.associate { it.tid to (it.name to it.totalTicks) }
                            seeded = true
                        }
                    }
                } catch (_: Throwable) {
                } finally {
                    if (!seeded && latestIdleBaseline == null && winGen == idleWindowGen.get()) {
                        idleBaselineStatus = "seed_failed"
                    }
                    onSeeded?.invoke(winGen, seeded)
                }
            }
        } catch (_: Throwable) {
            if (latestIdleBaseline == null) idleBaselineStatus = "seed_rejected"
            return -1
        }
        return winGen
    }

    /**
     * PROF-01: Finalizes a zero-touch idle baseline snapshot with exact 1s CPU/thread deltas &
     * thermal zones. Validates window generation, clear generation, valid seed ticks, and bounded
     * window duration (800..1600 ms). Populates BOTH `idleProcCpuPctSingleCoreEq` and
     * `cpu.procCpuPctSingleCoreEq` from the exact same seed/end delta (never stale `"idle"` ticks).
     */
    fun finishIdleBaselineAsync(
        rawPoolBytes: Int,
        rawPoolCount: Int,
        previewMeta: String,
        p010PoolBytes: Int = 0,
        rawPoolNativeCount: Int = rawPoolCount,
        expectedWindowGen: Int = idleWindowGen.get(),
        onComplete: ((committed: Boolean) -> Unit)? = null
    ) {
        if (mode == MODE_OFF || expectedWindowGen < 0) {
            onComplete?.invoke(false)
            return
        }
        val queued = try {
            diskExec.execute {
                var committed = false
                try {
                    if (expectedWindowGen != idleWindowGen.get()) return@execute
                    val now = SystemClock.elapsedRealtime()
                    val ticks = readProcSelfStatTicks()
                    val curThreads = readAllThreadStats()
                    val prevT: Long
                    val prevMs: Long
                    val prevMap: Map<Int, Pair<String, Long>>
                    val seedWinGen: Int
                    val seedClrGen: Int
                    synchronized(lock) {
                        prevT = idleSeedTicks
                        prevMs = idleSeedElapsedMs
                        prevMap = idleSeedThreadTicks
                        seedWinGen = idleSeedWindowGen
                        seedClrGen = idleSeedClearGen
                    }
                    val dtMs = now - prevMs
                    // Reject missing seeds, cancelled/cleared windows, negative deltas, or materially delayed windows.
                    if (seedWinGen != expectedWindowGen ||
                        expectedWindowGen != idleWindowGen.get() ||
                        seedClrGen != clearGen.get() ||
                        prevT < 0L || prevMs <= 0L || ticks < prevT ||
                        dtMs !in 750L..2000L
                    ) {
                        if (latestIdleBaseline == null) {
                            idleBaselineStatus = when {
                                prevMs <= 0L || seedWinGen != expectedWindowGen -> "cancelled_by_touch"
                                dtMs !in 750L..2000L -> "rejected_dt_${dtMs}ms"
                                else -> "cancelled_by_touch"
                            }
                        }
                        return@execute
                    }
                    val dtSec = dtMs / 1000.0
                    val totalPct = ((ticks - prevT).toDouble() / clkTck.toDouble() / dtSec) * 100.0
                    val roundedTotalPct = Math.round(totalPct * 10.0) / 10.0
                    val snap = readHardwareSnapshot(
                        includeThermalZones = true,
                        includeThreadGroupsCount = false,
                        rawPoolBytes = rawPoolBytes,
                        rawPoolCount = rawPoolCount,
                        p010PoolBytes = p010PoolBytes,
                        rawPoolNativeCount = rawPoolNativeCount,
                        callerKey = "idle",
                        overrideProcCpuPctSingleCoreEq = roundedTotalPct
                    )
                    snap.put("meta", previewMeta)
                    snap.put("idleWindowMs", dtMs)
                    snap.put("idleProcCpuPctSingleCoreEq", roundedTotalPct)
                    val ranked = curThreads.mapNotNull { t ->
                        val prev = prevMap[t.tid]?.second ?: 0L
                        val d = (t.totalTicks - prev).coerceAtLeast(0L)
                        val pct = (d.toDouble() / clkTck.toDouble() / dtSec) * 100.0
                        if (pct < 0.05 && t.name !in setOf("rawstock-gl-preview", "rawstock-cam2", "rawstock-prof-io", "rawstock-cam2-prof", "rawstock-diag", "rawstock-engine", "rawstock-io", "rawstock-raw-copy", "rawstock-meter-cpu") && !t.name.startsWith("rawstock-rayon-")) null
                        else t to pct
                    }.sortedByDescending { it.second }.take(10)
                    val arr = JSONArray()
                    for ((t, pct) in ranked) {
                        arr.put(JSONObject().apply {
                            put("tid", t.tid)
                            put("name", t.name)
                            put("cpuPct", Math.round(pct * 10.0) / 10.0)
                            put("lastCpu", t.lastCpu)
                            put("nice", t.nice)
                            put("state", t.state)
                        })
                    }
                    snap.put("topThreads", arr)
                    val grpCount = linkedMapOf("app_hot" to 0, "app_bg" to 0, "binder_hal" to 0, "media_codec" to 0, "other" to 0)
                    val grpCpu = linkedMapOf("app_hot" to 0.0, "app_bg" to 0.0, "binder_hal" to 0.0, "media_codec" to 0.0, "other" to 0.0)
                    for (t in curThreads) {
                        val g = classifyThreadGroup(t.name)
                        grpCount[g] = (grpCount[g] ?: 0) + 1
                        val prev = prevMap[t.tid]?.second ?: 0L
                        val d = (t.totalTicks - prev).coerceAtLeast(0L)
                        val pct = (d.toDouble() / clkTck.toDouble() / dtSec) * 100.0
                        grpCpu[g] = (grpCpu[g] ?: 0.0) + pct
                    }
                    val groupsObj = JSONObject()
                    for ((g, cnt) in grpCount) {
                        groupsObj.put(g, JSONObject().apply {
                            put("threads", cnt)
                            put("cpuPct", Math.round((grpCpu[g] ?: 0.0) * 10.0) / 10.0)
                        })
                    }
                    snap.put("threadGroups", groupsObj)
                    if (expectedWindowGen == idleWindowGen.get() && seedClrGen == clearGen.get()) {
                        latestIdleBaseline = snap
                        idleBaselineStatus = "captured"
                        committed = true
                    }
                } catch (_: Throwable) {
                } finally {
                    onComplete?.invoke(committed)
                }
            }
            true
        } catch (_: Throwable) {
            false
        }
        if (!queued) onComplete?.invoke(false)
    }

    /** Lightweight <0.1ms instant battery power sample (mW) for 350ms mid-shot trapezoidal integration. */
    fun readInstantPowerMw(): Double {
        if (mode == MODE_OFF) return Double.NaN
        val battIntent = try {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        } catch (_: Throwable) { null }
        val voltageMv = battIntent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1) ?: -1
        val battStatus = battIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val isCharging = battStatus == BatteryManager.BATTERY_STATUS_CHARGING ||
            battStatus == BatteryManager.BATTERY_STATUS_FULL
        if (isCharging || voltageMv <= 0) return Double.NaN
        val currentRawVal = try {
            batteryManager?.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) ?: Long.MIN_VALUE
        } catch (_: Throwable) { Long.MIN_VALUE }
        val currentValid = currentRawVal != Long.MIN_VALUE && currentRawVal != Int.MIN_VALUE.toLong()
        if (!currentValid) return Double.NaN
        val unitSuspectMa = abs(currentRawVal) in 1L..9999L
        val effUa = if (unitSuspectMa) abs(currentRawVal.toDouble()) * 1000.0 else abs(currentRawVal.toDouble())
        return (effUa * voltageMv.toDouble()) / 1_000_000.0
    }

    /** Captures a live device hardware telemetry snapshot (safe for background thread). */
    fun readHardwareSnapshot(
        includeThermalZones: Boolean = false,
        includeThreadGroupsCount: Boolean = includeThermalZones,
        rawPoolBytes: Int = 0,
        rawPoolCount: Int = 0,
        p010PoolBytes: Int = 0,
        rawPoolNativeCount: Int = rawPoolCount,
        callerKey: String = Thread.currentThread().name,
        overrideProcCpuPctSingleCoreEq: Double? = null
    ): JSONObject {
        val nowWallMs = System.currentTimeMillis()
        val nowElapsedMs = SystemClock.elapsedRealtime()
        val battIntent = try {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        } catch (_: Throwable) { null }
        val voltageMv = battIntent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1) ?: -1
        val tempTenths = battIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
        val battTempC = if (tempTenths != Int.MIN_VALUE) tempTenths / 10.0 else Double.NaN
        val battLevel = battIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val battStatus = battIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val isCharging = battStatus == BatteryManager.BATTERY_STATUS_CHARGING ||
            battStatus == BatteryManager.BATTERY_STATUS_FULL

        val currentRawVal = try {
            batteryManager?.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) ?: Long.MIN_VALUE
        } catch (_: Throwable) { Long.MIN_VALUE }
        val currentValid = currentRawVal != Long.MIN_VALUE && currentRawVal != Int.MIN_VALUE.toLong()
        val unitSuspectMa = currentValid && !isCharging && abs(currentRawVal) in 1L..9999L
        val chargeCounterUah = try {
            batteryManager?.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER) ?: Long.MIN_VALUE
        } catch (_: Throwable) { Long.MIN_VALUE }
        val chargeCounterValid = chargeCounterUah != Long.MIN_VALUE && chargeCounterUah != Int.MIN_VALUE.toLong()

        // Preserve signed value; flag suspected mA-vs-µA OEM quirks honestly.
        val powerMw = if (currentValid && voltageMv > 0 && !isCharging) {
            val effUa = if (unitSuspectMa) abs(currentRawVal.toDouble()) * 1000.0 else abs(currentRawVal.toDouble())
            (effUa * voltageMv.toDouble()) / 1_000_000.0
        } else Double.NaN

        var procCpuPct = overrideProcCpuPctSingleCoreEq ?: -1.0
        if (overrideProcCpuPctSingleCoreEq == null) {
            val ticks = readProcSelfStatTicks()
            if (ticks >= 0L) {
                synchronized(lock) {
                    val prev = prevProcByCaller[callerKey]
                    if (prev != null && prev.first >= 0L && prev.second > 0L) {
                        val dtMs = nowElapsedMs - prev.second
                        if (dtMs >= 200L) {
                            val dtTicks = (ticks - prev.first).coerceAtLeast(0L)
                            val dtSec = dtMs / 1000.0
                            val cpuSec = dtTicks.toDouble() / clkTck.toDouble()
                            procCpuPct = (cpuSec / dtSec) * 100.0
                            prevProcByCaller[callerKey] = ticks to nowElapsedMs
                        }
                    } else {
                        prevProcByCaller[callerKey] = ticks to nowElapsedMs
                    }
                }
            }
        }

        val memInfo = ActivityManager.MemoryInfo()
        try { activityManager?.getMemoryInfo(memInfo) } catch (_: Throwable) {}
        val rt = Runtime.getRuntime()
        val thermalStatus = try { powerManager?.currentThermalStatus ?: -1 } catch (_: Throwable) { -1 }
        val hrF = ThermalHeadroomCache.sample(powerManager)
        val headroom10s = if (hrF.isFinite()) hrF.toDouble() else -1.0

        val procStatus = readProcStatus()
        return JSONObject().apply {
            put("tsMs", nowWallMs)
            put("efficiencyAffinity", efficiencyAffinityStatus)
            put("thermalStatus", thermalStatus)
            put("thermalHeadroom10s", Math.round(headroom10s * 1000.0) / 1000.0)
            put("battery", JSONObject().apply {
                put("levelPct", battLevel)
                put("status", battStatus)
                put("isCharging", isCharging)
                put("tempC", if (battTempC.isFinite()) battTempC else JSONObject.NULL)
                put("voltageMv", voltageMv)
                put("currentNowRaw", if (currentValid) currentRawVal else JSONObject.NULL)
                put("currentUnitAssumed", if (unitSuspectMa) "mA_suspected" else "uA")
                put("currentUnitSuspectMa", unitSuspectMa)
                put("powerMw", if (powerMw.isFinite()) Math.round(powerMw * 10.0) / 10.0 else JSONObject.NULL)
                put("chargeCounterUah", if (chargeCounterValid) chargeCounterUah else JSONObject.NULL)
            })
            put("cpu", readCpuClusters().apply {
                put("clkTckHz", clkTck)
                put("procCpuPctSingleCoreEq", if (procCpuPct >= 0.0) Math.round(procCpuPct * 10.0) / 10.0 else JSONObject.NULL)
            })
            put("gpuKgsl", readKgslGpu())
            put("memory", JSONObject().apply {
                put("availMiB", memInfo.availMem / (1024 * 1024))
                put("totalMiB", memInfo.totalMem / (1024 * 1024))
                put("lowMemory", memInfo.lowMemory)
                put("javaUsedMiB", (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024))
                put("javaMaxMiB", rt.maxMemory() / (1024 * 1024))
                put("nativeHeapMiB", Debug.getNativeHeapAllocatedSize() / (1024 * 1024))
                put("rawPoolMiB", Math.round(rawPoolBytes / (1024.0 * 1024.0) * 10.0) / 10.0)
                put("rawPoolCount", rawPoolCount)
                put("rawPoolNativeCount", rawPoolNativeCount)
                put("rawPoolOffHeap", rawPoolCount == 0 || rawPoolNativeCount == rawPoolCount)
                put("p010PoolMiB", Math.round(p010PoolBytes / (1024.0 * 1024.0) * 10.0) / 10.0)
                put("procStatus", procStatus)
            })
            if (includeThermalZones) {
                put("thermalZones", readThermalZones())
            }
            if (includeThreadGroupsCount) {
                val snapThreads = readAllThreadStats()
                if (snapThreads.isNotEmpty()) {
                    val grpCount = linkedMapOf("app_hot" to 0, "app_bg" to 0, "binder_hal" to 0, "media_codec" to 0, "other" to 0)
                    for (t in snapThreads) {
                        val g = classifyThreadGroup(t.name)
                        grpCount[g] = (grpCount[g] ?: 0) + 1
                    }
                    val tc = JSONObject()
                    for ((g, cnt) in grpCount) tc.put(g, cnt)
                    put("threadGroupsCount", tc)
                }
            }
        }
    }

    private fun percentile(sorted: List<Double>, p: Double): Double? {
        if (sorted.isEmpty()) return null
        val idx = ((sorted.size - 1) * p).toInt().coerceIn(0, sorted.lastIndex)
        return Math.round(sorted[idx] * 100.0) / 100.0
    }

    private val fpsRangeRegex = Regex("^\\[(\\d+),\\s*(\\d+)]$")

    private fun buildAggregatedAndFindings(
        allTraces: List<JSONObject>,
        hwSnap: JSONObject,
        aggScope: String = "current_session"
    ): Pair<JSONObject, JSONArray> {
        val byMode = linkedMapOf<String, MutableList<JSONObject>>()
        for (t in allTraces) {
            val m = t.optString("mode", "SINGLE")
            byMode.getOrPut(m) { mutableListOf() }.add(t)
        }
        val agg = JSONObject()
        val findings = JSONArray()

        for ((m, list) in byMode) {
            fun collect(extractor: (JSONObject) -> Double): JSONObject {
                val vals = list.map(extractor).filter { it.isFinite() && it >= 0.0 }.sorted()
                return JSONObject().apply {
                    put("count", vals.size)
                    put("p50", percentile(vals, 0.50) ?: JSONObject.NULL)
                    put("p95", percentile(vals, 0.95) ?: JSONObject.NULL)
                    put("max", percentile(vals, 1.00) ?: JSONObject.NULL)
                }
            }
            val e2e = collect { it.optDouble("endToEndMs", -1.0) }
            val halFirst = collect { it.optDouble("reqToFirstFrameMs", -1.0) }
            val jni = collect { it.optDouble("jniTotalMs", -1.0) }
            val gpuTotalWall = collect {
                val rt = it.optJSONObject("rustTimings") ?: return@collect -1.0
                ((rt.optLong("merge_gpu_us", 0L).coerceAtLeast(0L)) + (rt.optLong("pass1_gpu_us", 0L).coerceAtLeast(0L))) / 1000.0
            }
            val gpuHw = collect { it.optJSONObject("rustTimings")?.optDouble("gpu_hw_pass_us", -1.0)?.div(1000.0) ?: -1.0 }
            val alignCpu = collect { it.optJSONObject("rustTimings")?.optDouble("align_cpu_us", -1.0)?.div(1000.0) ?: -1.0 }
            // Strict positive-only extraction ("missing != 0") so non-session / unprofiled
            // shots with omitted or 0 µs timers never drag planCpuMs / finishCpuMs percentiles toward 0!
            fun collectRustPositiveMs(field: String): JSONObject = collect { trace ->
                val rt = trace.optJSONObject("rustTimings") ?: return@collect -1.0
                if (!rt.has(field)) return@collect -1.0
                val us = rt.optDouble(field, -1.0)
                if (us > 0.0) us / 1000.0 else -1.0
            }
            val planCpu = collectRustPositiveMs("plan_cpu_us")
            val finishCpu = collectRustPositiveMs("finish_cpu_us")
            fun collectFiltered(predicate: (JSONObject) -> Boolean, extractor: (JSONObject) -> Double): JSONObject {
                val vals = list.filter(predicate).map(extractor).filter { it.isFinite() && it >= 0.0 }.sorted()
                return JSONObject().apply {
                    put("count", vals.size)
                    put("p50", percentile(vals, 0.50) ?: JSONObject.NULL)
                    put("p95", percentile(vals, 0.95) ?: JSONObject.NULL)
                    put("max", percentile(vals, 1.00) ?: JSONObject.NULL)
                }
            }
            val jpgEnc = collectFiltered(
                { it.optJSONObject("rustTimings")?.optString("backend") != "heic_hw" },
                { it.optJSONObject("rustTimings")?.optDouble("jpeg_encode_us", -1.0)?.div(1000.0) ?: -1.0 }
            )
            val heicEnc = collectFiltered(
                { it.optJSONObject("rustTimings")?.optString("backend") == "heic_hw" },
                { it.optJSONObject("rustTimings")?.optDouble("jpeg_encode_us", -1.0)?.div(1000.0) ?: -1.0 }
            )
            val heicPack = collectFiltered(
                { it.optJSONObject("rustTimings")?.optString("backend") == "heic_hw" },
                { it.optJSONObject("rustTimings")?.optDouble("p010_pack_us", -1.0)?.div(1000.0) ?: -1.0 }
            )
            val jpgIo = collect { it.optJSONObject("rustTimings")?.optDouble("jpg_io_us", -1.0)?.div(1000.0) ?: -1.0 }
            val rssHwm = collect { it.optJSONObject("rustTimings")?.optDouble("rss_hwm_kb", -1.0)?.div(1024.0) ?: -1.0 }
            val energyMj = collect { it.optDouble("estEnergyMj", -1.0) }
            // T1-10: Aggregate per-pass GPU HW timestamp breakdown strictly on positive measured values (missing != 0).
            fun collectGpuPassMs(field: String): JSONObject = collect { trace ->
                val gp = trace.optJSONObject("gpuPassUs")
                    ?: trace.optJSONObject("rustTimings")?.optJSONObject("gpu_pass_us")
                    ?: return@collect -1.0
                if (!gp.has(field)) return@collect -1.0
                val us = gp.optDouble(field, -1.0)
                if (us > 0.0) us / 1000.0 else -1.0
            }
            val gpuPassBreakdown = JSONObject().apply {
                put("pass1Ms", collectGpuPassMs("pass1_us"))
                put("opticsWarpMs", collectGpuPassMs("optics_warp_us"))
                put("opticsDenoiseMs", collectGpuPassMs("optics_denoise_us"))
                put("opticsDenoiseStep1Ms", collectGpuPassMs("optics_denoise_step1_us"))
                put("opticsDenoiseS2Ms", collectGpuPassMs("optics_denoise_s2_us"))
                put("opticsDenoiseS4Ms", collectGpuPassMs("optics_denoise_s4_us"))
                put("opticsMacroPyrMs", collectGpuPassMs("optics_macro_pyr_us"))
                put("opticsMacroDownMs", collectGpuPassMs("optics_macro_down_us"))
                put("opticsMacroAtrousMs", collectGpuPassMs("optics_macro_atrous_us"))
                put("opticsMacroJbuMs", collectGpuPassMs("optics_macro_jbu_us"))
                put("opticsLcPsfMs", collectGpuPassMs("optics_lc_psf_us"))
                put("opticsLcOnlyMs", collectGpuPassMs("optics_lc_only_us"))
                put("opticsPsfPass2Ms", collectGpuPassMs("optics_psf_pass2_us"))
                put("pass2Ms", collectGpuPassMs("pass2_us"))
                put("mergeMs", collectGpuPassMs("merge_us"))
                val tsAvailList = list.mapNotNull { trace ->
                    val gp = trace.optJSONObject("gpuPassUs")
                        ?: trace.optJSONObject("rustTimings")?.optJSONObject("gpu_pass_us")
                    if (gp != null && gp.has("ts_overflow_count")) gp.optInt("ts_overflow_count", 0) else null
                }
                put("tsAvailableShots", tsAvailList.size)
                put("tsOverflowCount", if (tsAvailList.isNotEmpty()) tsAvailList.sum() else JSONObject.NULL)
            }
            val iqDiagList = list.mapNotNull { trace ->
                trace.optJSONObject("iqDiag") ?: trace.optJSONObject("rustTimings")?.optJSONObject("iq_diag")
            }
            val iqDiagAgg = if (iqDiagList.isNotEmpty()) {
                val mSyncCount = iqDiagList.count { it.optBoolean("m_sync_applied", false) }
                val fcsCount = iqDiagList.count { it.optBoolean("fcs_active", false) }
                val ldcCount = iqDiagList.count { it.optBoolean("ldc_active", false) }
                val macroReqCount = iqDiagList.count { it.optBoolean("macro_requested", false) }
                val macroAppCount = iqDiagList.count { it.optBoolean("macro_pyr_active", false) }
                // Count executed `"single"` row correction separately from all `"fallback_*"` exits.
                val rowBandCount = iqDiagList.count { it.optString("row_banding_mode", "") == "single" }
                val rowBandFallbackCount = iqDiagList.count {
                    it.optString("row_banding_mode", "").startsWith("fallback_")
                }
                val rowBandModeCounts = JSONObject()
                for (d in iqDiagList) {
                    val rm = d.optString("row_banding_mode", "").ifEmpty { "off" }
                    rowBandModeCounts.put(rm, rowBandModeCounts.optInt(rm, 0) + 1)
                }
                val alignCacheList = iqDiagList.filter {
                    it.has("align_cache_hit") && (
                        it.optString("pipeline_path", "").startsWith("burst") ||
                            it.optString("pipeline_path", "").contains("sr2x")
                        )
                }
                val alignCacheHits = alignCacheList.count { it.optBoolean("align_cache_hit", false) }
                // Preserve signed `vf_snap_age_ms` (including valid `-1 ms` pre-shutter!) via `vf_sensor_ts_valid`!
                val vfAgeSignedVals = iqDiagList.mapNotNull { d ->
                    val valid = d.optBoolean("vf_sensor_ts_valid", false)
                    val payloadAge = d.optInt("vf_payload_age_ms", -1)
                    if (valid && payloadAge >= 0) d.optInt("vf_snap_age_ms", 0).toDouble() else null
                }.sorted()
                val vfAgeAbsVals = vfAgeSignedVals.map { abs(it) }.sorted()
                val vfPayloadAgeVals = iqDiagList.mapNotNull { d ->
                    val v = d.optInt("vf_payload_age_ms", -1)
                    if (v >= 0) v.toDouble() else null
                }.sorted()
                val vfBranchCounts = JSONObject()
                for (trace in list) {
                    val br = trace.optString("vfSelectBranch", "").ifEmpty { "none" }
                    vfBranchCounts.put(br, vfBranchCounts.optInt(br, 0) + 1)
                }
                val adrcCorrVals = iqDiagList.mapNotNull { d ->
                    val v = d.optDouble("adrc_corr", Double.NaN)
                    if (v.isFinite() && v > 0.0) v else null
                }.sorted()
                val grGbVals = iqDiagList.mapNotNull { d ->
                    val v = d.optDouble("gr_gb_imbalance", Double.NaN)
                    if (v.isFinite() && v >= 0.0) v else null
                }.sorted()
                JSONObject().apply {
                    put("count", iqDiagList.size)
                    put("mSyncAppliedPct", Math.round(mSyncCount * 1000.0 / iqDiagList.size) / 10.0)
                    put("fcsActivePct", Math.round(fcsCount * 1000.0 / iqDiagList.size) / 10.0)
                    put("ldcActivePct", Math.round(ldcCount * 1000.0 / iqDiagList.size) / 10.0)
                    put("macroRequestedPct", Math.round(macroReqCount * 1000.0 / iqDiagList.size) / 10.0)
                    put("macroAppliedPct", Math.round(macroAppCount * 1000.0 / iqDiagList.size) / 10.0)
                    put("rowBandingAppliedPct", Math.round(rowBandCount * 1000.0 / iqDiagList.size) / 10.0)
                    put("rowBandingFallbackPct", Math.round(rowBandFallbackCount * 1000.0 / iqDiagList.size) / 10.0)
                    put("rowBandingModeCounts", rowBandModeCounts)
                    if (alignCacheList.isNotEmpty()) {
                        put("alignCacheHitPct", Math.round(alignCacheHits * 1000.0 / alignCacheList.size) / 10.0)
                    }
                    put("vfSnapAgeSignedP50Ms", percentile(vfAgeSignedVals, 0.50) ?: JSONObject.NULL)
                    put("vfSnapAgeP50Ms", percentile(vfAgeAbsVals, 0.50) ?: JSONObject.NULL)
                    put("vfPayloadAgeP50Ms", percentile(vfPayloadAgeVals, 0.50) ?: JSONObject.NULL)
                    put("vfSelectBranchCounts", vfBranchCounts)
                    put("adrcCorrP50", percentile(adrcCorrVals, 0.50) ?: JSONObject.NULL)
                    put("grGbImbalanceP50", percentile(grGbVals, 0.50) ?: JSONObject.NULL)
                }
            } else null

            agg.put(m, JSONObject().apply {
                put("shots", list.size)
                put("endToEndMs", e2e)
                put("reqToFirstFrameMs", halFirst)
                put("jniTotalMs", jni)
                put("gpuTotalWallMs", gpuTotalWall)
                put("gpuHwSiliconMs", gpuHw)
                put("gpuPassBreakdownMs", gpuPassBreakdown)
                put("alignCpuMs", alignCpu)
                put("planCpuMs", planCpu)
                put("finishCpuMs", finishCpu)
                put("jpegEncodeMs", jpgEnc)
                put("heicEncodeMs", heicEnc)
                put("heicPackMs", heicPack)
                put("jpgIoMs", jpgIo)
                put("processLifetimeRssHwmMiB", rssHwm)
                put("estEnergyMj", energyMj)
                if (iqDiagAgg != null) put("iqDiagSummary", iqDiagAgg)
            })

            // Require matched valid samples and n >= 3 before emitting ratio bottleneck findings
            val matchedPairs = list.mapNotNull { t ->
                val e = t.optDouble("endToEndMs", -1.0)
                val h = t.optDouble("reqToFirstFrameMs", -1.0)
                if (e.isFinite() && h.isFinite() && e > 0.0 && h >= 0.0) (h / e) else null
            }.sorted()
            if (matchedPairs.size >= 3) {
                val ratioP50 = matchedPairs[(matchedPairs.size - 1) / 2]
                if (ratioP50 >= 0.45) {
                    val deep60 = list.filter { t ->
                        val mFps = fpsRangeRegex.matchEntire(t.optString("activeFpsRange"))
                        val upper = mFps?.groupValues?.getOrNull(2)?.toIntOrNull() ?: 0
                        upper >= 60 && t.optLong("stillFrameDelta", 0L) >= 10L
                    }
                    val rangesLabel = deep60.mapNotNull { it.optString("activeFpsRange").takeIf { s -> s.isNotEmpty() } }.distinct().joinToString("/")
                    val hint = if (deep60.isNotEmpty()) {
                        "检测到 $rangesLabel 深队列(≥10帧, ${deep60.size}/${list.size})，建议低延迟 30fps 或智能 60fps"
                    } else "重点检查曝光/ZSL/LOFIC"
                    val scopeTag = if (aggScope == "all_history_fallback") "[历史回退] " else ""
                    findings.put("$scopeTag[$m] HAL 首帧延迟占比偏高 (n=${matchedPairs.size})：p50 占比 ${Math.round(ratioP50 * 100)}%（$hint）")
                }
            }
            if (jpgEnc.optInt("count", 0) >= 3) {
                val jpgP50 = jpgEnc.optDouble("p50", 0.0)
                val jpgThreshMs = when (m) {
                    "ULTRA" -> 180.0
                    "SR2x" -> 130.0
                    else -> 75.0
                }
                if (jpgP50 >= jpgThreshMs) {
                    val hint = when (m) {
                        "ULTRA" -> "50MP 4:4:4 Q98 + RGB 增益图（当前已启用并行行 DRI 流式写出）"
                        "SR2x" -> "50MP 4:2:0 Q95（已启用行 DRI 流式写出，可检查 CPU 温控降频）"
                        else -> "可评估 4:2:0 或硬件 JPEG 编码路径"
                    }
                    findings.put("[$m] JPEG 编码耗时显著：p50 ${jpgP50}ms（$hint）")
                }
            }
            if (heicEnc.optInt("count", 0) >= 3) {
                val heicP50 = heicEnc.optDouble("p50", 0.0)
                if (heicP50 >= 250.0) {
                    findings.put("[$m] HEIC 10-bit 硬件编码偏慢：p50 ${heicP50}ms（检查编码器负载或热限频）")
                }
            }
            if (jpgIo.optInt("count", 0) >= 3) {
                val ioP50 = jpgIo.optDouble("p50", 0.0)
                if (ioP50 >= 40.0) {
                    findings.put("[$m] MediaStore 写入 I/O 偏慢：p50 ${ioP50}ms（可能受闪存缓存/文件系统影响）")
                }
            }
            if (alignCpu.optInt("count", 0) >= 3) {
                val alignP50 = alignCpu.optDouble("p50", 0.0)
                if (alignP50 >= 120.0) {
                    findings.put("[$m] 多帧 CPU 对齐耗时高：p50 ${alignP50}ms（可进一步下沉 GPU 金字塔配准）")
                }
            }
            if (m == "SINGLE") {
                val slowAeOff = list.filter { t ->
                    if (t.optString("captureAeMode") != "AE_OFF") return@filter false
                    val reason = t.optString("aeOffReason")
                    if (reason == "ETTR_RESCUE" || reason == "ETTR_PUSH" || reason == "MANUAL") return@filter false
                    val reqFirstMs = t.optDouble("reqToFirstFrameMs", 0.0)
                    val appliedExpMs = (t.optLong("appliedExpNs", 0L).coerceAtLeast(0L)) / 1e6
                    val halOverheadMs = (reqFirstMs - appliedExpMs).coerceAtLeast(0.0)
                    val evSaved = t.optDouble("paeEvSavedStops", Double.NaN)
                    val smallEvBenefit = !evSaved.isFinite() || abs(evSaved) < 0.50
                    reqFirstMs >= 160.0 && halOverheadMs >= 110.0 && smallEvBenefit
                }
                if (slowAeOff.size >= 2) {
                    val halVals = slowAeOff.map { it.optDouble("reqToFirstFrameMs", 0.0) }.sorted()
                    val halP50 = percentile(halVals, 0.50) ?: 0.0
                    val reasons = slowAeOff.mapNotNull { it.optString("aeOffReason").takeIf { s -> s.isNotEmpty() && s != "NONE" } }
                        .groupingBy { it }.eachCount().entries.sortedByDescending { it.value }
                        .joinToString("/") { "${it.key}×${it.value}" }.ifEmpty { "PAE/EV" }
                    findings.put("[SINGLE] 检测到 AE_OFF 管线停顿 (${slowAeOff.size}/${list.size} 张)：HAL 首帧 p50 ${halP50}ms（原因：$reasons）")
                }
            }
            // Stratify Adreno GPU OPP throttle findings strictly within homogeneous workload variants
            // (so Color vs Mono Pro or F16 vs F32 never cross-contaminate p50 -> max spread!).
            val byVariant = linkedMapOf<String, MutableList<JSONObject>>()
            for (t in list) {
                val vKey = traceWorkloadVariant(t)
                byVariant.getOrPut(vKey) { mutableListOf() }.add(t)
            }
            for ((vKey, vList) in byVariant) {
                val vHwVals = vList.mapNotNull {
                    it.optJSONObject("rustTimings")?.optDouble("gpu_hw_pass_us", -1.0)?.takeIf { u -> u > 0.0 }?.div(1000.0)
                }.sorted()
                if (vHwVals.size >= 3) {
                    val hwP50 = percentile(vHwVals, 0.50) ?: 0.0
                    val hwMax = percentile(vHwVals, 1.00) ?: 0.0
                    if (hwP50 > 0.0 && hwMax >= 80.0 && hwMax / hwP50 >= 1.25) {
                        val spread = Math.round((hwMax / hwP50) * 100.0) / 100.0
                        findings.put("[$vKey] Adreno GPU OPP 温控降频波动 (n=${vHwVals.size})：硅片耗时 p50 ${hwP50}ms -> max ${hwMax}ms (${spread}×)")
                    }
                }
            }
        }
        val globalRssHwm = allTraces.mapNotNull {
            it.optJSONObject("rustTimings")?.optDouble("rss_hwm_kb", Double.NaN)?.takeIf { v -> v.isFinite() && v > 0.0 }
        }.maxOrNull()?.div(1024.0)
        if (globalRssHwm != null && globalRssHwm >= 900.0) {
            findings.put("[GLOBAL] 进程生命周期峰值内存 (VmHWM) 接近 1 GiB：max ${Math.round(globalRssHwm * 100.0) / 100.0} MiB")
        }
        val hr = hwSnap.optDouble("thermalHeadroom10s", -1.0)
        if (hr in 0.85..5.0) {
            findings.put("当前热余量偏紧 (thermalHeadroom10s=$hr)，可能即将触发降频或减少连拍帧数")
        }
        latestIdleBaseline?.let { idle ->
            val pwr = idle.optJSONObject("battery")?.optDouble("powerMw", Double.NaN) ?: Double.NaN
            if (pwr.isFinite() && pwr >= 2500.0) {
                findings.put("[STATIC] 零触控静置整机功耗偏高：${Math.round(pwr)}mW（含屏显+CMOS/ISP+LOFIC/RM+CPU漏电）")
            }
            val clusters = idle.optJSONObject("cpu")?.optJSONArray("clusters")
            if (clusters != null) {
                for (i in 0 until clusters.length()) {
                    val c = clusters.optJSONObject(i) ?: continue
                    val sMin = c.optLong("minMhz", -1L)
                    val hwMin = c.optLong("hwMinMhz", -1L)
                    if (sMin > 0 && hwMin > 0 && sMin > hwMin + 200) {
                        findings.put("[PLATFORM] CPU簇[${c.optString("cpus")}] 平台策略锁底：scaling_min=${sMin}MHz > cpuinfo_min=${hwMin}MHz（系统 perfhal/walt 行为，非应用异常）")
                    }
                }
            }
        }
        return agg to findings
    }

    /** Formats a compact 3-line live dashboard string for the optional floating overlay. */
    fun formatOverlayText(
        hw: JSONObject,
        vfFps: Float,
        vfStats: FloatArray,
        lastTrace: JSONObject?
    ): String {
        val batt = hw.optJSONObject("battery")
        val isCharging = batt?.optBoolean("isCharging", false) ?: false
        val suspectMa = batt?.optBoolean("currentUnitSuspectMa", false) ?: false
        val pwrMw = batt?.optDouble("powerMw", Double.NaN) ?: Double.NaN
        val tempC = batt?.optDouble("tempC", Double.NaN) ?: Double.NaN
        val hr = hw.optDouble("thermalHeadroom10s", -1.0)
        val mem = hw.optJSONObject("memory")
        val ps = mem?.optJSONObject("procStatus")
        val rssMb = (ps?.optLong("vmRssKb", 0L) ?: 0L) / 1024L
        val natMb = mem?.optLong("nativeHeapMiB", 0L) ?: 0L
        val cpuArr = hw.optJSONObject("cpu")?.optJSONArray("clusters")
        val cpuStr = if (cpuArr != null && cpuArr.length() > 0) {
            (0 until cpuArr.length()).joinToString("/") {
                val c = cpuArr.optJSONObject(it)
                if (c != null && c.has("curMhz")) "${c.optLong("curMhz")}" else "?"
            } + "M"
        } else "CPU:锁"
        val kgsl = hw.optJSONObject("gpuKgsl")
        val gpuStr = if (kgsl?.optBoolean("sysfsReadable") == true) {
            val hz = kgsl.optLong("gpuclkHz", -1L)
            val mhz = if (hz > 0) "${hz / 1_000_000}M" else "?"
            "GPU:$mhz/${kgsl.optString("busyPct", "?")}"
        } else "GPU:锁"
        val pwrStr = when {
            isCharging -> "充电"
            pwrMw.isFinite() -> String.format(Locale.US, "%.2fW%s", pwrMw / 1000.0, if (suspectMa) "*" else "")
            else -> "W:?"
        }
        val tStr = if (tempC.isFinite()) String.format(Locale.US, "%.1f°C", tempC) else "°C:?"
        val hrStr = if (hr >= 0) String.format(Locale.US, "HR:%.2f", hr) else "HR:?"
        val vfStr = String.format(Locale.US, "%.0ffps p95=%.1fms", vfFps, vfStats.getOrElse(1) { 0f })

        val poolRawM = mem?.optDouble("rawPoolMiB", 0.0) ?: 0.0
        val poolP010M = mem?.optDouble("p010PoolMiB", 0.0) ?: 0.0
        val baseTag = if (latestIdleBaseline != null) "基线✓" else "基线…"
        val line1 = "$cpuStr | $gpuStr | $pwrStr $tStr $hrStr $baseTag"
        val line2 = String.format(Locale.US, "RSS:%dM Nat:%dM Pool:%.0f/%.0fM | VF %s", rssMb, natMb, poolRawM, poolP010M, vfStr)
        val line3 = if (lastTrace != null) {
            val rt = lastTrace.optJSONObject("rustTimings")
            val m = lastTrace.optString("mode", "?")
            val e2e = lastTrace.optDouble("endToEndMs", 0.0).coerceAtLeast(0.0)
            val hal = lastTrace.optDouble("reqToFirstFrameMs", 0.0).coerceAtLeast(0.0)
            val upMs = (rt?.optLong("gpu_upload_us", 0L)?.coerceAtLeast(0L) ?: 0L) / 1000.0
            val gpuMs = ((rt?.optLong("merge_gpu_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
                (rt?.optLong("pass1_gpu_us", 0L)?.coerceAtLeast(0L) ?: 0L)) / 1000.0
            val hwMs = (rt?.optLong("gpu_hw_pass_us", 0L)?.coerceAtLeast(0L) ?: 0L) / 1000.0
            val jpgMs = (rt?.optLong("jpeg_encode_us", 0L)?.coerceAtLeast(0L) ?: 0L) / 1000.0
            val ioMs = ((rt?.optLong("jpg_io_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
                (rt?.optLong("dng_io_us", 0L)?.coerceAtLeast(0L) ?: 0L) +
                lastTrace.optLong("mediaStoreInsertUs", 0L).coerceAtLeast(0L) +
                lastTrace.optLong("mediaStorePublishUs", 0L).coerceAtLeast(0L)) / 1000.0
            val mj = lastTrace.optDouble("estEnergyMj", Double.NaN)
            val mjStr = if (mj.isFinite() && mj > 0) String.format(Locale.US, " %.0fmJ", mj) else ""
            val hwPart = if (hwMs > 0.0) String.format(Locale.US, "(hw%.0f)", hwMs) else ""
            val upPart = if (upMs >= 5.0) String.format(Locale.US, " UP%.0f", upMs) else ""
            String.format(
                Locale.US,
                "上张[%s] %.0fms | HAL%.0f%s GPU%.0f%s JPG%.0f IO%.0f%s",
                m, e2e, hal, upPart, gpuMs, hwPart, jpgMs, ioMs, mjStr
            )
        } else {
            "上张: 待拍摄（历史 ${traceCount()} 张）"
        }
        return "$line1\n$line2\n$line3"
    }

    private fun traceWorkloadVariant(t: JSONObject): String {
        val explicit = t.optString("workloadVariant")
        if (explicit.isNotEmpty()) return explicit
        val m = t.optString("mode", "SINGLE")
        val rt = t.optJSONObject("rustTimings")
        val iq = t.optJSONObject("iqDiag") ?: rt?.optJSONObject("iq_diag")
        val usedF16 = rt?.optBoolean("used_f16", false) ?: false
        val monoPro = iq?.optBoolean("mono_pro_active", false) ?: false
        val dn = iq?.optBoolean("denoise_active", !monoPro) ?: !monoPro
        val mp = iq?.optBoolean("macro_pyr_active", false) ?: false
        val ldc = iq?.optBoolean("ldc_active", false) ?: false
        val isSrLike = m == "ULTRA" || m == "SR2x" || t.optBoolean("remosaicActive", false)
        val mpBucket = if (isSrLike) "50M" else "12M"
        val framesMerged = (rt?.optInt("frames_merged", t.optInt("frames", 1)) ?: 1).coerceAtLeast(1)
        return ThermalHeadroomCache.buildWorkloadVariant(m, monoPro, usedF16, dn, mp, ldc, mpBucket, framesMerged)
    }

    private fun buildAggregatedByVariant(allTraces: List<JSONObject>): JSONObject {
        val byVar = linkedMapOf<String, MutableList<JSONObject>>()
        for (t in allTraces) {
            byVar.getOrPut(traceWorkloadVariant(t)) { mutableListOf() }.add(t)
        }
        val out = JSONObject()
        for ((vKey, list) in byVar) {
            fun collectV(extractor: (JSONObject) -> Double): JSONObject {
                val vals = list.map(extractor).filter { it.isFinite() && it >= 0.0 }.sorted()
                return JSONObject().apply {
                    put("count", vals.size)
                    put("p50", percentile(vals, 0.50) ?: JSONObject.NULL)
                    put("p95", percentile(vals, 0.95) ?: JSONObject.NULL)
                    put("max", percentile(vals, 1.00) ?: JSONObject.NULL)
                }
            }
            fun collectGpuMs(field: String): JSONObject = collectV { trace ->
                val gp = trace.optJSONObject("gpuPassUs")
                    ?: trace.optJSONObject("rustTimings")?.optJSONObject("gpu_pass_us")
                    ?: return@collectV -1.0
                if (!gp.has(field)) return@collectV -1.0
                val us = gp.optDouble(field, -1.0)
                if (us > 0.0) us / 1000.0 else -1.0
            }
            out.put(vKey, JSONObject().apply {
                put("shots", list.size)
                put("endToEndMs", collectV { it.optDouble("endToEndMs", -1.0) })
                put("gpuHwSiliconMs", collectV { it.optJSONObject("rustTimings")?.optDouble("gpu_hw_pass_us", -1.0)?.div(1000.0) ?: -1.0 })
                put("gpuPassBreakdownMs", JSONObject().apply {
                    put("pass1Ms", collectGpuMs("pass1_us"))
                    put("opticsWarpMs", collectGpuMs("optics_warp_us"))
                    put("opticsDenoiseMs", collectGpuMs("optics_denoise_us"))
                    put("opticsMacroPyrMs", collectGpuMs("optics_macro_pyr_us"))
                    put("opticsLcPsfMs", collectGpuMs("optics_lc_psf_us"))
                    put("pass2Ms", collectGpuMs("pass2_us"))
                    put("mergeMs", collectGpuMs("merge_us"))
                    val tsAvailV = list.mapNotNull { trace ->
                        val gp = trace.optJSONObject("gpuPassUs")
                            ?: trace.optJSONObject("rustTimings")?.optJSONObject("gpu_pass_us")
                        if (gp != null && gp.has("ts_overflow_count")) gp.optInt("ts_overflow_count", 0) else null
                    }
                    put("tsAvailableShots", tsAvailV.size)
                    put("tsOverflowCount", if (tsAvailV.isNotEmpty()) tsAvailV.sum() else JSONObject.NULL)
                })
            })
        }
        return out
    }

    fun buildFullReportJson(
        rustProfileJson: String,
        cameraReport: JSONObject,
        vfFps: Float,
        vfStats: FloatArray,
        rawPoolBytes: Int,
        rawPoolCount: Int,
        p010PoolBytes: Int = 0,
        rawPoolNativeCount: Int = rawPoolCount,
        preCapturedHwSnap: JSONObject? = null
    ): JSONObject {
        ensureLoadedOnWorker()
        val traceCopy = synchronized(lock) {
            traces.mapNotNull { t -> try { JSONObject(t.toString()) } catch (_: Throwable) { null } }
        }
        val sessionTraces = traceCopy.filter { it.optString("sessionId") == sessionId }
        val activeTraces = if (sessionTraces.isNotEmpty()) sessionTraces else traceCopy
        val aggScope = if (sessionTraces.isNotEmpty()) "current_session" else "all_history_fallback"
        val hwSnap = preCapturedHwSnap ?: readHardwareSnapshot(
            includeThermalZones = true,
            rawPoolBytes = rawPoolBytes,
            rawPoolCount = rawPoolCount,
            p010PoolBytes = p010PoolBytes,
            rawPoolNativeCount = rawPoolNativeCount,
            callerKey = "export"
        )
        val (agg, findings) = buildAggregatedAndFindings(activeTraces, hwSnap, aggScope)
        val aggByVariant = buildAggregatedByVariant(activeTraces)
        val (allAgg, _) = buildAggregatedAndFindings(traceCopy, hwSnap, "all_history")
        val rustObj = try { JSONObject(rustProfileJson) } catch (_: Throwable) { JSONObject().put("raw", rustProfileJson) }
        val tracesArr = JSONArray()
        for (t in traceCopy) tracesArr.put(t)
        return JSONObject().apply {
            put("schema", "rawstock-profiler-v22")
            put("sessionId", sessionId)
            put("versionName", appVersionName)
            put("versionCode", appVersionCode)
            put("aggregationScope", aggScope)
            put("currentSessionTracesCount", sessionTraces.size)
            put("generatedAtUtc", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
                timeZone = TimeZone.getTimeZone("UTC")
            }.format(Date()))
            put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE)
            put("sdkInt", Build.VERSION.SDK_INT)
            put("profilerMode", modeBadge(mode))
            put("hardwareSnapshot", hwSnap)
            put("idleBaseline", latestIdleBaseline ?: JSONObject.NULL)
            put("idleBaselineStatus", idleBaselineStatus)
            put("rustGpuProfile", rustObj)
            put("viewfinder", JSONObject().apply {
                put("fps", Math.round(vfFps * 10.0) / 10.0)
                put("frameTimeP50Ms", Math.round(vfStats.getOrElse(0) { 0f } * 100.0) / 100.0)
                put("frameTimeP95Ms", Math.round(vfStats.getOrElse(1) { 0f } * 100.0) / 100.0)
                put("frameTimeP99Ms", Math.round(vfStats.getOrElse(2) { 0f } * 100.0) / 100.0)
                put("frameTimeMaxMs", Math.round(vfStats.getOrElse(3) { 0f } * 100.0) / 100.0)
                put("ettrReadbackUs", Math.round(vfStats.getOrElse(4) { 0f } * 10.0) / 10.0)
            })
            put("aggregatedByMode", agg)
            put("aggregatedByVariant", aggByVariant)
            put("allHistoryAggregatedByMode", allAgg)
            put("bottleneckFindings", findings)
            put("cameraCapabilities", cameraReport)
            put("shotTracesCount", traceCopy.size)
            put("shotTraces", tracesArr)
        }
    }

    internal fun exportProfileJsonDetailed(report: JSONObject): ProfileDirMaintainer.WriteResult =
        writeLatestJsonExportDetailed(context, ProfileDirMaintainer.PREFIX_PROFILE, report)

    fun exportProfileJson(report: JSONObject): String {
        return exportProfileJsonDetailed(report).displayPath
    }

    fun buildSummarySnapshot(rawPoolBytes: Int = 0, rawPoolCount: Int = 0): JSONObject {
        ensureLoadedOnWorker()
        val traceCopy = synchronized(lock) {
            traces.mapNotNull { t -> try { JSONObject(t.toString()) } catch (_: Throwable) { null } }
        }
        val sessionTraces = traceCopy.filter { it.optString("sessionId") == sessionId }
        val activeTraces = if (sessionTraces.isNotEmpty()) sessionTraces else traceCopy
        val aggScope = if (sessionTraces.isNotEmpty()) "current_session" else "all_history_fallback"
        val hwSnap = readHardwareSnapshot(includeThermalZones = false, rawPoolBytes = rawPoolBytes, rawPoolCount = rawPoolCount, callerKey = "summary")
        val (agg, findings) = buildAggregatedAndFindings(activeTraces, hwSnap)
        return JSONObject().apply {
            put("sessionId", sessionId)
            put("aggregationScope", aggScope)
            put("traceCount", traceCopy.size)
            put("currentSessionTracesCount", sessionTraces.size)
            put("versionName", appVersionName)
            put("versionCode", appVersionCode)
            put("aggregatedByMode", agg)
            put("findings", findings)
        }
    }
}
