package dev.rawstock.cam

import android.util.Log
import java.io.File

/** Atomic temp-then-rename file helper used by capture diags, profiler traces, and user LUTs. */
object AtomicFileWriter {
    private const val TAG = "RawstockAtomicIO"

    fun writeText(target: File, content: String): Boolean {
        val parent = target.parentFile ?: return false
        if (!parent.exists() && !parent.mkdirs()) {
            Log.w(TAG, "mkdirs failed: ${parent.absolutePath}")
            return false
        }
        val tmp = File(parent, "${target.name}.tmp")
        return try {
            tmp.writeText(content)
            if (!tmp.renameTo(target)) {
                if (target.exists() && !target.delete()) {
                    Log.w(TAG, "failed to replace existing file: ${target.name}")
                }
                if (!tmp.renameTo(target)) {
                    target.writeText(content)
                    tmp.delete()
                }
            }
            true
        } catch (e: Exception) {
            Log.w(TAG, "writeText failed for ${target.name}: ${e.message}")
            try { tmp.delete() } catch (_: Exception) {}
            false
        }
    }

    fun writeBytes(target: File, data: ByteArray): Boolean {
        val parent = target.parentFile ?: return false
        if (!parent.exists() && !parent.mkdirs()) {
            Log.w(TAG, "mkdirs failed: ${parent.absolutePath}")
            return false
        }
        val tmp = File(parent, "${target.name}.tmp")
        return try {
            tmp.writeBytes(data)
            if (!tmp.renameTo(target)) {
                if (target.exists() && !target.delete()) {
                    Log.w(TAG, "failed to replace existing file: ${target.name}")
                }
                if (!tmp.renameTo(target)) {
                    target.writeBytes(data)
                    tmp.delete()
                }
            }
            true
        } catch (e: Exception) {
            Log.w(TAG, "writeBytes failed for ${target.name}: ${e.message}")
            try { tmp.delete() } catch (_: Exception) {}
            false
        }
    }

    fun readTextOrNull(target: File): String? {
        if (!target.exists()) return null
        return try {
            target.readText()
        } catch (e: Exception) {
            Log.w(TAG, "readText failed for ${target.name}: ${e.message}")
            null
        }
    }

    fun deleteQuietly(target: File) {
        try {
            if (target.exists()) target.delete()
            val tmp = File(target.parentFile, "${target.name}.tmp")
            if (tmp.exists()) tmp.delete()
        } catch (e: Exception) {
            Log.w(TAG, "deleteQuietly failed for ${target.name}: ${e.message}")
        }
    }
}
