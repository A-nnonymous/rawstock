package dev.rawstock.cam

import android.app.Activity
import android.util.Log
import java.util.concurrent.ExecutorService
import java.util.concurrent.RejectedExecutionException

/** Small zero-dependency dispatch & logging helpers replacing silent empty catches. */
object UiDispatch {
    inline fun safeCall(tag: String, label: String, block: () -> Unit) {
        try {
            block()
        } catch (e: Exception) {
            Log.w(tag, "$label failed: ${e.message}")
        }
    }

    inline fun <T> safeGet(tag: String, label: String, fallback: T, block: () -> T): T {
        return try {
            block()
        } catch (e: Exception) {
            Log.w(tag, "$label failed: ${e.message}")
            fallback
        }
    }

    fun postUiIfAlive(activity: Activity, block: () -> Unit) {
        if (activity.isFinishing || activity.isDestroyed) return
        activity.runOnUiThread {
            if (!activity.isFinishing && !activity.isDestroyed) {
                block()
            }
        }
    }

    fun runIoSafe(exec: ExecutorService, tag: String, label: String, block: () -> Unit) {
        if (exec.isShutdown) return
        try {
            exec.execute {
                try {
                    block()
                } catch (t: Throwable) {
                    Log.e(tag, "$label failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }
        } catch (e: RejectedExecutionException) {
            Log.w(tag, "$label rejected (executor shutting down)")
        }
    }
}

internal fun Double.finiteOr(fallback: Double): Double = if (this.isFinite()) this else fallback

internal fun stringifyMeta(v: Any?): String {
    val raw = when (v) {
        null -> "null"
        is IntArray -> v.joinToString(",", "[", "]")
        is ByteArray -> v.joinToString(",", "[", "]") { it.toInt().toString() }
        is LongArray -> v.joinToString(",", "[", "]")
        is FloatArray -> v.joinToString(",", "[", "]")
        is DoubleArray -> v.joinToString(",", "[", "]")
        is BooleanArray -> v.joinToString(",", "[", "]")
        is Array<*> -> v.joinToString(",", "[", "]") { it?.toString() ?: "null" }
        else -> v.toString()
    }
    return if (raw.length > 200) raw.take(200) + "…" else raw
}
