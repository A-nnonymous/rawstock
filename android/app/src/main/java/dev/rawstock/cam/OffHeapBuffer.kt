package dev.rawstock.cam

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Deterministic off-heap native-backed direct [ByteBuffer] wrapper.
 *
 * On Android ART, `ByteBuffer.allocateDirect()` reserves backing storage inside ART's
 * non-movable Java heap space (counting straight against the 256 MiB `maxMemory()` limit!).
 * Allocating RAW/P010 pool buffers via Rust `alloc_zeroed(align=64)` + `NewDirectByteBuffer`
 * keeps Java heap usage flat (~15 MiB) and returns pages immediately on [close].
 */
internal class OffHeapBuffer private constructor(
    val buffer: ByteBuffer,
    private val nativeOwned: Boolean
) {
    private val closed = AtomicBoolean(false)

    val capacity: Int get() = buffer.capacity()
    val isNativeOwned: Boolean get() = nativeOwned
    fun isClosed(): Boolean = closed.get()

    init {
        buffer.order(ByteOrder.nativeOrder())
    }

    fun close() {
        if (nativeOwned && closed.compareAndSet(false, true)) {
            try {
                NativeBridge.freeOffHeapBuffer(buffer)
            } catch (t: Throwable) {
                android.util.Log.w("OffHeapBuffer", "freeOffHeapBuffer failed: ${t.message}")
            }
        }
    }

    companion object {
        private const val MAX_BYTES = 96 * 1024 * 1024

        /** Allocates [bytes] strictly off-heap (zero-initialized). Returns `null` on OOM or invalid size. */
        fun allocate(bytes: Int): OffHeapBuffer? {
            if (bytes <= 0 || bytes > MAX_BYTES) return null
            return try {
                val bb = NativeBridge.allocOffHeapBuffer(bytes) ?: return null
                if (!bb.isDirect || bb.capacity() < bytes) {
                    try { NativeBridge.freeOffHeapBuffer(bb) } catch (_: Throwable) {}
                    return null
                }
                bb.clear()
                OffHeapBuffer(bb, nativeOwned = true)
            } catch (_: UnsatisfiedLinkError) {
                try {
                    OffHeapBuffer(ByteBuffer.allocateDirect(bytes), nativeOwned = false)
                } catch (_: OutOfMemoryError) {
                    null
                }
            }
        }

        /** Allocates and eagerly touches one byte per 4 KiB page to avoid copy-path page faults. */
        fun allocatePrefaulted(bytes: Int): OffHeapBuffer? {
            val buf = allocate(bytes) ?: return null
            return try {
                val bb = buf.buffer
                var off = 0
                while (off < bytes) {
                    bb.put(off, 0)
                    off += 4096
                }
                bb.put(bytes - 1, 0)
                bb.clear()
                buf
            } catch (t: Throwable) {
                buf.close()
                throw t
            }
        }

        fun wrapFallbackDirect(bb: ByteBuffer): OffHeapBuffer = OffHeapBuffer(bb, nativeOwned = false)
    }
}
