package ca.mpreg.webgpuviewer.renderer

import androidx.webgpu.GPUSurface
import androidx.webgpu.GPUSurfaceTexture

/**
 * What androidx.webgpu leaves out for a window.
 *
 * [release] releases the window reference that androidx.webgpu's `windowFromSurface` hands out. It is
 * `ANativeWindow_fromSurface` underneath, whose reference the caller owns, and nothing in androidx
 * or Dawn releases it: every surface kept its window, buffer queue and GPU buffers for good.
 */
internal object NativeWindow {
    init {
        System.loadLibrary("resize")
    }

    external fun release(window: Long)

    /**
     * The [System.nanoTime] every buffer queued from now on shows at, or as soon after as it is ready;
     * [TIMESTAMP_AUTO] for at once. False if the window doesn't take one.
     */
    external fun setTimestamp(window: Long, nanos: Long): Boolean

    /**
     * [GPUSurface.getCurrentTexture], which waits while no buffer is free. A garbage collection during its own call
     * stops the app until that wait ends, and in a TextureView the main thread is what frees a buffer: both stood
     * still until the wait timed out after 4 s.
     */
    external fun currentTexture(surface: GPUSurface): GPUSurfaceTexture

    /** [GPUSurface.present], which can wait too; see [currentTexture]. */
    external fun present(surface: GPUSurface)

    const val TIMESTAMP_AUTO = Long.MIN_VALUE
}
