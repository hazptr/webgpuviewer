package ca.mpreg.webgpuviewer.renderer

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

    const val TIMESTAMP_AUTO = Long.MIN_VALUE
}
