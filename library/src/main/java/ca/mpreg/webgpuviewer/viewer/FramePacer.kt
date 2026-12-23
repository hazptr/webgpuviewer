package ca.mpreg.webgpuviewer.viewer

import android.os.Build
import android.os.Looper
import android.view.Choreographer
import androidx.annotation.RequiresApi
import ca.mpreg.webgpuviewer.renderer.NativeWindow

/**
 * Decides when the frames of a moving page show: one display frame later than the display asks for them,
 * so one that takes longer than usual to draw is still on time.
 *
 * On the thread that made it, which has a [Looper].
 */
@RequiresApi(Build.VERSION_CODES.TIRAMISU)
internal class FramePacer private constructor() {
    private val choreographer = Choreographer.getInstance()

    /** From a frame's start to when the display expects it on screen, and one display frame. */
    private var leadNanos = 0L
    private var periodNanos = 0L

    // The run's own: a lead that changed under way would show as the hitch this is here to hide.
    private var runLeadNanos = 0L
    private var runPeriodNanos = 0L

    /** Whether the last frame [showAt] placed was of a moving page. */
    var pacing = false
        private set

    private var requested = false
    private val onVsync = Choreographer.VsyncCallback { data ->
        requested = false
        val timelines = data.frameTimelines
        val preferred = data.preferredFrameTimeline
        leadNanos = preferred.expectedPresentationTimeNanos - data.frameTimeNanos
        if (timelines.size > 1) {
            periodNanos = timelines[1].expectedPresentationTimeNanos - timelines[0].expectedPresentationTimeNanos
        }
    }

    /** Asks for the next frame's timing. Before waiting for that frame. */
    fun request() {
        if (requested) return
        requested = true
        choreographer.postVsyncCallback(onVsync)
    }

    /** When to show the frame started at [frameNanos], for [ca.mpreg.webgpuviewer.renderer.WebGpuRenderer.render]. */
    fun showAt(frameNanos: Long, moving: Boolean): Long {
        val started = moving && !pacing
        pacing = moving && leadNanos > 0 && periodNanos > 0 && frameNanos > 0
        if (!pacing) return NativeWindow.TIMESTAMP_AUTO
        if (started || kotlin.math.abs(runPeriodNanos - periodNanos) > periodNanos / 10) {
            runLeadNanos = leadNanos
            runPeriodNanos = periodNanos
        }
        // Half a frame early: shown at the first refresh past it, whichever way the clocks round.
        return frameNanos + runLeadNanos + runPeriodNanos / 2
    }

    companion object {
        /** Null where a frame can't be given a time: the viewer is a TextureView below API 34. */
        fun create(): FramePacer? =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && Looper.myLooper() != null) {
                FramePacer()
            } else {
                null
            }
    }
}
