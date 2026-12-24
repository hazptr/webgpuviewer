package ca.mpreg.webgpuviewer.viewer

import android.annotation.SuppressLint
import android.os.Build
import android.os.Looper
import android.view.Choreographer
import ca.mpreg.webgpuviewer.renderer.NativeWindow
import kotlin.math.abs

/**
 * Decides when the frames of a moving page show: one display frame later than the display asks for them,
 * so one that takes longer than usual to draw is still on time.
 *
 * On the thread that made it, which has a [Looper]. Only made where the platform has what it uses, see [create].
 */
@SuppressLint("NewApi")
internal class FramePacer private constructor() {
    private val choreographer = Choreographer.getInstance()

    /** From a frame's start to when the display expects it on screen, and one display frame. */
    private var leadNanos = 0L
    private var periodNanos = 0L

    // A frame started late reports a longer lead, so the shortest of the last few is the display's.
    private val leads = ArrayDeque<Long>()

    // The run's own: one that changed under way would show as the hitch this is here to hide.
    private var runLeadNanos = 0L
    private var runPeriodNanos = 0L

    private var lastFrameNanos = 0L

    /** Whether the last frame [showAt] placed was of a moving page. */
    var pacing = false
        private set

    private var requested = false
    private val onVsync = Choreographer.VsyncCallback { data ->
        requested = false
        val timelines = data.frameTimelines
        val preferred = data.preferredFrameTimeline
        val lead = preferred.expectedPresentationTimeNanos - data.frameTimeNanos
        val period = if (timelines.size > 1) {
            timelines[1].expectedPresentationTimeNanos - timelines[0].expectedPresentationTimeNanos
        } else {
            periodNanos
        }
        if (abs(period - periodNanos) > periodNanos / 10) leads.clear()
        periodNanos = period
        if (lead > 0) {
            if (leads.size == RECENT_LEADS) leads.removeFirst()
            leads.addLast(lead)
        }
        leadNanos = leads.minOrNull() ?: 0L
    }

    /** Asks for the next frame's timing. Before waiting for that frame. */
    fun request() {
        if (requested) return
        requested = true
        choreographer.postVsyncCallback(onVsync)
    }

    /**
     * When to show the frame started at [frameNanos], for [ca.mpreg.webgpuviewer.renderer.WebGpuRenderer.render].
     *
     * With [handover] the first of a run shows as soon as it can: it takes over a composed page from the
     * window, which drops that page without waiting. The first at rest still waits its turn, not to replace
     * the one before.
     */
    fun showAt(frameNanos: Long, moving: Boolean, handover: Boolean): Long {
        val running = pacing && frameNanos - lastFrameNanos < RUN_GAP_NANOS
        lastFrameNanos = frameNanos
        pacing = moving && leadNanos > 0 && periodNanos > 0 && frameNanos > 0
        if (!running && (!pacing || handover)) return NativeWindow.TIMESTAMP_AUTO
        if (pacing && (!running || runLeadNanos == 0L || abs(runPeriodNanos - periodNanos) > periodNanos / 10)) {
            runLeadNanos = leadNanos
            runPeriodNanos = periodNanos
        }
        // Half a frame early: shown at the first refresh past it, whichever way the clocks round.
        return frameNanos + runLeadNanos + runPeriodNanos / 2
    }

    companion object {
        /** Longer without a frame, and the page was at rest. */
        private const val RUN_GAP_NANOS = 100_000_000L

        private const val RECENT_LEADS = 8

        /** Null where a frame can't be given a time: the viewer is a TextureView below API 34. */
        fun create(): FramePacer? =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && Looper.myLooper() != null) {
                FramePacer()
            } else {
                null
            }
    }
}
