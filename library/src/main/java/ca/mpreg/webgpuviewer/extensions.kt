package ca.mpreg.webgpuviewer

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.util.TypedValue
import android.view.Display
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroidSize
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.runtime.Composable
import androidx.compose.ui.MotionDurationScale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.AwaitPointerEventScope
import androidx.compose.ui.input.pointer.PointerEvent
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.PointerEventTimeoutCancellationException
import androidx.compose.ui.input.pointer.PointerId
import androidx.compose.ui.input.pointer.PointerInputChange
import androidx.compose.ui.input.pointer.PointerInputScope
import androidx.compose.ui.input.pointer.changedToUp
import androidx.compose.ui.platform.LocalContext
import kotlin.math.abs

/** The activity this context belongs to, through any wrappers. */
internal fun Context.findActivity(): Activity? {
    var context: Context? = this
    while (context != null) {
        if (context is Activity) return context
        context = (context as? ContextWrapper)?.baseContext
    }
    return null
}

internal object NormalMotionDurationScale : MotionDurationScale {
    override val scaleFactor: Float = 1f
}

suspend fun AwaitPointerEventScope.waitForCleanUp(
    pointerId: PointerId, timeout: Long, touchSlop: Float
): PointerEvent? = try {
    withTimeout(timeout) {
        var acc = Offset.Zero

        while (true) {
            val event = awaitPointerEvent()

            if (event.changes.any { it.isConsumed }) {
                return@withTimeout null
            }

            val change = event.changes.firstOrNull { it.id == pointerId } ?: return@withTimeout null

            if (event.changes.any { it.id != pointerId && it.pressed }) {
                return@withTimeout null
            }

            acc += event.calculatePan()
            if (acc.getDistance() > touchSlop) {
                return@withTimeout null
            }
            if (change.changedToUp()) {
                return@withTimeout event
            }
        }
    }
} catch (e: PointerEventTimeoutCancellationException) {
    null
} as PointerEvent?

suspend fun AwaitPointerEventScope.waitForDown(timeout: Long) = try {
    withTimeout(timeout) {
        var down = awaitPointerEvent().changes.firstOrNull { it.pressed }
        while (down == null) {
            down = awaitPointerEvent().changes.firstOrNull { it.pressed }
        }
        down
    }
} catch (e: PointerEventTimeoutCancellationException) {
    null
}

/** No finger is down: they lifted, or the system took the touch for itself, which it says once and never again. */
internal val AwaitPointerEventScope.isTouchOver: Boolean
    get() = currentEvent.changes.none { it.pressed }

/** A touch a gesture begins with: already past the slop if it [isDrag], or the bounce of one that [stoppedMotion]. */
internal class FirstTouch(
    val down: PointerInputChange, val isDrag: Boolean = false, val stoppedMotion: Boolean = false
)

/** [awaitEachGesture], where [block] can give back a touch already down for the next gesture to begin with. */
internal suspend fun PointerInputScope.awaitEachTouch(
    block: suspend AwaitPointerEventScope.(first: FirstTouch) -> FirstTouch?
) = awaitEachGesture {
    var first = FirstTouch(awaitFirstDown(pass = PointerEventPass.Initial))
    while (true) first = block(first) ?: break
}

/** What a touch soon after another one is, a [Bounce] being so soon that it is still the same touch. */
internal enum class SecondTouch { DoubleTap, DoubleTapDrag, Drag, Bounce, Unrelated, Taken }

/**
 * Tells what [secondDown] becomes, after the touch that began with [firstDown] and ended at [lift]: near it and not too
 * soon it makes a double tap, as Android's GestureDetector has it. If the first one [stoppedMotion], a drag after it
 * scrolls on: Android zooms there, but fast scrolling is made of just these two.
 */
internal suspend fun AwaitPointerEventScope.awaitSecondTouch(
    firstDown: PointerInputChange, lift: PointerEvent, secondDown: PointerInputChange, stoppedMotion: Boolean,
    timeout: Long, touchSlop: Float, doubleTapSlop: Float, minTime: Long,
): SecondTouch = when {
    (secondDown.position - firstDown.position).getDistance() >= doubleTapSlop -> SecondTouch.Unrelated
    secondDown.uptimeMillis - lift.changes[0].uptimeMillis < minTime -> SecondTouch.Bounce
    waitForCleanUp(secondDown.id, timeout, touchSlop) != null -> SecondTouch.DoubleTap
    isTouchOver -> SecondTouch.Taken
    stoppedMotion -> SecondTouch.Drag
    else -> SecondTouch.DoubleTapDrag
}

/**
 * How much the fingers scale by. Nearer than [nearSpan], two contacts can be one thumb laid flat, and the little they
 * shift is a lot beside how near they are: they scale once their distance has changed by [slop].
 */
internal class PinchZoom(private val slop: Float, private val nearSpan: Float) {
    /** As Android's ScaleGestureDetector, but for scaling at once from its least span on, not only from there. */
    constructor(context: Context, touchSlop: Float) : this(
        slop = touchSlop * 2,
        // config_minScalingSpan, which can be asked for from API 29 on
        nearSpan = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_MM, 27f, context.resources.displayMetrics),
    )

    private var startSpan = 0f
    private var scaling = false

    /** To call with every event of a gesture. */
    fun of(event: PointerEvent): Float {
        val span = event.calculateCentroidSize() * 2
        if (span == 0f) {
            startSpan = 0f
            scaling = false
            return 1f
        }
        if (startSpan == 0f) startSpan = event.calculateCentroidSize(useCurrent = false) * 2
        if (!scaling) scaling = span >= nearSpan || abs(span - startSpan) > slop
        return if (scaling) event.calculateZoom() else 1f
    }
}

fun Float.orZero(): Float = if (this.isNaN()) 0f else this

fun Float.closeTo(x: Float, eps: Float = 0.0001f): Boolean = abs(this - x) < eps

/**
 * The fastest rate the display runs at in its current resolution. Not the current rate: an adaptive
 * display idles slow, and is there when a viewer opens. Null if it reports none.
 */
internal fun Display.maxRefreshRate(): Float? {
    val current = mode
    return supportedModes
        .filter { it.physicalWidth == current.physicalWidth && it.physicalHeight == current.physicalHeight }
        .maxOfOrNull { it.refreshRate }
        ?.takeIf { it > 0f }
}

@Composable
fun RequestMaxRefreshRate() {
    val activity = LocalContext.current as? Activity
    activity?.window?.let { window ->
        val layoutParams = window.attributes

        val display = activity.windowManager.defaultDisplay
        val supportedModes = display.supportedModes

        val maxMode = supportedModes.maxByOrNull { it.refreshRate }

        if (maxMode != null) {
            layoutParams.preferredDisplayModeId = maxMode.modeId
            window.attributes = layoutParams
        }
    }
}
