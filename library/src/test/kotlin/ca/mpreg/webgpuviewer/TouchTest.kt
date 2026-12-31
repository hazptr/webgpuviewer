package ca.mpreg.webgpuviewer

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.input.pointer.AwaitPointerEventScope
import androidx.compose.ui.input.pointer.PointerEvent
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.PointerEventTimeoutCancellationException
import androidx.compose.ui.input.pointer.PointerId
import androidx.compose.ui.input.pointer.PointerInputChange
import androidx.compose.ui.input.pointer.PointerInputScope
import androidx.compose.ui.platform.ViewConfiguration
import androidx.compose.ui.unit.IntSize
import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.coroutines.Continuation
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.startCoroutine
import kotlin.coroutines.suspendCoroutine

/** What fingers do, one after the other. A [pause] is as long as the code waits; no clock runs. */
private class Fingers : PointerInputScope, AwaitPointerEventScope {
    private val events = ArrayDeque<PointerEvent?>()
    private var now = 0L
    private var held = emptyList<Offset>()

    fun down(vararg at: Pair<Int, Int>) = at.fold(held) { all, p -> (all + p.offset).also { send(it) } }

    /** Down again sooner than a finger can tap twice. */
    fun bounce(at: Pair<Int, Int>) = send(held + at.offset, after = 20)
    fun move(vararg to: Pair<Int, Int>) = send(to.map { it.offset })
    fun up() = send(held, pressed = false)

    /** As Compose passes on that the system took the touch: lifted and consumed, and nothing after it. */
    fun taken() = send(held, pressed = false, consumed = true)
    fun pause() = events.addLast(null)

    private val Pair<Int, Int>.offset get() = Offset(first.toFloat(), second.toFloat())

    private fun send(at: List<Offset>, pressed: Boolean = true, consumed: Boolean = false, after: Long = 50) {
        now += after
        events += PointerEvent(at.mapIndexed { i, place ->
            val before = held.getOrNull(i)
            PointerInputChange(
                PointerId(i.toLong()), now, place, pressed, now - after, before ?: place, before != null, consumed,
            )
        })
        held = if (pressed) at else emptyList()
    }

    /** What the viewers make of it all, the first touch stopping what moved if [isMoving]. */
    fun read(isMoving: Boolean = false): List<String> {
        var stoppedMotion = isMoving
        val read = mutableListOf<String>()
        val reading: suspend PointerInputScope.() -> Unit = {
            awaitEachTouch { first ->
                val firstDown = first.down
                val lift = if (first.isDrag) null else waitForCleanUp(firstDown.id, 300, SLOP)
                if (lift == null) {
                    read += if (isTouchOver) "nothing" else "drag"
                    return@awaitEachTouch null
                }
                val second = waitForDown(300)
                if (second == null) {
                    read += "tap"
                    return@awaitEachTouch null
                }
                val afterStop = first.stoppedMotion || stoppedMotion
                val kind = awaitSecondTouch(firstDown, lift, second, afterStop, 300, SLOP, 100f, 40)
                stoppedMotion = false
                read += when (kind) {
                    SecondTouch.Unrelated -> return@awaitEachTouch FirstTouch(second)
                    SecondTouch.Bounce -> return@awaitEachTouch FirstTouch(second, stoppedMotion = afterStop)
                    SecondTouch.Drag -> return@awaitEachTouch FirstTouch(second, isDrag = true)
                    SecondTouch.DoubleTap -> "double tap"
                    SecondTouch.DoubleTapDrag -> "double tap and drag"
                    SecondTouch.Taken -> "nothing"
                }
                null
            }
        }
        reading.startCoroutine(this, Continuation(EmptyCoroutineContext) { it.getOrThrow() })
        return read
    }

    /** How much they scale by. */
    fun zoom(): Float {
        val pinch = PinchZoom(slop = 2 * SLOP, nearSpan = 170f)
        return events.fold(1f) { scale, event -> scale * pinch.of(event!!) }
    }

    override lateinit var currentEvent: PointerEvent

    override suspend fun awaitPointerEvent(pass: PointerEventPass): PointerEvent {
        if (events.isEmpty()) suspendCoroutine<Unit> { }
        currentEvent = events.removeFirst() ?: throw PointerEventTimeoutCancellationException(300)
        return currentEvent
    }

    override suspend fun <T> withTimeout(timeMillis: Long, block: suspend AwaitPointerEventScope.() -> T): T = block()

    override suspend fun <T> withTimeoutOrNull(timeMillis: Long, block: suspend AwaitPointerEventScope.() -> T): T? =
        throw UnsupportedOperationException()

    override suspend fun <R> awaitPointerEventScope(block: suspend AwaitPointerEventScope.() -> R): R = block()

    override val density = 1f
    override val fontScale = 1f
    override val size = IntSize(400, 900)
    override val extendedTouchPadding = Size.Zero
    override var interceptOutOfBoundsChildEvents = false
    override val viewConfiguration: ViewConfiguration get() = throw UnsupportedOperationException()

    companion object {
        const val SLOP = 8f
    }
}

class TouchTest {
    private fun fingers(act: Fingers.() -> Unit) = Fingers().apply(act)

    @Test
    fun `a touch the system takes is over, and the next one is its own`() {
        val home = fingers {
            down(200 to 895)
            move(200 to 890)
            taken()
            down(200 to 500)
            move(200 to 400)
            up()
        }
        assertEquals(listOf("nothing", "drag"), home.read())
        val afterTap = fingers {
            down(200 to 895)
            up()
            down(200 to 895)
            taken()
        }
        assertEquals(listOf("nothing"), afterTap.read())
    }

    @Test
    fun `a scroll after the edge was brushed is a scroll`() {
        val fingers = fingers {
            down(2 to 700)
            up()
            down(250 to 500)
            move(250 to 400)
            up()
        }
        assertEquals(listOf("drag"), fingers.read())
    }

    @Test
    fun `a swipe after a touch that stopped the strip scrolls on, and two taps still zoom`() {
        val swipe = fingers {
            down(200 to 700)
            up()
            down(200 to 700)
            move(200 to 600)
            up()
        }
        assertEquals(listOf("drag"), swipe.read(isMoving = true))
        val twice = fingers {
            down(200 to 700)
            up()
            down(200 to 700)
            up()
            pause()
        }
        assertEquals(listOf("double tap"), twice.read(isMoving = true))
    }

    @Test
    fun `a stop that bounces is still a stop for the swipe after it`() {
        val fingers = fingers {
            down(200 to 700)
            up()
            bounce(200 to 700)
            up()
            down(200 to 700)
            move(200 to 600)
            up()
        }
        assertEquals(listOf("drag"), fingers.read(isMoving = true))
    }

    @Test
    fun `a thumb that shows as two contacts scrolls without a zoom`() {
        val fingers = fingers {
            down(380 to 500, 380 to 510)
            move(380 to 450, 380 to 470)
            move(380 to 400, 380 to 412)
            up()
        }
        assertEquals(1f, fingers.zoom(), 0f)
    }

    @Test
    fun `two fingers scale as they part, and two taps are a double tap`() {
        val far = fingers {
            down(200 to 300, 200 to 500)
            move(200 to 298, 200 to 502)
            move(200 to 200, 200 to 600)
            up()
        }
        assertEquals(2f, far.zoom(), 0.001f)
        val fromNear = fingers {
            down(200 to 400, 200 to 460)
            move(200 to 390, 200 to 470)
            move(200 to 310, 200 to 550)
            up()
        }
        assertEquals(4f, fromNear.zoom(), 0.001f)
        val twice = fingers {
            down(200 to 500)
            up()
            down(210 to 520)
            up()
            pause()
        }
        assertEquals(listOf("double tap"), twice.read())
        val dragged = fingers {
            down(200 to 500)
            up()
            down(210 to 520)
            move(210 to 600)
            up()
        }
        assertEquals(listOf("double tap and drag"), dragged.read())
    }
}
