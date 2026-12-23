package ca.mpreg.webgpuviewer.viewer

import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.ByteBuffer

class FrameChangesTest {
    private val width = 10
    private val height = 100

    /** What a decoder's buffer may hold past the frame. */
    private val spare = 400

    /** A blank frame with the pixel at each of [rows] set. */
    private fun frame(vararg rows: Int): ByteBuffer =
        ByteBuffer.allocateDirect(width * height * 4 + spare).apply { rows.forEach { putInt(it * width * 4, 1) } }

    @Test
    fun `the first two frames are whole`() {
        val changes = FrameChanges(width, height, 4)
        assertEquals(0 to height, changes.nextRows(frame()))
        assertEquals(0 to height, changes.nextRows(frame()))
        assertEquals(0 to 0, changes.nextRows(frame()))
    }

    @Test
    fun `rows compare with the frame before last`() {
        val changes = FrameChanges(width, height, 4)
        changes.nextRows(frame(0))
        changes.nextRows(frame(40))
        assertEquals(0 to 64, changes.nextRows(frame(40)))
        assertEquals(96 to height, changes.nextRows(frame(40, 99)))
        assertEquals(0 to 0, changes.nextRows(frame(40)))
    }

    @Test
    fun `every image ends up holding the frame it shows`() {
        val changes = FrameChanges(width, height, 4)
        val images = Array(2) { ByteArray(width * height * 4) }
        val random = java.util.Random(1)
        repeat(50) { n ->
            val next = frame(*IntArray(random.nextInt(3)) { random.nextInt(height) })
            val (top, bottom) = changes.nextRows(next)
            next.duplicate().apply { position(top * width * 4) }.get(images[n % 2], top * width * 4, (bottom - top) * width * 4)
            assertEquals(next.duplicate().limit(width * height * 4), ByteBuffer.wrap(images[n % 2]))
        }
    }
}
