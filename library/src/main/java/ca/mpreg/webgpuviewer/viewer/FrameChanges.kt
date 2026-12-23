package ca.mpreg.webgpuviewer.viewer

import android.graphics.Rect
import java.nio.ByteBuffer
import java.util.zip.CRC32

/**
 * Finds what an animation's frame has to upload into an image last written two frames earlier, the
 * other of the two that [ImagePage.ImageSingle.animate] swaps. Frames are [width] x [height].
 */
internal class FrameChanges(private val width: Int, private val height: Int) {
    private val bands = (height + BAND_ROWS - 1) / BAND_ROWS
    private var previous: LongArray? = null
    private var beforePrevious: LongArray? = null

    /** The rows of [pixels] that differ from the frame before last; all of them until there is one. */
    fun next(pixels: ByteBuffer): Rect {
        val (top, bottom) = nextRows(pixels)
        return Rect(0, top, width, bottom)
    }

    internal fun nextRows(pixels: ByteBuffer): Pair<Int, Int> {
        // Either texel size: 8-bit, or half-float.
        val rowBytes = pixels.capacity() / height
        val view = pixels.duplicate()
        val crc = CRC32()
        val sums = LongArray(bands) { band ->
            view.limit(minOf((band + 1) * BAND_ROWS, height) * rowBytes).position(band * BAND_ROWS * rowBytes)
            crc.reset()
            crc.update(view)
            crc.value
        }
        val old = beforePrevious
        beforePrevious = previous
        previous = sums
        if (old == null) return 0 to height
        val first = sums.indices.firstOrNull { sums[it] != old[it] } ?: return 0 to 0
        val last = sums.indices.last { sums[it] != old[it] }
        return first * BAND_ROWS to minOf((last + 1) * BAND_ROWS, height)
    }

    private companion object {
        const val BAND_ROWS = 32
    }
}
