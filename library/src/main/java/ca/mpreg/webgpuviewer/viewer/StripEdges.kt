package ca.mpreg.webgpuviewer.viewer

import kotlin.math.abs
import kotlin.math.ceil

/**
 * Where a page of a strip starts and ends on screen, in whole pixels. A page's end is worked out as the start of
 * the one below it, so the two meet whichever way each is drawn. Left as they come, both ends carry their own
 * rounding error, and a pixel whose centre falls between them shows the background.
 */
internal class StripEdges(val top: Float, val bottom: Float) {
    companion object {
        /** Furthest a page's drawn end may be from its edge and still be moved there; a smaller level is a texel short. */
        private const val REACH = 1.5f

        /** [docY] below a document origin at [anchorY], a whole pixel, on screen at [scale]. */
        fun at(anchorY: Float, scale: Float, docY: Float): Float = anchorY + ceil(scale * docY - 0.5f)

        /** Without a gap below the page, [docBottom] must be the very number the next page has for its top. */
        fun of(anchorY: Float, scale: Float, docTop: Float, docBottom: Float) =
            StripEdges(at(anchorY, scale, docTop), at(anchorY, scale, docBottom))
    }

    /** [y], a drawn image's top, or this page's top if that is where it belongs. */
    fun snapTop(y: Float): Float = if (abs(y - top) < REACH) top else y

    fun snapBottom(y: Float): Float = if (abs(y - bottom) < REACH) bottom else y
}
