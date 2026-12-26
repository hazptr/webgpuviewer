package ca.mpreg.webgpuviewer.viewer

import ca.mpreg.webgpuviewer.renderer.Image
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.round
import kotlin.random.Random

class StripEdgesTest {
    private val screens = listOf(1080 to 2280, 1080 to 2424, 1220 to 2712, 1280 to 2856, 1344 to 2992, 1440 to 3120)
    private val images = listOf(
        800 to 420, 800 to 529, 800 to 1000, 800 to 937, 720 to 533, 1080 to 701, 1600 to 901, 690 to 1001, 3000 to 4097,
    )

    private class Drawn(val width: Int, val height: Int, val docTop: Float, val slot: Float)

    /** Every pair of neighbours of a strip, at scales from well zoomed out to well in, and scrolled anywhere. */
    private fun eachSeam(check: (above: Drawn, below: Drawn, scale: Float, anchorY: Float, screenWidth: Int) -> Unit) {
        val random = Random(4)
        for ((width, height) in screens) {
            repeat(4000) {
                val scale = if (it % 8 == 0) 1f else 0.3f + random.nextFloat() * 3.7f
                // The document goes on over chapters, and a float has less left for fractions the further it is.
                var docTop = random.nextInt(400_000) * random.nextFloat()
                val pages = List(3) {
                    val (w, h) = images.random(random)
                    Drawn(w, h, docTop, h * (width.toFloat() / w)).also { docTop += it.slot }
                }
                val camera = pages[0].docTop + random.nextFloat() * 3000
                val anchorY = round(height / 2f - scale * camera)
                pages.zipWithNext { above, below -> check(above, below, scale, anchorY, width) }
            }
        }
    }

    private fun edges(page: Drawn, scale: Float, anchorY: Float) =
        StripEdges.of(anchorY, scale, page.docTop, page.docTop + page.slot)

    /** Where the fast path puts [page] by itself: centred on its slot, from a level that may be a texel short. */
    private fun fast(page: Drawn, scale: Float, anchorY: Float, screenWidth: Int): Image.Placement {
        val pageScale = scale * screenWidth / page.width
        val level = floor(kotlin.math.log2(1 / pageScale)).toInt().coerceAtLeast(0)
        val texels = floor(page.height / (1 shl level).toFloat())
        val texel = pageScale * (1 shl level)
        val centre = anchorY + scale * (page.docTop + 0.5f * page.slot)
        return Image.Placement(
            0f, centre - texel * texels / 2f, scale * screenWidth, texel * texels,
            0f, 0f, page.width.toFloat(), texels, page.width.toFloat(), texels,
        )
    }

    @Test
    fun `pages meet on a whole pixel at every scale and position`() {
        eachSeam { above, below, scale, anchorY, _ ->
            val bottom = edges(above, scale, anchorY).bottom
            assertEquals(bottom, edges(below, scale, anchorY).top, 0f)
            assertEquals(round(bottom), bottom, 0f)
        }
    }

    @Test
    fun `a page drawn without tiles fills the same pixels`() {
        eachSeam { above, below, scale, anchorY, width ->
            val seam = edges(above, scale, anchorY).bottom
            val a = fast(above, scale, anchorY, width).meeting(edges(above, scale, anchorY), first = true, last = true)
            val b = fast(below, scale, anchorY, width).meeting(edges(below, scale, anchorY), first = true, last = true)
            // Nothing covers a row of pixels between them: those whose centre neither reaches.
            assertTrue(ceil(b.dstTop - 0.5f) <= ceil(a.dstTop + a.dstHeight - 0.5f))
            assertEquals(seam, a.dstTop + a.dstHeight, 0.05f)
            assertEquals(seam, b.dstTop, 0.05f)
        }
    }

    @Test
    fun `a page hardly moves or changes size`() {
        eachSeam { above, _, scale, anchorY, _ ->
            val edges = edges(above, scale, anchorY)
            assertTrue(abs(edges.top - (anchorY + scale * above.docTop)) <= 0.55f)
            assertTrue(abs(edges.bottom - edges.top - scale * above.slot) <= 1.1f)
        }
    }

    @Test
    fun `with a gap only the gap is between them`() {
        val gap = 57f
        for (scale in listOf(0.5f, 1f, 1.37f, 3f)) {
            val above = StripEdges.of(100f, scale, 0f, 714.15f)
            val below = StripEdges.of(100f, scale, 714.15f + gap, 1614.15f + gap)
            assertEquals(scale * gap, below.top - above.bottom, 1f)
        }
    }

    @Test
    fun `an image that ends elsewhere on its page stays there`() {
        val edges = StripEdges(100f, 800f)
        assertEquals(140f, edges.snapTop(140f), 0f)
        assertEquals(700f, edges.snapBottom(700f), 0f)
    }
}
