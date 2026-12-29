package ca.mpreg.webgpuviewer.renderer

import androidx.webgpu.GPUCommandEncoder
import androidx.webgpu.GPUPassTimestampWrites
import androidx.webgpu.GPUTextureView
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BlockAlignmentTest {
    private fun filter(width: String, extra: String = "") = ImageFilterWgsl(
        """
//!HALO 3
//!BIND HOOKED
//!WIDTH $width
//!HEIGHT $width
$extra
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var o: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
"""
    )

    private fun halo(vararg filters: ImageFilter) =
        alignedHalo(3, filters.map { it.scale(1f) }, filters.map { it.grid(1f) })

    @Test
    fun maxGridIsTheSmallestBlock() {
        assertEquals(MAX_GRID, BLOCK_SIZES.first())
        assertTrue(BLOCK_SIZES.all { it % MAX_GRID == 0 })
    }

    @Test
    fun grids() {
        assertEquals(1, gridOf(2048, 1024))
        assertEquals(2, gridOf(1536, 1024))
        assertEquals(4, gridOf(1280, 1024))
        assertEquals(64, gridOf(16, 1024))
        assertEquals(1, gridOf(1365, 1024))
    }

    @Test
    fun fixedOffsetsAreNotFractions() {
        val inner = filter("HOOKED.w 16 -").grid(1f)
        assertEquals(1, inner)
    }

    @Test
    fun wholeScalesKeepTheirHalo() {
        assertEquals(3, halo(filter("HOOKED.w")))
        assertEquals(3, halo(filter("HOOKED.w 2 *")))
        assertEquals(3, halo(filter("HOOKED.w 3 *")))
    }

    @Test
    fun fractionsGrowTheHalo() {
        assertEquals(4, halo(filter("HOOKED.w 1.5 *")))
        assertEquals(4, halo(filter("HOOKED.w 1.25 *")))
        assertEquals(4, halo(filter("HOOKED.w 0.5 *")))
        assertEquals(64, halo(filter("HOOKED.w 65 * 64 /")))
        assertEquals(64, halo(filter("HOOKED.w 64 /")))
        assertEquals(4, halo(filter("HOOKED.w 1.5 *"), filter("HOOKED.w 1.5 *")))
        assertEquals(3, halo(filter("HOOKED.w 2 *"), filter("HOOKED.w 1.5 *")))
    }

    @Test
    fun unalignedScalesAreRejected() {
        assertNull(halo(filter("HOOKED.w 4 * 3 /")))
        assertNull(halo(filter("HOOKED.w 1.2 *")))
        assertNull(halo(filter("HOOKED.w 128 /")))
        assertNull(halo(filter("HOOKED.w 65 * 64 /"), filter("HOOKED.w 1.5 *")))
    }

    @Test
    fun alignedBlocksComeOutWhole() {
        for (n in 1..256) {
            val scale = n / 64f
            val grid = gridOf(n * 16, 1024)
            for (halo in 0..70) {
                val grown = alignedHalo(halo, listOf(scale), listOf(grid))!!
                assertTrue(grown in halo until halo + MAX_GRID)
                for (block in BLOCK_SIZES) {
                    assertEquals(0f, (block + 2 * grown) * scale % 1f, 0f)
                    assertEquals(0f, grown * scale % 1f, 0f)
                }
            }
        }
    }

    @Test
    fun scaleFollowsThePage() {
        val f = filter("HOOKED.w 4800 64 * PAGE.w / * 64 /", "//!WHEN PAGE.w 4000 <")
        assertTrue(f.usesPage)
        assertEquals(3f, f.scale(1f, PageSize(1600, 2400)), 0f)
        assertEquals(1.5f, f.scale(1f, PageSize(3200, 4800)), 0f)
        assertEquals(2, f.grid(1f, PageSize(3200, 4800)))
        assertEquals(1, f.grid(1f, PageSize(1600, 2400)))
        assertEquals(96, f.outputSize(64, 1f, PageSize(3200, 4800)))
        assertEquals(192, f.outputSize(64, 1f, PageSize(1600, 2400)))
        assertTrue(!f.applies(1f, PageSize(4000, 6000)))
        assertTrue(!filter("HOOKED.w").usesPage)
    }

    @Test
    fun tilesShrinkToFitALevelTile() {
        assertEquals(512, fittingTile(512, 128, 8f, 4096))
        assertEquals(256, fittingTile(512, 128, 8f, 4095))
        assertEquals(128, fittingTile(512, 128, 32f, 4096))
        assertEquals(128, fittingTile(512, 128, 1000f, 4096))
        assertEquals(128, fittingTile(512, 128, Float.POSITIVE_INFINITY, 4096))
        assertEquals(128, fittingTile(512, 128, 1f, -10))
        assertEquals(128, fittingTile(128, 128, 1000f, 4096))
    }

    private class Grower(val limit: Int) : ImageFilter() {
        override val usesPage get() = true
        override fun applies(pageScale: Float, page: PageSize?) = page!!.width < limit
        override fun scale(pageScale: Float, page: PageSize?) = 1.5f
        override fun outputSize(size: Int, pageScale: Float, page: PageSize?) = size * 3 / 2
        override fun prepare(input: GPUTextureView, size: Int, pageScale: Float, page: PageSize?) = error("")
        override fun encode(encoder: GPUCommandEncoder, placement: FilterPlacement, timestampWrites: GPUPassTimestampWrites?) = Unit
    }

    @Test
    fun stagesSeeThePageBeforeThem() {
        val filters = listOf(Grower(2000), Grower(500), Grower(2000), Grower(2000))
        val stages = filterStages(filters, 0.3f, PageSize(1001, 1503))
        assertEquals(listOf(PageSize(1001, 1503), PageSize(1502, 2255)), stages.map { it.page })
        assertEquals(listOf(filters[0], filters[2]), stages.map { it.filter })
    }
}
