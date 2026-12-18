package ca.mpreg.webgpuviewer.renderer

import androidx.webgpu.GPUTexture
import kotlin.math.min

/**
 * One of an image's base tiles, at ([x], [y]) in it, of [width] x [height] real texels, the image
 * [pageWidth] x [pageHeight].
 */
internal class BaseTile(
    val texture: GPUTexture,
    val x: Int,
    val y: Int,
    val width: Int,
    val height: Int,
    val pageWidth: Int,
    val pageHeight: Int,
)

/** Whether [image] has a base level of its own, uploaded: not a page the app draws. */
internal fun hasBaseTiles(image: Image): Boolean {
    val base = image.mipmaps.firstOrNull() ?: return false
    return base.textures.isNotEmpty() && base.textures.size == base.tilesCols * base.tilesRows
}

/** [image]'s base level as tiles, or null if not [hasBaseTiles]. */
internal fun baseTiles(image: Image): List<BaseTile>? {
    if (!hasBaseTiles(image)) return null
    val base = image.mipmaps[0]
    val tiles = base.textures
    return tiles.mapIndexed { i, texture ->
        // One tile is the whole level, even past tilesize: a drawable level's can be.
        if (tiles.size == 1) {
            return@mapIndexed BaseTile(texture, 0, 0, base.width, base.height, base.width, base.height)
        }
        val x = i % base.tilesCols * base.tilesize
        val y = i / base.tilesCols * base.tilesize
        BaseTile(
            texture, x, y, min(x + base.tilesize, base.width) - x, min(y + base.tilesize, base.height) - y,
            base.width, base.height,
        )
    }
}
