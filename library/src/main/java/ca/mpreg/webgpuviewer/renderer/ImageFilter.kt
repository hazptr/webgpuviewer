package ca.mpreg.webgpuviewer.renderer

import androidx.webgpu.GPUCommandEncoder
import androidx.webgpu.GPUPassTimestampWrites
import androidx.webgpu.GPUTexture
import androidx.webgpu.GPUTextureView
import kotlin.math.ceil

/** The smallest of [BLOCK_SIZES]. */
internal const val MAX_GRID = 64

/** Of growths. 1 for thirds and such, left to the shader. */
internal fun gridOf(size: Int, side: Int): Int {
    var grid = 1
    while (grid <= MAX_GRID) {
        if (size.toLong() * grid % side == 0L) return grid
        grid *= 2
    }
    return 1
}

/** The whole image, in a filter's input pixels. */
data class PageSize(val width: Int, val height: Int)

/** What a filter writes. [texture] has `CopySrc`, for copying; [view] is for reading. */
class FilterOutput(val texture: GPUTexture, val view: GPUTextureView)

/**
 * A filter's input on its page. In input pixels: [originX]/[originY], texel (0, 0) from the page's
 * top-left, and [width]/[height], the page. [inputScale] is input pixels per page pixel,
 * [outputSize] the side the result is cut to, [seed] the page's
 * [ca.mpreg.webgpuviewer.viewer.ImagePage.ImageSingle.filterSeed].
 *
 * An [ImageFilterChain]'s page is the image, at scale 1, with seed 0: its level serves every page.
 *
 * [images] are the page's, for a filter's pre-passes.
 */
class FilterPlacement(
    val originX: Float,
    val originY: Float,
    val width: Float,
    val height: Float,
    val pageScale: Float,
    val inputScale: Float,
    val outputSize: Float,
    val seed: Int,
    val images: List<Image> = emptyList(),
) {
    /** For the next filter, whose input is [k] times this one's. */
    fun scaled(k: Float) = if (k == 1f) this else FilterPlacement(
        originX * k, originY * k, width * k, height * k, pageScale, inputScale * k, outputSize, seed,
        images,
    )
}

/**
 * One step of [ImageFilterChain], run a block at a time as tiles ask; its result is kept as a level
 * of the image. May change resolution by [scale].
 *
 * Behaviour may depend on `pageScale`: [applies] says whether it runs there; [scale] and [halo]
 * are for that scale. Where it [usesPage], also on `page`, the one its input is part of.
 *
 * Per block, in order, on the render thread: [prepare] binds to the previous step's output and
 * returns its own, then [encode] runs it. [prepare] stays cheap while input texture, size and
 * variant are unchanged.
 */
abstract class ImageFilter {
    protected val device get() = WebGpuRenderer.device

    /** What profiling calls this. */
    open val name: String get() = "filter"

    /** False if this device can't run it; the chain then skips it. */
    open val supported: Boolean get() = true

    /** Set by the holder. Called when output changes for good, e.g. [supported] turning false. */
    @Volatile
    var onUpdate: (() -> Unit)? = null

    /** [applies] or a size depends on `page`. */
    open val usesPage: Boolean get() = false

    open fun applies(pageScale: Float, page: PageSize? = null): Boolean = true

    /**
     * What its output depends on in [images] at [pageScale] beyond the pixels each tile reads, or
     * null for nothing: a page's tiles are re-cut when it changes.
     */
    open fun inputsKey(images: List<Image>, pageScale: Float): Any? = null

    /** Output pixels per input pixel, at [pageScale]. */
    abstract fun scale(pageScale: Float, page: PageSize? = null): Float

    /** Output side for a [size]-square input. */
    abstract fun outputSize(size: Int, pageScale: Float, page: PageSize? = null): Int

    /** Surrounding input pixels each output pixel needs, cropped from the result; too few and block seams show. */
    open fun halo(pageScale: Float, page: PageSize? = null): Int = 0

    /** Input origin and side must be multiples of this. A power of two, up to [MAX_GRID]. */
    open fun grid(pageScale: Float, page: PageSize? = null): Int = 1

    /** True when a [size]-square input is within what [prepare] can build. */
    open fun fits(size: Int, pageScale: Float, page: PageSize? = null): Boolean = true

    /**
     * Keys the image's cached level: scales with equal signatures must give equal output. Include
     * the running passes when they depend on scale.
     */
    open fun signature(pageScale: Float): String = name

    /** Binds to [input], [size] square; returns what [encode] writes. */
    abstract fun prepare(
        input: GPUTextureView,
        size: Int,
        pageScale: Float,
        page: PageSize? = null,
    ): FilterOutput

    /**
     * As [prepare], for a size only being timed: a failure, now or found later, leaves [supported]
     * as it was, and the next [prepare] rebuilds.
     */
    open fun prepareProbe(
        input: GPUTextureView,
        size: Int,
        pageScale: Float,
        page: PageSize? = null,
    ): FilterOutput = prepare(input, size, pageScale, page)

    /** Runs on [prepare]'s input, at [placement], in a compute pass writing [timestampWrites]. */
    abstract fun encode(
        encoder: GPUCommandEncoder,
        placement: FilterPlacement,
        timestampWrites: GPUPassTimestampWrites? = null,
    )

    open fun cleanup() {}
}

internal class FilterStage(val filter: ImageFilter, val page: PageSize, val scale: Float)

internal fun filterStages(
    filters: List<ImageFilter>, pageScale: Float, page: PageSize
): List<FilterStage> {
    var given = page
    val stages = ArrayList<FilterStage>()
    for (f in filters) {
        if (!f.applies(pageScale, given)) continue
        val scale = f.scale(pageScale, given)
        stages.add(FilterStage(f, given, scale))
        given = PageSize(ceil(given.width * scale).toInt(), ceil(given.height * scale).toInt())
    }
    return stages
}
