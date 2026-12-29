package ca.mpreg.webgpuviewer.renderer

import android.graphics.Rect
import android.graphics.RectF
import android.util.Log
import androidx.compose.ui.unit.IntOffset
import androidx.webgpu.GPUTexture
import androidx.webgpu.GPUTextureView
import androidx.webgpu.TextureFormat
import ca.mpreg.webgpuviewer.ImageUtil
import ca.mpreg.webgpuviewer.Trim
import ca.mpreg.webgpuviewer.renderer.Image.Companion.TILESIZE
import ca.mpreg.webgpuviewer.renderer.Image.Companion.invoke
import ca.mpreg.webgpuviewer.viewer.StripEdges
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

/** Below this scale (16 texels a pixel) a `levelZero` draw takes a smaller level anyway. */
private const val LEVEL_ZERO_FLOOR = 1f / 16

/** Edge extension per side, in target pixels. */
class Extend(val left: Float, val top: Float, val right: Float, val bottom: Float)

/**
 * An unapplied gain map, as [Image] wants it - fill from `ImageDecoder.DecodeResult.gainmap`.
 *
 * Its own type rather than the decoder's so this module keeps no dependency on it. See
 * [ImageUtil.applyGainmap] for what the fields mean and how they combine with the base.
 */
class GainmapInput(
    val pixels: ByteBuffer,
    val width: Int,
    val height: Int,
    val channels: Int,
    val gamma: FloatArray,
    val minContentBoost: FloatArray,
    val maxContentBoost: FloatArray,
    val offsetSdr: FloatArray,
    val offsetHdr: FloatArray,
) {
    /** Stops of headroom the map adds, from the largest [maxContentBoost]. */
    val headroomStops: Float
        get() = maxContentBoost.maxOrNull()?.takeIf { it > 1f }?.let { log2(it) } ?: 0f

    /** As [headroomStops], from the smallest [minContentBoost] - `Mmin` for [Hdr.peakWeight]. */
    val minHeadroomStops: Float
        get() = minContentBoost.minOrNull()?.takeIf { it > 0f }?.let { log2(it) } ?: 0f
}

class Image private constructor(
    val width: Int,
    val height: Int,
    /**
     * True when this image's tiles hold extended-sRGB half-float rather than 8-bit sRGB, i.e.
     * when HDR source pixels met a device that can present them. An image decoded on a device
     * that cannot is tone mapped at upload and reports false, having become an ordinary SDR one.
     *
     * Independent of whether HDR is on screen right now: tone mapping is irreversible, and this
     * image outlives any one frame. Presentation follows the count of these - see
     * [Hdr.retainHdrImage].
     */
    val isHdr: Boolean = false,
    /**
     * Stops of headroom above SDR white this image's pixels reach. Drives what the display is
     * asked for while it is loaded - see [Hdr.desiredHeadroomRatio] - so it is kept rather than
     * being only a decode-time argument.
     */
    val hdrHeadroom: Float = 0f,
) {

    var x: Float = 0f

    var y: Float = 0f

    var backgroundColor: Int = 0xFF000000.toInt()

    /** Where a capture of part of a page has its top-left on that page. Set before the image is shown. */
    internal var pageOrigin: IntOffset = IntOffset.Zero

    internal var useImageLut = true

    /**
     * Trim bounds detected from image content, or null if not trimmed.
     */
    var trim: Rect? = null

    /**
     * Show only [trim]: pages take its size, it sits where the whole image would, and nothing
     * outside it draws. Set before the image is shown; a page already laid out keeps its size.
     */
    @Volatile
    var crop: Boolean = false

    internal val cropRect: Rect?
        get() = if (crop) trim?.takeIf { it.width() > 0 && it.height() > 0 } else null

    internal val visibleTrim: Rect?
        get() = if (cropRect != null) null else trim

    internal val shownWidth: Int get() = cropRect?.width() ?: width
    internal val shownHeight: Int get() = cropRect?.height() ?: height

    internal val offsetX: Float get() = x + (cropRect?.let { width / 2f - it.exactCenterX() } ?: 0f)
    internal val offsetY: Float get() = y + (cropRect?.let { height / 2f - it.exactCenterY() } ?: 0f)

    /**
     * How HDR source pixels were fitted at creation - peak kept in half-float and scaled to
     * [HdrFit.target], or tone mapped (target 1) - so [update] and [twin] fit later frames the
     * same way instead of each by its own peak. Null for an SDR source.
     */
    internal var hdrFit: HdrFit? = null
        private set

    /** Bytes a pixel takes in what [update] and [twin] are given. */
    internal val sourcePixelBytes: Int get() = if (isHdr || hdrFit != null) 8 else 4

    internal class HdrFit(val peak: Float, val target: Float)

    companion object {
        suspend operator fun invoke(
            pixels: ByteBuffer, width: Int, height: Int,
            createMipMaps: Boolean = true,
            trimColors: List<FloatArray>? = null,
            trimThreshold: Float = 0.05f,
            backgroundColor: Int? = null,
            hdr: Boolean = false,
            hdrHeadroom: Float = 0f,
            gainmap: GainmapInput? = null,
            /** Fit PQ/HLG to this source peak rather than the pixels' own - see [twin]. */
            hdrPeak: Float = 0f,
        ): Image {
            require(width > 0 && height > 0) { "Image dimensions must be positive" }
            require(trimColors == null || trimColors.all { it.size >= 3 }) {
                "each trimColor must have at least 3 elements [r, g, b]"
            }

            // Everything HDR resolves to plain pixels here, so nothing downstream has to know
            // which kind arrived. An app can hand over HDR without checking whether the device
            // can show it.
            @Suppress("NAME_SHADOWING") var pixels = pixels
            var keepHdr = false
            var headroom = hdrHeadroom
            var fit: HdrFit? = null

            // A ceiling of 1.0 is a host asking for no headroom at all, and there is then nothing
            // to keep: the branches below fall through to the SDR ones, which is what makes that
            // an exact base rendition for a gain map and a real tone map for PQ or HLG, rather
            // than pixels scaled against a target they already sit above. Checked before the
            // await, which otherwise waits up to two seconds for a surface it will not use.
            val canHdr = (hdr || gainmap != null) &&
                    Hdr.presentPeak > 1f &&
                    Hdr.awaitSupportedByDevice()

            when {
                // A gain map is applied here rather than by the decoder: how much of it to use
                // is a display question, and the base has to survive intact for the SDR case.
                gainmap != null && canHdr -> {
                    pixels = withContext(Dispatchers.Default) {
                        ImageUtil.applyGainmap(
                            base = pixels,
                            width = width,
                            height = height,
                            gain = gainmap.pixels,
                            gainWidth = gainmap.width,
                            gainHeight = gainmap.height,
                            gainChannels = gainmap.channels,
                            gamma = gainmap.gamma,
                            minContentBoost = gainmap.minContentBoost,
                            maxContentBoost = gainmap.maxContentBoost,
                            offsetSdr = gainmap.offsetSdr,
                            offsetHdr = gainmap.offsetHdr,
                            // Scaled so the map's full boost lands on what is actually being
                            // presented, instead of wherever the file aimed.
                            weight = Hdr.peakWeight(
                                gainmap.minHeadroomStops,
                                gainmap.headroomStops
                            ),
                        )
                    }
                    keepHdr = true
                    // What the pixels reach, not what was asked for: a map that fits inside the
                    // ceiling is applied in full and never reaches it.
                    headroom = minOf(gainmap.headroomStops, log2(Hdr.presentPeak))
                }

                // No HDR to present, so the base is simply left alone - it already *is* the
                // file's SDR rendition, which is exact and free where tone mapping would be
                // neither. This is the payoff for the map arriving unapplied.
                gainmap != null -> headroom = 0f

                // PQ and HLG arrive normalised against SDR white and can reach far past any
                // panel. No map to weight, so the pixels themselves are scaled - against the
                // image's *measured* peak, not the format's, which is the difference between a
                // frame that fills the headroom and one five stops too dim.
                hdr && canHdr -> {
                    keepHdr = true
                    val target = Hdr.presentPeak
                    val (source, peak) = withContext(Dispatchers.Default) {
                        val source = hdrPeak.takeIf { it >= 1f }
                            ?: ImageUtil.measureHdrPeakNative(pixels, width, height)
                        source to
                                ImageUtil.scaleHdrPeakNative(pixels, width, height, target, source)
                    }
                    headroom = log2(peak.coerceAtLeast(1f))
                    fit = HdrFit(source, target)
                }

                // Float pixels with nowhere to put them: tone map once, at upload.
                hdr -> {
                    val source = withContext(Dispatchers.Default) {
                        hdrPeak.takeIf { it >= 1f }
                            ?: ImageUtil.measureHdrPeakNative(pixels, width, height)
                    }
                    pixels = withContext(Dispatchers.Default) {
                        ImageUtil.toneMapToSdr(pixels, width, height, source)
                    }
                    headroom = 0f
                    fit = HdrFit(source, 1f)
                }
            }

            // Which branch ran: a wrong-looking picture can't say whether HDR was applied,
            // refused, or never detected.
            if (hdr || gainmap != null) {
                Log.i(
                    "Renderer",
                    "HDR ${width}x$height hdr=$hdr gainmap=${gainmap != null} " +
                            "canHdr=$canHdr declared=${hdrHeadroom} stops " +
                            "-> keepHdr=$keepHdr headroom=$headroom stops target=${Hdr.presentPeak}"
                )
            }

            val image = Image(width, height, isHdr = keepHdr, hdrHeadroom = headroom)
            image.hdrFit = fit

            try {
                return finishImage(
                    image, pixels, width, height, keepHdr, headroom, createMipMaps,
                    trimColors, trimThreshold, backgroundColor,
                )
            } catch (e: Throwable) {
                // A cancelled decode (e.g. the viewer closing mid-load) still leaves the buffer
                // allocated above - nothing else holds a reference to release it.
                image.cleanup()
                throw e
            }
        }

        private suspend fun finishImage(
            image: Image,
            pixels: ByteBuffer,
            width: Int,
            height: Int,
            keepHdr: Boolean,
            headroom: Float,
            createMipMaps: Boolean,
            trimColors: List<FloatArray>?,
            trimThreshold: Float,
            backgroundColor: Int?,
        ): Image {
            val tileFormat =
                if (keepHdr) TextureFormat.RGBA16Float else TextureFormat.RGBA8Unorm

            // Runs on a background dispatcher rather than as compute shaders - the GPU versions
            // would park on a buffer readback while holding the render thread, stalling every
            // queued frame (a stutter each time a page decodes).
            val (trim, background) = withContext(Dispatchers.Default) {
                measurePixels(
                    pixels,
                    width,
                    height,
                    keepHdr,
                    trimColors,
                    trimThreshold,
                    backgroundColor
                )
            }
            image.trim = trim
            background?.let { image.backgroundColor = it }

            val levels = listOf(Level(pixels, width, height, 1f)) +
                    if (createMipMaps) smallerLevels(
                        pixels,
                        width,
                        height,
                        keepHdr
                    ) else emptyList()

            // No render mutex: Mipmap.create yields between upload chunks so queued frames get
            // the thread back. Safe since the image isn't reachable from any page yet.
            WebGpuRenderer.onDispatcher { _ ->
                try {
                    for (level in levels) image.mipmaps.add(level.upload(tileFormat))
                } catch (e: Exception) {
                    Log.e("Renderer", "Error creating image", e)
                    image.mipmaps.forEach { it.cleanup() }
                    image.mipmaps.clear()
                    throw e
                }
            }

            if (keepHdr) Hdr.retainHdrImage(image, headroom)

            return image
        }

        /**
         * Trim and background colour for [pixels], null where none. Both read 8-bit sRGB, so kept
         * HDR is tone mapped first, only when needed.
         */
        private fun measurePixels(
            pixels: ByteBuffer,
            width: Int,
            height: Int,
            keepHdr: Boolean,
            trimColors: List<FloatArray>?,
            trimThreshold: Float,
            backgroundColor: Int?,
        ): Pair<Rect?, Int?> {
            var trim: Rect? = null
            var background = backgroundColor

            val trimWith = trimColors?.takeIf { it.isNotEmpty() }
            val sdrPixels = when {
                !keepHdr -> pixels
                trimWith != null || backgroundColor == null ->
                    ImageUtil.toneMapToSdr(pixels, width, height)

                else -> null
            }

            if (trimWith != null && sdrPixels != null) {
                // Find trim for each color and pick the smallest rect
                val rects = Trim.findAllCpu(sdrPixels, width, height, trimWith, trimThreshold)
                val best =
                    trimWith.zip(rects)
                        .minByOrNull { it.second.width().toLong() * it.second.height() }

                if (best != null) {
                    trim = best.second
                    // The winning trim colour, unless the caller named one.
                    if (background == null) {
                        val c = best.first
                        fun ch(v: Float) = (v * 255).toInt().coerceIn(0, 255)
                        background =
                            0xFF000000.toInt() or (ch(c[0]) shl 16) or (ch(c[1]) shl 8) or ch(c[2])
                    }
                }
            }

            // Probing the edges is only worth a pass when neither the caller nor trim has
            // already named a background colour.
            if (background == null && sdrPixels != null) {
                background = Trim.detectBackgroundCpu(sdrPixels, width, height, trimThreshold)
            }
            return trim to background
        }

        private const val TILESIZE = 2048

        private class Level(val pixels: ByteBuffer, val w: Int, val h: Int, val scale: Float) {
            /**
             * [TILESIZE] bounds the smallest level, for shader speed. A larger level is only split
             * where the device forces it, falling back to [TILESIZE] tiles if one that big cannot
             * be allocated.
             */
            suspend fun upload(format: Int): Mipmap {
                val single = WebGpuRenderer.maxTextureDimension2D
                if ((w > TILESIZE || h > TILESIZE) && single > TILESIZE) {
                    try {
                        return Mipmap.create(pixels, w, h, scale, single, format, checkOom = true)
                    } catch (e: Mipmap.TextureOutOfMemory) {
                        Log.w(
                            "Renderer",
                            "${e.message} out of memory, splitting ${w}x$h at $TILESIZE"
                        )
                    }
                }
                return Mipmap.create(pixels, w, h, scale, TILESIZE, format)
            }
        }

        private suspend fun smallerLevels(
            pixels: ByteBuffer, width: Int, height: Int, keepHdr: Boolean,
        ): List<Level> {
            val levels = mutableListOf<Level>()
            var currentPixels = pixels
            var textureWidth = width
            var textureHeight = height
            var scale = 1f

            while (width * scale > TILESIZE || height * scale > TILESIZE) {
                scale /= 2
                val newWidth = floor(width * scale).toInt()
                val newHeight = floor(height * scale).toInt()
                if (newWidth < 1 || newHeight < 1) break
                Log.d("Renderer", "Create mipmap using CPU ${scale} ${newWidth} ${newHeight}")

                currentPixels = withContext(Dispatchers.Default) {
                    if (keepHdr) ImageUtil.resizeF16(currentPixels, textureWidth, textureHeight)
                    else ImageUtil.resize(currentPixels, textureWidth, textureHeight)
                }
                levels.add(Level(currentPixels, newWidth, newHeight, scale))
                textureWidth = newWidth
                textureHeight = newHeight
            }
            return levels
        }

        suspend operator fun invoke(width: Int, height: Int): Image {
            val image = Image(width, height)
            try {
                WebGpuRenderer.withContext { _ ->
                    try {
                        image.mipmaps.add(Mipmap(width, height))
                    } catch (e: Exception) {
                        Log.e("Renderer", "Error creating drawable image", e)
                        throw e
                    }
                }
                return image
            } catch (e: Throwable) {
                image.cleanup()
                throw e
            }
        }
    }

    /**
     * Rewrites this image in its own textures from [pixels], a full image of this size of which
     * only [rect] changed. In the texel format (half-float if [isHdr]), or for an HDR source the
     * source's half-float, fitted as at creation; [pixels] itself is left alone. Smaller levels
     * are rebuilt whole. Chunked and yielding, so frames keep drawing. False if cleaned up part
     * way.
     * Not to be called concurrently with itself, [createMipMaps] or [measure].
     */
    suspend fun update(pixels: ByteBuffer, rect: Rect? = null): Boolean {
        @Suppress("NAME_SHADOWING") val pixels = fitHdr(pixels)
        requireFullImage(pixels)
        val levels = mipmaps.toList()
        val base = levels.firstOrNull() ?: return false
        val smaller =
            if (levels.size > 1) smallerLevels(pixels, width, height, isHdr) else emptyList()
        return WebGpuRenderer.onDispatcher { _ ->
            try {
                base.update(pixels, rect) &&
                        levels.drop(1).zip(smaller)
                            .all { (level, data) -> level.update(data.pixels) }
            } finally {
                contentVersion++
            }
        }
    }

    /** Bumped by [update]; part of the page's frameVersion, so a transition's cached copy re-seeds. */
    @Volatile
    var contentVersion: Int = 0
        private set

    /** Adds the smaller levels [invoke]'s createMipMaps makes, from [pixels] as in [update]. */
    suspend fun createMipMaps(pixels: ByteBuffer) {
        @Suppress("NAME_SHADOWING") val pixels = fitHdr(pixels)
        requireFullImage(pixels)
        val base = mipmaps.firstOrNull() ?: error("Image has no textures")
        if (mipmaps.size > 1) return
        val levels = smallerLevels(pixels, width, height, isHdr)
        if (levels.isEmpty()) return

        // Off the mutex: unreachable until added.
        val extra = mutableListOf<Mipmap>()
        try {
            WebGpuRenderer.onDispatcher { _ ->
                for (level in levels) extra.add(level.upload(base.format))
            }
            WebGpuRenderer.withContext { _ ->
                check(mipmaps.size == 1 && mipmaps[0] === base) { "Image was cleaned up" }
                mipmaps.addAll(extra)
            }
        } catch (e: Throwable) {
            if (extra.isNotEmpty() && mipmaps.none { it in extra }) {
                WebGpuRenderer.onDispatcher { _ -> extra.forEach { it.cleanup() } }
            }
            throw e
        }
    }

    /**
     * Another image like this one - size, texel format, HDR fit, background, placement and crop -
     * from [pixels], a later frame in the form [update] takes. For swapping with it frame by frame.
     */
    suspend fun twin(pixels: ByteBuffer): Image = invoke(
        pixels, width, height,
        createMipMaps = false,
        backgroundColor = backgroundColor,
        hdr = hdrFit != null,
        hdrHeadroom = hdrHeadroom,
        hdrPeak = hdrFit?.peak ?: 0f,
    ).also {
        it.x = x
        it.y = y
        it.trim = trim
        it.crop = crop
    }

    // [fitHdr]'s output, reused: a frame's worth a call would otherwise pile up until a GC.
    private var fitScratch: ByteBuffer? = null

    /** [pixels], an HDR source's half-float, fitted as at creation into [fitScratch]. */
    private suspend fun fitHdr(pixels: ByteBuffer): ByteBuffer {
        val fit = hdrFit ?: return pixels
        val need = width.toLong() * height * (if (isHdr) 8 else 4)
        require(need <= Int.MAX_VALUE) { "${width}x$height is too large to fit" }
        val source = width.toLong() * height * 8
        require(pixels.isDirect && pixels.capacity() >= source) {
            "HDR pixels hold ${pixels.capacity()} B, ${width}x$height needs $source"
        }
        val out = fitScratch?.takeIf { it.capacity().toLong() == need }
            ?: ByteBuffer.allocateDirect(need.toInt()).order(ByteOrder.nativeOrder())
                .also { fitScratch = it }
        return withContext(Dispatchers.Default) {
            out.clear()
            if (isHdr) {
                // Scaled in place, so into a copy.
                val src = pixels.duplicate()
                src.clear().limit(need.toInt())
                out.put(src).clear()
                ImageUtil.scaleHdrPeakNative(out, width, height, fit.target, fit.peak)
            } else {
                ImageUtil.toneMapToSdrNative(pixels, out, width, height, fit.peak)
            }
            out
        }
    }

    /** A short buffer would have writeTexture read past it, and the native resize silently skip. */
    private fun requireFullImage(pixels: ByteBuffer) {
        val need = width.toLong() * height * (if (isHdr) 8 else 4)
        require(pixels.isDirect && pixels.capacity() >= need) {
            "pixels hold ${pixels.capacity()} B, ${width}x$height needs $need"
        }
    }

    /** Sets [trim] and [backgroundColor] from [pixels] as [invoke] would. */
    suspend fun measure(
        pixels: ByteBuffer,
        trimColors: List<FloatArray>? = null,
        trimThreshold: Float = 0.05f,
        backgroundColor: Int? = null,
    ) {
        @Suppress("NAME_SHADOWING") val pixels = fitHdr(pixels)
        val (newTrim, background) = withContext(Dispatchers.Default) {
            measurePixels(pixels, width, height, isHdr, trimColors, trimThreshold, backgroundColor)
        }
        WebGpuRenderer.withContext { _ ->
            trim = newTrim
            background?.let { this@Image.backgroundColor = it }
        }
    }

    val mipmaps: MutableList<Mipmap> = mutableListOf()

    /** Guards the [Hdr] count against a second [cleanup] on the same image. */
    @Volatile
    private var released = false

    /**
     * Idempotent, and separate from [cleanup] because that runs on the render dispatcher, which
     * a torn-down renderer never services - stranding the claim.
     */
    internal fun releaseHdr() {
        if (isHdr && !released) {
            released = true
            Hdr.releaseHdrImage(this)
        }
    }

    fun cleanup() {
        releaseHdr()
        mipmaps.forEach { it.cleanup() }
        mipmaps.clear()
        fitScratch = null
    }

    /**
     * Where this image's shown extent lands in [dst], as normalised (x1, y1, x2, y2) surface
     * coordinates - the same placement [prepareForRender] resolves to, but without going through
     * a mip level or [Mipmap.getQuad]. For callers that only want geometry (a background rect,
     * [ca.mpreg.webgpuviewer.viewer.ImagePage.ImageSingle.pageRect]) with no reason to touch mip/tile
     * selection.
     */
    fun placement(dst: GPUTexture, x: Float, y: Float, scale: Float): FloatArray {
        val adjustedX = x + this.x / dst.width + WebGpuRenderer.offsetX
        val adjustedY = y + this.y / dst.height + WebGpuRenderer.offsetY
        val x1 = 0.5f + scale * (adjustedX - 0.5f * shownWidth / dst.width)
        val y1 = 0.5f + scale * (adjustedY - 0.5f * shownHeight / dst.height)
        return floatArrayOf(
            x1, y1, x1 + scale * shownWidth / dst.width, y1 + scale * shownHeight / dst.height
        )
    }

    /**
     * Where a draw lands ([dstLeft].., target pixels), the bound texels mapped onto it
     * ([srcLeft]..), and how many of those are image ([contentWidth]..) - reads clamp there.
     */
    class Placement(
        val dstLeft: Float, val dstTop: Float, val dstWidth: Float, val dstHeight: Float,
        val srcLeft: Float, val srcTop: Float, val srcWidth: Float, val srcHeight: Float,
        val contentWidth: Float, val contentHeight: Float,
    ) {
        /**
         * Grown by [by] target pixels per side, the bound texels with it at the same scale; the shader
         * clamps reads past [contentWidth] x [contentHeight], repeating the edge.
         */
        fun extended(by: Extend): Placement {
            val scale = if (srcWidth > 0f) dstWidth / srcWidth else 1f
            val scaleY = if (srcHeight > 0f) dstHeight / srcHeight else 1f
            return Placement(
                dstLeft - by.left, dstTop - by.top,
                dstWidth + by.left + by.right, dstHeight + by.top + by.bottom,
                srcLeft - by.left / scale, srcTop - by.top / scaleY,
                srcWidth + (by.left + by.right) / scale, srcHeight + (by.top + by.bottom) / scaleY,
                contentWidth, contentHeight,
            )
        }

        /** With the image's top, if this is its [first] tile row, and bottom, if its [last], on the page's [edges]. */
        internal fun meeting(edges: StripEdges, first: Boolean, last: Boolean): Placement {
            val bottom = dstTop + dstHeight
            return extended(
                Extend(
                    left = 0f,
                    top = if (first) dstTop - edges.snapTop(dstTop) else 0f,
                    right = 0f,
                    bottom = if (last) edges.snapBottom(bottom) - bottom else 0f,
                )
            )
        }

        companion object {
            /** [width] x [height] texels, [scale] times over at normalised ([x], [y]). */
            fun whole(
                dst: GPUTexture, x: Float, y: Float, scale: Float, width: Float, height: Float,
                contentWidth: Float, contentHeight: Float,
            ) = Placement(
                scale * x * dst.width, scale * y * dst.height, scale * width, scale * height,
                0f, 0f, width, height,
                contentWidth, contentHeight,
            )
        }
    }

    class MipMapForDraw(
        val mipmap: Mipmap, val quad: Mipmap.Quad, val placement: Placement, val scale: Float
    )

    /**
     * The mip level, 2x2 window and placement the filtered shader needs, or null if nothing has
     * been uploaded yet. [extend] repeats the edge texels that many target pixels out, for a pass
     * that reads past the picture. [levelZero] reads the base level down to [LEVEL_ZERO_FLOOR]
     * instead of the pyramid's choice.
     */
    fun prepareForRender(
        dst: GPUTexture,
        x: Float,
        y: Float,
        scale: Float,
        extend: Extend? = null,
        levelZero: Boolean = false,
        /** Draw from this level instead, e.g. a filtered one not among [mipmaps]. */
        source: Mipmap? = null,
    ): MipMapForDraw? {
        if (mipmaps.isEmpty()) return null
        if (isHdr) Hdr.noteHdrDrawn(this, hdrHeadroom)

        // Base level for [levelZero] down to LEVEL_ZERO_FLOOR: the box over it is exact, while a
        // smaller level was resized without linear light.
        var level = if (levelZero && scale >= LEVEL_ZERO_FLOOR) 0
        else floor(log2(1 / scale)).toInt().coerceIn(0, mipmaps.size - 1)

        // Scale alone isn't enough: getQuad only promises half a tile either side of the view
        // centre, so the viewport must fit in one tile's texels. A <=2x2 grid binds in one go
        // regardless, so only larger ones need checking.
        while (source == null && level < mipmaps.size - 1) {
            val m = mipmaps[level]
            if (m.tilesCols <= 2 && m.tilesRows <= 2) break

            // Source texels the viewport covers at this level.
            val visibleW = dst.width * m.scale / scale
            val visibleH = dst.height * m.scale / scale
            if (visibleW <= m.tilesize && visibleH <= m.tilesize) break

            level++
        }

        val mipmap = source ?: mipmaps[level]

        val adjustedX = x + offsetX / dst.width + WebGpuRenderer.offsetX
        val adjustedY = y + offsetY / dst.height + WebGpuRenderer.offsetY

        // View centre in this level's pixels: scale the level-0 offset by mipmap.scale before
        // adding the level's half-size, or the window lands up to 2^level too far out.
        val vx = round(-adjustedX * dst.width * mipmap.scale + mipmap.width / 2).toInt()
        val vy = round(-adjustedY * dst.height * mipmap.scale + mipmap.height / 2).toInt()

        val quad = mipmap.getQuad(vx, vy)
        val levelScale = scale / mipmap.scale

        // The level's size is rounded up.
        val levelWidth = if (source != null) this.width * source.scale else mipmap.width.toFloat()
        val levelHeight = if (source != null) this.height * source.scale else mipmap.height.toFloat()
        // Image texels in the window: two tiles, or the rest of the level.
        val width = min(levelWidth - quad.x, 2f * mipmap.tilesize)
        val height = min(levelHeight - quad.y, 2f * mipmap.tilesize)
        val whole = Placement.whole(
            dst,
            (0.5f / scale + adjustedX) * mipmap.scale +
                (quad.x - 0.5f * levelWidth) / dst.width,
            (0.5f / scale + adjustedY) * mipmap.scale +
                (quad.y - 0.5f * levelHeight) / dst.height,
            levelScale,
            width,
            height,
            ceil(width),
            ceil(height),
        )

        return MipMapForDraw(
            mipmap,
            quad,
            // Only sides where the window meets the image's edge: elsewhere the picture continues,
            // in a tile this window doesn't bind.
            if (extend == null) whole else whole.extended(
                Extend(
                    left = if (quad.x == 0) extend.left else 0f,
                    top = if (quad.y == 0) extend.top else 0f,
                    right = if (quad.x + width >= levelWidth) extend.right else 0f,
                    bottom = if (quad.y + height >= levelHeight) extend.bottom else 0f,
                )
            ),
            levelScale,
        )
    }

    /**
     * One physical tile, already placed for a single draw call - see [prepareTilesForRender].
     * [read] is the texels its reads clamp to, in tile texels: left, top, right, bottom. Reads
     * past its far edges take [right], [down] and [corner]; at the level's edge, the tile itself,
     * never read there. [srgbView] is [Mipmap.srgbView].
     */
    class TileForDraw(
        val texture: GPUTexture,
        val view: GPUTextureView,
        val placement: Placement,
        val read: FloatArray,
        val right: GPUTextureView,
        val down: GPUTextureView,
        val corner: GPUTextureView,
        val srgbView: GPUTextureView?,
    )

    /**
     * Every tile needed to cover the current viewport, each already placed for its own draw call
     * - the fast/plain paths' answer to [prepareForRender]'s fixed one-window quad, which can
     * silently drop content once the viewport needs more than that window covers. No coarse-level
     * guard is needed here since any viewport is just whichever tiles it happens to overlap.
     *
     * [src], in this image's pixels, crops the draw: each tile draws only its part inside, in
     * place. By default, [cropRect]. [source] is drawn instead of this image's own level, placed by
     * its [Mipmap.scale]. [read], in this image's pixels, is what its reads may reach: past it they
     * clamp, as they do at a tile's edge.
     */
    internal fun prepareTilesForRender(
        dst: GPUTexture,
        x: Float,
        y: Float,
        scale: Float,
        src: RectF? = null,
        source: Mipmap? = null,
        read: RectF? = null,
        /** The page's, for the image's own top and bottom to land on; repeats its last row where it falls short. */
        edges: StripEdges? = null,
    ): List<TileForDraw> {
        if (isHdr) Hdr.noteHdrDrawn(this, hdrHeadroom)
        if (mipmaps.isEmpty()) return emptyList()

        val level = floor(log2(1 / scale)).toInt().coerceIn(0, mipmaps.size - 1)
        val mipmap = source ?: mipmaps[level]

        val adjustedX = x + offsetX / dst.width + WebGpuRenderer.offsetX
        val adjustedY = y + offsetY / dst.height + WebGpuRenderer.offsetY
        val src = src ?: cropRect?.let(::RectF)

        // Same view-centre derivation as prepareForRender's vx/vy, kept unrounded since this is
        // now just a rect query rather than a single discrete window pick.
        val levelWidth = if (source != null) width * source.scale else mipmap.width.toFloat()
        val levelHeight = if (source != null) height * source.scale else mipmap.height.toFloat()
        val cx = -adjustedX * dst.width * mipmap.scale + levelWidth / 2f
        val cy = -adjustedY * dst.height * mipmap.scale + levelHeight / 2f
        val halfW = dst.width * mipmap.scale / (2f * scale)
        val halfH = dst.height * mipmap.scale / (2f * scale)

        // Crop in level texels; the whole level if none.
        val s = mipmap.scale
        val srcL = src?.let { it.left * s } ?: 0f
        val srcT = src?.let { it.top * s } ?: 0f
        val srcR = src?.let { it.right * s } ?: levelWidth
        val srcB = src?.let { it.bottom * s } ?: levelHeight

        val levelScale = scale / mipmap.scale
        // Half a texel left and up: a tile draws the first half texel of the ones after it.
        val tiles = mipmap.tilesInRect(
            max(cx - halfW, srcL) - 0.5f,
            max(cy - halfH, srcT) - 0.5f,
            min(cx + halfW, srcR),
            min(cy + halfH, srcB)
        )
        return tiles.mapNotNull { tile ->
            val column = tile.x / mipmap.tilesize
            val row = tile.y / mipmap.tilesize
            val hasRight = column + 1 < mipmap.tilesCols
            val hasDown = row + 1 < mipmap.tilesRows
            // In tile texels, shifted half a texel: a read near a shared edge takes both tiles'
            // texels, and only the tiles after this one are bound.
            val l = max(srcL - tile.x, if (column > 0) 0.5f else 0f)
            val t = max(srcT - tile.y, if (row > 0) 0.5f else 0f)
            val r = min(srcR - tile.x, tile.width + if (hasRight) 0.5f else 0f)
            val b = min(srcB - tile.y, tile.height + if (hasDown) 0.5f else 0f)
            if (l >= r || t >= b) return@mapNotNull null
            val readRight = tile.width + if (hasRight) 1f else 0f
            val readBottom = tile.height + if (hasDown) 1f else 0f

            // The tile's origin in target pixels: prepareForRender's quad.x/quad.y reconstruction,
            // evaluated at this tile's offset.
            val tileLeft = levelScale * ((0.5f / scale + adjustedX) * mipmap.scale * dst.width +
                    tile.x - 0.5f * levelWidth)
            val tileTop = levelScale * ((0.5f / scale + adjustedY) * mipmap.scale * dst.height +
                    tile.y - 0.5f * levelHeight)
            TileForDraw(
                tile.texture,
                tile.view,
                Placement(
                    tileLeft + levelScale * l, tileTop + levelScale * t,
                    levelScale * (r - l), levelScale * (b - t),
                    l, t, r - l, b - t,
                    tile.width.toFloat(), tile.height.toFloat(),
                ).let {
                    if (edges == null) it
                    else it.meeting(edges, first = t == srcT - tile.y, last = b == srcB - tile.y)
                },
                floatArrayOf(
                    read?.let { max(floor(it.left * s - tile.x), 0f) } ?: 0f,
                    read?.let { max(floor(it.top * s - tile.y), 0f) } ?: 0f,
                    read?.let { min(ceil(it.right * s - tile.x), readRight) } ?: readRight,
                    read?.let { min(ceil(it.bottom * s - tile.y), readBottom) } ?: readBottom,
                ),
                if (hasRight) mipmap.target(column + 1, row).second else tile.view,
                if (hasDown) mipmap.target(column, row + 1).second else tile.view,
                if (hasRight && hasDown) mipmap.target(column + 1, row + 1).second else tile.view,
                mipmap.srgbView(column, row),
            )
        }
    }
}
