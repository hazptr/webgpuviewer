package ca.mpreg.webgpuviewer.renderer

import android.util.Log
import androidx.webgpu.GPUBindGroupDescriptor
import androidx.webgpu.GPUBindGroupEntry
import androidx.webgpu.GPUColor
import androidx.webgpu.GPUCommandEncoder
import androidx.webgpu.GPUDevice
import androidx.webgpu.GPUExtent3D
import androidx.webgpu.GPUPassTimestampWrites
import androidx.webgpu.GPURenderPassColorAttachment
import androidx.webgpu.GPURenderPassDescriptor
import androidx.webgpu.GPURenderPassEncoder
import androidx.webgpu.GPUTexture
import androidx.webgpu.GPUTextureDescriptor
import androidx.webgpu.GPUTextureView
import androidx.webgpu.LoadOp
import androidx.webgpu.StoreOp
import androidx.webgpu.TextureFormat
import androidx.webgpu.TextureUsage
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.round

/**
 * Starting output block side, in image pixels: a block, once made, serves every scale and tile.
 * [ImageFilterChain.blockSize] moves among [BLOCK_SIZES].
 */
const val BLOCK_SIZE = 256

/**
 * Smallest first; powers of two, so each divides a level tile cut for another. Capped at [BLOCK_SIZE]:
 * filter textures grow with the block, and running out of memory disables a filter for good.
 */
internal val BLOCK_SIZES = intArrayOf(64, 128, BLOCK_SIZE)

/** In image pixels. */
internal class ImageRect(val left: Float, val top: Float, val right: Float, val bottom: Float)

/**
 * Copies one block's output, halo cropped, into the level at the pass's viewport. Unpremultiplies: the
 * network runs premultiplied, levels hold straight alpha. Colour is clamped to [max], 1 for an 8-bit
 * level and a half float's largest for an HDR one.
 */
private fun write(max: String) = """
struct Params {
    origin: vec2<i32>,
    inset: vec2<i32>,
}

@group(0) @binding(0) var src: texture_2d<f32>;
var<immediate> params: Params;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(in.position.xy)) - params.origin + params.inset;
    let c = clamp(textureLoad(src, p, 0), vec4<f32>(0.0), vec4<f32>($max, $max, $max, 1.0));
    let rgb = select(vec3<f32>(0.0), c.rgb / max(c.a, 0.0001), c.a > 0.0);
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>($max)), c.a);
}
"""

/**
 * All levels together: 96MB per GB of the device's memory (to the nearest power of two, 0.25 to 8, as a
 * browser reports it), max 512MB; else 256MB.
 */
internal val BUDGET_BYTES: Long by lazy {
    val kb = try {
        File("/proc/meminfo").useLines { lines ->
            lines.firstOrNull { it.startsWith("MemTotal:") }
                ?.split(Regex("""\s+"""))?.getOrNull(1)?.toLongOrNull()
        }
    } catch (e: Exception) {
        null
    }
    val megabytes = if (kb == null || kb <= 0) 256.0 else {
        val gb = 2.0.pow(round(log2(kb / 1048576.0))).coerceIn(0.25, 8.0)
        min(512.0, gb * 96)
    }
    (megabytes * (1 shl 20)).toLong()
}

/** Max level tile side, in texels: a level's GPU memory is allocated and freed per tile. */
private const val MAX_LEVEL_TILE = 4096

/** One image's filtered level and which of its blocks are made. */
private class Level(
    val image: Image,
    val signature: String,
    val version: Int,
    val k: Float,
    val blockSize: Int,
    val mipmap: Mipmap,
    val columns: Int,
    val rows: Int,
) {
    /** 1 where a block is made, by `row * columns + column`. */
    val filled = BooleanArray(columns * rows)

    /** Tiles with a texture, by `row * tilesCols + column`. */
    val slots = HashMap<Int, Slot>()

    /** Blocks per tile side. */
    val blocksPerTile: Int get() = mipmap.tilesize / (k * blockSize).toInt()
}

/** One allocated tile of a level. */
private class Slot(val level: Level, val column: Int, val row: Int, val bytes: Long) {
    /** [TileRenderer]'s frame it was last read in. */
    var used = -1L

    /** The frame the fast path last drew from it in: see [reserve]'s drawing. */
    var drawn = -1L
}

internal class BlockGeometry(
    /** Output texels per image pixel, in [MAX_GRID]ths. */
    val k: Float,
    /** Image pixels read around a block. */
    val halo: Int,
    /** Input block side with halo, in pixels. */
    val side: Int,
    /** Output block side, in image pixels. */
    val blockSize: Int,
) {
    val blockTexels: Int get() = (k * blockSize).toInt()
}

/** [halo], grown until each input is on its grid and the result on whole texels; null if never. */
internal fun alignedHalo(halo: Int, scales: List<Float>, grids: List<Int>): Int? {
    // Each filter's input per image pixel, over its grid; last, the result's.
    val steps = ArrayList<Double>()
    var k = 1.0
    for (i in scales.indices) {
        steps.add(k / grids[i])
        k *= scales[i]
    }
    steps.add(k)
    fun aligned(size: Int) = steps.all { size * it % 1.0 == 0.0 }
    if (!aligned(MAX_GRID)) return null
    // Ends by the next multiple of [MAX_GRID].
    var grown = halo
    while (!aligned(grown)) grown++
    return grown
}

/**
 * Image filters. Their output is kept as another level of the image, [k] times its size, filled a block
 * at a time as tiles ask: the chain run on that block plus its halo. A block is made once for every
 * scale; tiles read the level like any other, via [TilesFilterChain]'s resolve, and the fast path
 * draws its made blocks.
 *
 * Level tiles get textures when first wanted ([reserve]) and are evicted LRU within [BUDGET_BYTES],
 * never one read this frame. A level is dropped when its image's content, the running filters, or its
 * page change ([forget]). A level holds its image's format, so an HDR page stays HDR.
 *
 * Held by [TileRenderer], render thread only; filters are `ImageViewerState.imageFilters`.
 */
internal class ImageFilterChain(private val onChange: () -> Unit) {
    private val device get() = WebGpuRenderer.device

    /**
     * One of [BLOCK_SIZES], picked by [TileRenderer] from measured cost. A level at another size is
     * dropped when next asked for ([level]); cut tiles keep their pixels.
     */
    var blockSize = BLOCK_SIZE

    /** In run order. Assign to change. */
    var filters: List<ImageFilter> = emptyList()
        set(value) {
            field.forEach { it.onUpdate = null }
            field = value.toList()
            field.forEach { it.onUpdate = changed }
            prepared = null
            broken = false
            clear()
        }

    private val changed: () -> Unit = {
        prepared = null
        clear()
        onChange()
    }

    /** Set when the chain fails to build; tiles draw from the image until [filters] is reassigned. */
    private var broken = false

    val isActive: Boolean get() = !broken && filters.any { it.supported }

    private fun running(): List<ImageFilter> =
        if (broken) emptyList()
        // [stages] asks [ImageFilter.usesPage] ones per image.
        else filters.filter { it.supported && (it.usesPage || it.applies(BASE_SCALE)) }

    fun runsAt() = running().isNotEmpty()

    fun names() = running().map { it.name }

    /** Keys what the chain makes: the running filters, in order, and each one's passes. */
    fun signature() =
        running().joinToString("|") { it.signature(BASE_SCALE) }

    private fun stages(image: Image) =
        filterStages(running(), BASE_SCALE, PageSize(image.width, image.height))

    fun runsOn(image: Image, blockSize: Int) = try {
        geometry(image, blockSize, exact = true) != null
    } catch (e: IllegalStateException) {
        false
    }

    /** Equal for images one [ready] serves. */
    private fun buildKey(image: Image, stages: List<FilterStage>): List<Any?> =
        stages.mapTo(arrayListOf<Any?>(image.mipmaps.firstOrNull()?.format)) { s ->
            s.page.takeIf { s.filter.usesPage }
        }

    fun needApart(images: List<Image>) = images.distinctBy { buildKey(it, stages(it)) }.size > 1

    /**
     * Image pixels needed around a block, from the last filter back: each one's
     * halo plus what later ones need, in its input pixels.
     */
    private fun halo(stages: List<FilterStage>): Int {
        var margin = 0
        for (s in stages.asReversed()) {
            margin = s.filter.halo(BASE_SCALE, s.page) + ceil(margin / s.scale).toInt()
        }
        return margin
    }

    private fun fitsInput(stages: List<FilterStage>, size: Int): Boolean {
        if (size > WebGpuRenderer.maxTextureDimension2D) return false
        var side = size
        return try {
            for (s in stages) {
                if (!s.filter.fits(side, BASE_SCALE, s.page)) return false
                side = s.filter.outputSize(side, BASE_SCALE, s.page)
            }
            true
        } catch (e: IllegalArgumentException) {
            false
        }
    }

    private fun outputSide(stages: List<FilterStage>, size: Int) =
        stages.fold(size) { side, s -> s.filter.outputSize(side, BASE_SCALE, s.page) }

    /**
     * Null where nothing runs. Throws if the chain can't run on [blockSize] blocks: such filters go in
     * [TilesFilterChain]. Falls back to smaller blocks unless [exact].
     */
    fun geometry(image: Image, blockSize: Int = this.blockSize, exact: Boolean = false): BlockGeometry? {
        val stages = stages(image)
        if (stages.isEmpty()) return null
        val names = stages.joinToString(", ") { it.filter.name }
        val k = stages.fold(1f) { product, s -> product * s.scale }
        val halo = alignedHalo(
            halo(stages), stages.map { it.scale }, stages.map { it.filter.grid(BASE_SCALE, it.page) }
        )
        checkNotNull(halo) {
            "ImageFilterChain [$names]: scale $k doesn't line up between blocks; use whole numbers, " +
                    "or fractions over a power of two up to $MAX_GRID, times any a later filter's passes are at"
        }
        val size = if (exact) blockSize else {
            BLOCK_SIZES.lastOrNull { it <= blockSize && fitsInput(stages, it + 2 * halo) } ?: blockSize
        }
        val side = size + 2 * halo
        check(
            fitsInput(stages, side)
        ) { "ImageFilterChain [$names]: cannot run on a ${side}px block" }
        val out = outputSide(stages, side)
        check(out.toFloat() == k * side) { "ImageFilterChain [$names]: a ${side}px block gives ${out}px, not ${k * side}px" }
        return BlockGeometry(k, halo, side, size)
    }

    /** In texels: whole blocks, so none straddles two tiles. 0 if none fits. */
    fun levelTile(geometry: BlockGeometry): Int {
        val blockTexels = geometry.blockTexels
        val most = min(WebGpuRenderer.maxTextureDimension2D, max(MAX_LEVEL_TILE, blockTexels))
        return most / blockTexels * blockTexels
    }

    private val levels = HashMap<Image, Level>()

    /** All levels' allocated tiles, LRU first. */
    private val slots = LinkedHashSet<Slot>()
    private var totalBytes = 0L

    /** Lowered after the device runs out of memory. */
    private var cap = Long.MAX_VALUE

    private val budget: Long get() = min(BUDGET_BYTES, cap)

    /**
     * Created empty if missing; null where nothing runs. Holds no GPU memory until [reserve].
     * Throws if it can't be made (see [geometry]).
     */
    fun level(image: Image): Mipmap? {
        forgetReplacedDevice()
        val base = image.mipmaps.firstOrNull() ?: return null
        val geometry = geometry(image) ?: return null
        val signature = signature()

        var entry = levels[image]
        if (entry != null && (entry.signature != signature || entry.version != image.contentVersion ||
                    entry.k != geometry.k || entry.blockSize != geometry.blockSize)
        ) {
            drop(image)
            entry = null
        }

        if (entry == null) {
            val k = geometry.k
            val blockSize = geometry.blockSize
            val blockTexels = geometry.blockTexels
            val tilesize = levelTile(geometry)
            check(tilesize >= blockTexels) {
                "ImageFilterChain [${names().joinToString(", ")}]: a ${blockTexels}px block exceeds the texture limit"
            }
            entry = Level(
                image, signature, image.contentVersion, k, blockSize,
                Mipmap.writable(
                    ceil(k * base.width).toInt(),
                    ceil(k * base.height).toInt(),
                    k,
                    tilesize,
                    base.format
                ),
                (base.width + blockSize - 1) / blockSize,
                (base.height + blockSize - 1) / blockSize,
            )
            levels[image] = entry
        }
        return entry.mipmap
    }

    /** What a tile wants of [image]'s level: [rect], in image pixels. */
    class Wanted(val image: Image, val rect: ImageRect)

    /**
     * Allocates every level tile under [wanted], after [level], evicting tiles not read in [frame],
     * nor drawn in it while [drawing]: a frame still recording reads what it drew at submit.
     * Throws if [wanted] alone exceeds the budget; false if it fits, but not beside this frame's.
     */
    fun reserve(wanted: List<Wanted>, frame: Long, drawing: Boolean): Boolean {
        val need = LinkedHashSet<Slot>()
        val fresh = ArrayList<Slot>()
        var needBytes = 0L
        for ((image, rect) in wanted.map { it.image to it.rect }) {
            val entry = levels[image] ?: continue
            val per = entry.blocksPerTile
            val seen = HashSet<Int>()
            for (block in blocksIn(entry, rect)) {
                val column = block % entry.columns / per
                val row = block / entry.columns / per
                val i = row * entry.mipmap.tilesCols + column
                if (!seen.add(i)) continue
                val slot = entry.slots[i]
                if (slot != null) {
                    need.add(slot)
                    needBytes += slot.bytes
                } else {
                    val bytes = entry.mipmap.tileBytes(column, row)
                    fresh.add(Slot(entry, column, row, bytes))
                    needBytes += bytes
                }
            }
        }

        val budget = budget
        check(needBytes <= budget) {
            "ImageFilterChain [${names().joinToString(", ")}]: a tile reads ${needBytes shr 20}MB " +
                    "of filtered level, past the ${budget shr 20}MB budget"
        }
        val freshBytes = fresh.sumOf { it.bytes }
        // Keep wanted levels even if emptied: the caller draws from them.
        val wantedLevels = wanted.mapNotNullTo(HashSet()) { levels[it.image] }
        for (slot in slots.toList()) {
            if (totalBytes + freshBytes <= budget) break
            // Gone already if an earlier release dropped its level.
            if (slot !in slots) continue
            if (slot.used == frame || slot in need) continue
            if (drawing && slot.drawn == frame) continue
            release(slot, slot.level !in wantedLevels)
        }
        if (totalBytes + freshBytes > budget) return false

        val generation = generation
        for (slot in fresh) {
            slot.level.mipmap.allocate(slot.column, slot.row) {
                // Once per [clear]: the rest of a batch failing together adds nothing.
                if (generation == this.generation) outOfMemory()
            }
            slot.level.slots[slot.row * slot.level.mipmap.tilesCols + slot.column] = slot
            slots.add(slot)
            totalBytes += slot.bytes
            need.add(slot)
        }
        for (slot in need) {
            slot.used = frame
            slots.remove(slot)
            slots.add(slot)
        }
        return true
    }

    /** Halves the cap and drops what was made: some went into invalid textures. */
    private fun outOfMemory() {
        val cap = min(totalBytes, budget) / 2
        if (cap >= this.cap) return
        Log.w(TAG, "Out of memory, keeping ${cap shr 20}MB of levels")
        this.cap = cap
        changed()
    }

    /** Frees [slot]'s texture and unmarks its blocks; with [dropEmpty], drops its level if now empty. */
    private fun release(slot: Slot, dropEmpty: Boolean = true) {
        val level = slot.level
        val per = level.blocksPerTile
        for (r in slot.row * per until min(level.rows, (slot.row + 1) * per)) {
            for (c in slot.column * per until min(level.columns, (slot.column + 1) * per)) {
                level.filled[r * level.columns + c] = false
            }
        }
        level.mipmap.release(slot.column, slot.row)
        level.slots.remove(slot.row * level.mipmap.tilesCols + slot.column)
        slots.remove(slot)
        totalBytes -= slot.bytes
        // Nothing made is left in it.
        if (dropEmpty && level.slots.isEmpty() && levels[level.image] === level) drop(level.image)
    }

    private fun drop(image: Image) {
        val entry = levels.remove(image) ?: return
        for (slot in entry.slots.values.toList()) release(slot)
        entry.mipmap.cleanup()
    }

    /** For an image that is gone. */
    fun forget(image: Image) = drop(image)

    /** Drops levels of cleaned-up images. */
    fun prune() {
        for (image in levels.keys.toList()) {
            if (image.mipmaps.isEmpty()) drop(image)
        }
    }

    /** Blocks under [rect], as `row * columns + column`. */
    private fun blocksIn(entry: Level, rect: ImageRect): List<Int> {
        val size = entry.blockSize
        val c0 = max(0, floor(rect.left / size).toInt())
        val r0 = max(0, floor(rect.top / size).toInt())
        val c1 = min(entry.columns - 1, floor((rect.right - 1e-3f) / size).toInt())
        val r1 = min(entry.rows - 1, floor((rect.bottom - 1e-3f) / size).toInt())
        val blocks = ArrayList<Int>()
        for (r in r0..r1) {
            for (c in c0..c1) blocks.add(r * entry.columns + c)
        }
        return blocks
    }

    /**
     * [image]'s level, null before it is made, and, as rows of whole blocks in image pixels, its
     * made and unmade parts.
     */
    class Regions(val level: Mipmap?, val made: List<Made>, val unmade: List<ImageRect>)

    /**
     * Made blocks, and [read], what drawing them may read: a texel past [rect] where the blocks
     * there are made too, so neighbouring parts blend; none where they aren't, whose texels hold
     * nothing. Parts never overlap: a translucent page would blend twice.
     */
    class Made(val rect: ImageRect, val read: ImageRect)

    /**
     * [image]'s level and parts; without a current level, all of [image] unmade. Marks the level
     * tiles the made parts read as drawn in [frame], so none is evicted under this frame's draw.
     */
    fun regions(image: Image, frame: Long): Regions {
        forgetReplacedDevice()
        val entry = levels[image]
        if (entry == null || entry.version != image.contentVersion ||
            entry.signature != signature()
        ) {
            val whole = ImageRect(0f, 0f, image.width.toFloat(), image.height.toFloat())
            return Regions(null, emptyList(), listOf(whole))
        }
        val size = entry.blockSize
        val per = entry.blocksPerTile
        val texel = 1f / entry.k
        val columns = entry.columns
        val filled = entry.filled
        // Half a texel, in image pixels: how far from an edge bilinear reads past it.
        val half = 0.5f * texel
        fun isMade(r: Int, c: Int) =
            r in 0 until entry.rows && c in 0 until columns && filled[r * columns + c]
        // A made run splits where the blocks above or below change, so each part reads past its
        // top and bottom alike.
        fun keyAt(r: Int, c: Int) = if (!isMade(r, c)) 0 else {
            1 + (if (isMade(r - 1, c)) 2 else 0) + (if (isMade(r + 1, c)) 4 else 0)
        }
        val made = ArrayList<Made>()
        val unmade = ArrayList<ImageRect>()
        // A part extends the one ending where it starts with the same sides, so a page drawn
        // whole is one part, not one a block row.
        val madeEnds = HashMap<List<Float>, Int>()
        val unmadeEnds = HashMap<List<Float>, Int>()
        fun addMade(rect: ImageRect, read: ImageRect) {
            val sides = listOf(rect.left, rect.right, read.left, read.right)
            val i = madeEnds.remove(sides + rect.top)
            if (i == null) {
                made.add(Made(rect, read))
            } else {
                val above = made[i]
                made[i] = Made(
                    ImageRect(rect.left, above.rect.top, rect.right, rect.bottom),
                    ImageRect(read.left, above.read.top, read.right, read.bottom),
                )
            }
            madeEnds[sides + rect.bottom] = i ?: made.lastIndex
        }
        for (r in 0 until entry.rows) {
            var c = 0
            while (c < columns) {
                val key = keyAt(r, c)
                var end = c
                while (end + 1 < columns && keyAt(r, end + 1) == key) end++
                val rect = ImageRect(
                    (c * size).toFloat(),
                    (r * size).toFloat(),
                    min((end + 1) * size, image.width).toFloat(),
                    min((r + 1) * size, image.height).toFloat(),
                )
                if (key == 0) {
                    val sides = listOf(rect.left, rect.right)
                    val i = unmadeEnds.remove(sides + rect.top)
                    if (i == null) {
                        unmade.add(rect)
                    } else {
                        unmade[i] = ImageRect(rect.left, unmade[i].top, rect.right, rect.bottom)
                    }
                    unmadeEnds[sides + rect.bottom] = i ?: unmade.lastIndex
                } else {
                    val top = key and 2 != 0
                    val bottom = key and 4 != 0
                    val left = isMade(r, c - 1)
                    val right = isMade(r, end + 1)
                    // Within half a texel of a corner a read also takes the diagonal block: where
                    // that is unmade, the band there doesn't read past that side.
                    val tl = top && left && !isMade(r - 1, c - 1)
                    val tr = top && right && !isMade(r - 1, end + 1)
                    val bl = bottom && left && !isMade(r + 1, c - 1)
                    val br = bottom && right && !isMade(r + 1, end + 1)
                    fun part(t: Float, b: Float) {
                        if (b <= t) return
                        val nearTop = t < rect.top + half
                        val nearBottom = b > rect.bottom - half
                        val l = left && !(nearTop && tl) && !(nearBottom && bl)
                        val rr = right && !(nearTop && tr) && !(nearBottom && br)
                        val read = ImageRect(
                            if (l) rect.left - texel else rect.left,
                            if (top) rect.top - texel else rect.top,
                            if (rr) rect.right + texel else rect.right,
                            if (bottom) rect.bottom + texel else rect.bottom,
                        )
                        addMade(ImageRect(rect.left, t, rect.right, b), read)
                    }
                    val y0 = if (tl || tr) min(rect.top + half, rect.bottom) else rect.top
                    val y1 = if (bl || br) max(rect.bottom - half, y0) else rect.bottom
                    part(rect.top, y0)
                    part(y0, y1)
                    part(y1, rect.bottom)
                    // One tile around too: a tile's draw binds its neighbours, read or not, and the
                    // half-texel shift draws from the one before it.
                    val cols = entry.mipmap.tilesCols
                    val tileRow = r / per
                    for (sr in max(tileRow - 1, 0)..min(tileRow + 1, entry.mipmap.tilesRows - 1)) {
                        for (sc in max(c / per - 1, 0)..min(end / per + 1, cols - 1)) {
                            entry.slots[sr * cols + sc]?.drawn = frame
                        }
                    }
                }
                c = end + 1
            }
        }
        return Regions(entry.mipmap, made, unmade)
    }

    /** Unmade blocks under [rect]. Call after [level]. */
    fun missing(image: Image, rect: ImageRect): Int {
        val entry = levels[image] ?: return 0
        return blocksIn(entry, rect).count { !entry.filled[it] }
    }

    // Objects of a device that was lost and replaced are dropped, not closed: calling into them
    // crashed in native code.
    private var builtOn: GPUDevice? = null
    private var inputTexture: GPUTexture? = null
    private var inputView: GPUTextureView? = null
    private var inputSize = 0
    private var inputFormat = 0
    private var prepared: FilterOutput? = null

    private var preparedKey: List<Any?> = emptyList()

    private fun forgetReplacedDevice() {
        val device = device
        if (builtOn != null && builtOn !== device) {
            inputTexture = null
            inputView = null
            prepared = null
            levels.clear()
            slots.clear()
            totalBytes = 0
            cap = Long.MAX_VALUE
            probeTarget = null
            writers.built.forEach { forgetGroupLayout(it) }
            writers.clear()
        }
        builtOn = device
    }

    /**
     * False if nothing runs on [image], or a filter can't be built, which sets [broken] unless
     * [probing].
     */
    fun ready(
        image: Image,
        blockSize: Int = this.blockSize,
        probing: Boolean = false
    ): Boolean {
        val format = image.mipmaps.firstOrNull()?.format ?: return false
        val geometry = geometry(image, blockSize, exact = probing) ?: return false
        prepared = null
        return try {
            forgetReplacedDevice()
            val size = geometry.side
            var texture = inputTexture
            if (texture == null || inputSize != size || inputFormat != format) {
                inputView?.close()
                texture?.destroyAndRelease()
                inputTexture = null
                inputView = null
                texture = device.createTexture(
                    GPUTextureDescriptor(
                        label = "image filter input",
                        size = GPUExtent3D(size, size),
                        format = format,
                        usage = TextureUsage.RenderAttachment or TextureUsage.TextureBinding,
                    )
                )
                inputTexture = texture
                inputView = texture.createView()
                inputSize = size
                inputFormat = format
            }
            var view = inputView!!
            var side = size
            var out: FilterOutput? = null
            val stages = stages(image)
            for (s in stages) {
                out = if (probing) {
                    s.filter.prepareProbe(view, side, BASE_SCALE, s.page)
                } else {
                    s.filter.prepare(view, side, BASE_SCALE, s.page)
                }
                view = out.view
                side = s.filter.outputSize(side, BASE_SCALE, s.page)
            }
            prepared = out
            preparedKey = buildKey(image, stages)
            out != null
        } catch (e: Exception) {
            if (probing) {
                Log.w(TAG, "A filter could not be prepared for a ${blockSize}px block", e)
            } else {
                Log.w(TAG, "A filter could not be prepared, drawing from the image", e)
                broken = true
            }
            false
        }
    }

    /** [fill]'s answer: blocks encoded, and what marks them made once submitted. */
    class Filled(val made: Int, val commit: () -> Unit)

    /**
     * Encodes up to [limit] of the unmade blocks under [rect], after [ready]; none if that was for an
     * image needing another build. The first pass writes [timestamps].
     *
     * Marks nothing: call [Filled.commit] after submit, so an unsubmitted buffer leaves them to be remade.
     */
    fun fill(
        encoder: GPUCommandEncoder,
        image: Image,
        rect: ImageRect,
        timestamps: GPUPassTimestampWrites?,
        limit: Int = Int.MAX_VALUE,
    ): Filled {
        val entry = levels[image]
        val geometry = geometry(image)
        val stages = stages(image)
        val output = prepared
        val input = inputTexture
        val inputView = inputView
        if (entry == null || geometry == null || output == null || input == null || inputView == null ||
            entry.blockSize != geometry.blockSize || inputSize != geometry.side ||
            preparedKey != buildKey(image, stages)
        ) {
            return Filled(0) {}
        }
        val k = geometry.k
        val halo = geometry.halo
        val blockTexels = geometry.blockTexels
        val tilesize = entry.mipmap.tilesize
        // Skips blocks whose tile isn't [reserve]d.
        val todo = blocksIn(entry, rect).filter { i ->
            if (entry.filled[i]) return@filter false
            val px = i % entry.columns * blockTexels
            val py = i / entry.columns * blockTexels
            entry.mipmap.isAllocated(px / tilesize, py / tilesize)
        }.take(limit)

        Hdr.cuttingTiles = true
        try {
            todo.forEachIndexed { n, index ->
                val column = index % entry.columns
                val row = index / entry.columns
                drawBlock(
                    encoder, image, column, row, geometry, input, inputView,
                    if (n == 0) timestamps else null,
                )
                encodeFilters(encoder, stages, image, column, row, geometry)

                val px = column * blockTexels
                val py = row * blockTexels
                val tileColumn = px / tilesize
                val tileRow = py / tilesize
                val (target, targetView) = entry.mipmap.target(tileColumn, tileRow)
                val x0 = px - tileColumn * tilesize
                val y0 = py - tileRow * tilesize
                val width = min(blockTexels, target.width - x0)
                val height = min(blockTexels, target.height - y0)
                val write = encoder.beginRenderPass(
                    GPURenderPassDescriptor(
                        colorAttachments = arrayOf(
                            GPURenderPassColorAttachment(
                                view = targetView, loadOp = LoadOp.Load, storeOp = StoreOp.Store,
                                clearValue = GPUColor(0.0, 0.0, 0.0, 0.0)
                            )
                        )
                    )
                )
                try {
                    write.setViewport(
                        x0.toFloat(),
                        y0.toFloat(),
                        width.toFloat(),
                        height.toFloat(),
                        0f,
                        1f
                    )
                    write.setScissorRect(x0, y0, width, height)
                    encodeWrite(write, target.format, output.view, x0, y0, (k * halo).toInt())
                } finally {
                    write.endAndRelease()
                }
            }
        } finally {
            Hdr.cuttingTiles = false
        }

        // A filter failing in encode leaves these unmade.
        val made = stages.all { it.filter.supported }
        return Filled(todo.size) {
            if (made) todo.forEach { entry.filled[it] = true }
        }
    }

    /** Block ([column], [row]) plus halo at 1:1, edges extended so the network sees no blank. */
    private fun encodeFilters(
        encoder: GPUCommandEncoder,
        stages: List<FilterStage>,
        image: Image,
        column: Int,
        row: Int,
        geometry: BlockGeometry,
    ) {
        val base = image.mipmaps[0]
        var placement = FilterPlacement(
            (column * geometry.blockSize - geometry.halo).toFloat(),
            (row * geometry.blockSize - geometry.halo).toFloat(),
            base.width.toFloat(),
            base.height.toFloat(),
            BASE_SCALE,
            1f,
            geometry.blockTexels.toFloat(),
            0,
            listOf(image),
        )
        for (s in stages) {
            s.filter.encode(encoder, placement)
            placement = placement.scaled(s.scale)
        }
    }

    private fun drawBlock(
        encoder: GPUCommandEncoder,
        image: Image,
        column: Int,
        row: Int,
        geometry: BlockGeometry,
        input: GPUTexture,
        inputView: GPUTextureView,
        timestamps: GPUPassTimestampWrites?,
    ) {
        val base = image.mipmaps[0]
        val halo = geometry.halo
        val side = geometry.side
        val draw = encoder.beginRenderPass(
            GPURenderPassDescriptor(
                colorAttachments = arrayOf(
                    GPURenderPassColorAttachment(
                        view = inputView, loadOp = LoadOp.Clear, storeOp = StoreOp.Store,
                        clearValue = GPUColor(0.0, 0.0, 0.0, 0.0)
                    )
                ),
                timestampWrites = timestamps,
            )
        )
        try {
            val originX = column * geometry.blockSize - halo
            val originY = row * geometry.blockSize - halo
            // Centre putting the left edge at -originX: see solveImagePlacement.
            val x =
                (-originX + base.width / 2f - side / 2f) / side - image.offsetX / side - WebGpuRenderer.offsetX
            val y =
                (-originY + base.height / 2f - side / 2f) / side - image.offsetY / side - WebGpuRenderer.offsetY
            val h = halo.toFloat()
            // The level's last texel can overhang the image.
            val far = h + ceil(1f / geometry.k)
            RenderPage.render(
                draw,
                image,
                input,
                x,
                y,
                1f,
                firstStep,
                Extend(left = h, top = h, right = far, bottom = far),
                true,
            )
        } finally {
            draw.endAndRelease()
        }
    }

    /**
     * Runs the chain on [image]'s first [blockSize] block, keeping nothing, to time a size not in use.
     * The first pass writes [timestamps]. False if the chain can't run at that size.
     */
    fun probe(
        encoder: GPUCommandEncoder,
        image: Image,
        blockSize: Int,
        timestamps: GPUPassTimestampWrites,
    ): Boolean {
        val base = image.mipmaps.firstOrNull() ?: return false
        val geometry = try {
            geometry(image, blockSize, exact = true)
        } catch (e: IllegalStateException) {
            null
        } ?: return false
        if (!ready(image, blockSize, probing = true)) return false
        val output = prepared ?: return false
        Hdr.cuttingTiles = true
        try {
            drawBlock(encoder, image, 0, 0, geometry, inputTexture!!, inputView!!, timestamps)
        } finally {
            Hdr.cuttingTiles = false
        }
        encodeFilters(encoder, stages(image), image, 0, 0, geometry)
        // A real block's write too, or a probed size reads as cheaper than the one in use.
        val texels = geometry.blockTexels
        val target = probeTarget(texels, base.format)
        val write = encoder.beginRenderPass(
            GPURenderPassDescriptor(
                colorAttachments = arrayOf(
                    GPURenderPassColorAttachment(
                        view = target.view, loadOp = LoadOp.Clear, storeOp = StoreOp.Store,
                        clearValue = GPUColor(0.0, 0.0, 0.0, 0.0)
                    )
                )
            )
        )
        try {
            encodeWrite(write, base.format, output.view, 0, 0, (geometry.k * geometry.halo).toInt())
        } finally {
            write.endAndRelease()
        }
        // Prepared for this size, not the one in use: [fill] waits for the next [ready].
        prepared = null
        return true
    }

    private var probeTarget: FilterOutput? = null

    /** What [probe] writes to, kept while the size and format are. */
    private fun probeTarget(side: Int, format: Int): FilterOutput {
        probeTarget?.let {
            if (it.texture.width == side && it.texture.format == format) return it
            it.view.close()
            it.texture.destroyAndRelease()
            probeTarget = null
        }
        val texture = device.createTexture(
            GPUTextureDescriptor(
                label = "image filter probe", size = GPUExtent3D(side, side), format = format,
                usage = TextureUsage.RenderAttachment,
            )
        )
        return FilterOutput(texture, texture.createView()).also { probeTarget = it }
    }

    /** At 1:1 on the pixel grid, Catmull-Rom is a copy. */
    private val firstStep = RenderPage.Filtered(Sampler.catmullRom(), Sampler.box())

    private val writeBytes = ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder())

    private fun encodeWrite(
        pass: GPURenderPassEncoder,
        format: Int,
        source: GPUTextureView,
        x0: Int,
        y0: Int,
        inset: Int,
    ) {
        val writer = writers[format]
        writeBytes.clear()
        writeBytes.putInt(x0).putInt(y0).putInt(inset).putInt(inset)
        writeBytes.flip()
        pass.setPipeline(writer)
        pass.setImmediates(0, writeBytes)
        pass.setTransientBindGroup(
            0, device.createBindGroup(
                GPUBindGroupDescriptor(
                    layout = writer.groupLayout(), label = "image filter write", entries = arrayOf(
                        GPUBindGroupEntry(0, textureView = source),
                    )
                )
            )
        )
        pass.draw(3)
    }

    private var generation = 0

    /** Drops every level, keeping what [ready] built. */
    fun clear() {
        generation++
        for (image in levels.keys.toList()) drop(image)
    }

    /** Frees everything; [ready] rebuilds. */
    fun cleanup() {
        clear()
        blockSize = BLOCK_SIZE
        cap = Long.MAX_VALUE
        filters.forEach { it.cleanup() }
        firstStep.release()
        inputView?.close()
        inputTexture?.destroyAndRelease()
        inputTexture = null
        inputView = null
        prepared = null
        probeTarget?.let {
            it.view.close()
            it.texture.destroyAndRelease()
        }
        probeTarget = null
    }

    private companion object {
        /** What the filters are run at: the base image, so a level never depends on zoom. */
        const val BASE_SCALE = 1f

        const val TAG = "ImageFilterChain"

        // Shared by every chain, so never closed.
        val writers = FormatKeyed { format ->
            Fullscreen.buildPipeline(
                write(if (format == TextureFormat.RGBA8Unorm) "1.0" else "65504.0"),
                format,
                "image filter write"
            )
        }
    }
}
