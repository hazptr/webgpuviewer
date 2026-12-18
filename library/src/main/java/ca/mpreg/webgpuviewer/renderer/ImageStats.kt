package ca.mpreg.webgpuviewer.renderer

import android.util.Log
import androidx.webgpu.BufferUsage
import androidx.webgpu.ErrorFilter
import androidx.webgpu.ErrorType
import androidx.webgpu.GPUBindGroupDescriptor
import androidx.webgpu.GPUBindGroupEntry
import androidx.webgpu.GPUBuffer
import androidx.webgpu.GPUBufferDescriptor
import androidx.webgpu.GPUCommandEncoder
import androidx.webgpu.GPUComputePassDescriptor
import androidx.webgpu.GPUComputePassEncoder
import androidx.webgpu.GPUComputePipeline
import androidx.webgpu.GPUComputePipelineDescriptor
import androidx.webgpu.GPUComputeState
import androidx.webgpu.GPUDevice
import androidx.webgpu.GPUShaderModuleDescriptor
import androidx.webgpu.GPUShaderSourceWGSL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.min

/**
 * Per channel min, max and average of images' base levels, as a filter reads them through
 * `var<uniform> name: ImageStats` ([WgslNetwork.STATS_STRUCT]): [values] holds that struct. Over
 * stored values (sRGB-encoded; extended sRGB in an HDR image), unweighted by alpha, non-finite
 * values left out.
 *
 * Made by [of] or [combine] in a submission of its own, so the queue runs it before any filter
 * that reads it, and it counts as made only once submitted. Render thread only.
 */
internal class ImageStats private constructor() {
    private val builtOn: GPUDevice = WebGpuRenderer.device

    val values: GPUBuffer = builtOn.createBuffer(
        GPUBufferDescriptor(
            label = "image stats", size = VALUES_BYTES,
            usage = BufferUsage.Storage or BufferUsage.CopySrc,
        )
    )

    /** The result as one partial, for [combine]. */
    private val total: GPUBuffer = builtOn.createBuffer(
        GPUBufferDescriptor(size = PARTIAL_BYTES, usage = BufferUsage.Storage or BufferUsage.CopySrc)
    )

    /** What it was made from, compared by value; null to make again. */
    private var sources: List<Any>? = null

    /** Bumped each time it's made, so [combine] sees an image's change even at an equal version. */
    private var generation = 0

    private val current get() = builtOn === WebGpuRenderer.device

    /** Changes whenever [values] does: what's made from them is stale once it differs. */
    val key: Any get() = this to generation

    fun destroy() {
        // A lost device's objects crash when called into.
        if (!current) return
        values.destroyAndRelease()
        total.destroyAndRelease()
    }

    /**
     * Runs [encode] in a submission of its own, then counts as made from [from]. A GPU error found
     * later turns stats off on this device - see [failures].
     */
    private fun make(from: List<Any>, encode: (GPUCommandEncoder) -> Unit) {
        val device = builtOn
        device.pushErrorScope(ErrorFilter.OutOfMemory)
        device.pushErrorScope(ErrorFilter.Validation)
        try {
            val encoder = device.createCommandEncoder()
            try {
                encode(encoder)
            } catch (e: Throwable) {
                encoder.close()
                throw e
            }
            device.queue.submitAndRelease(encoder)
            sources = from
            generation++
        } finally {
            repeat(2) {
                ErrorScopes.pop(device) { type ->
                    Log.w(TAG, "${ErrorType.toString(type)} measuring an image; stats off")
                    if (failedOn !== device) {
                        failedOn = device
                        failures++
                    }
                }
            }
        }
    }

    private fun reduce(encoder: GPUCommandEncoder, base: Mipmap) {
        val tiles = base.textures
        val extents = tiles.indices.map { i ->
            val c = i % base.tilesCols
            val r = i / base.tilesCols
            // One tile is the whole level, even past tilesize: a drawable level's can be.
            val whole = tiles.size == 1
            val w = if (whole) base.width else min((c + 1) * base.tilesize, base.width) - c * base.tilesize
            val h = if (whole) base.height else min((r + 1) * base.tilesize, base.height) - r * base.tilesize
            Triple(w, h, ceilDiv(w, REGION_W) to ceilDiv(h, REGION_H))
        }
        val count = extents.sumOf { (_, _, groups) -> groups.first * groups.second }
        val partials = builtOn.createBuffer(
            GPUBufferDescriptor(size = count * PARTIAL_BYTES, usage = BufferUsage.Storage)
        )
        val views = tiles.map { it.createView() }
        val pass = encoder.beginComputePass(GPUComputePassDescriptor(label = "image stats"))
        try {
            val region = Pipelines.region()
            pass.setPipeline(region)
            var offset = 0
            for ((i, extent) in extents.withIndex()) {
                val (w, h, groups) = extent
                pass.setImmediates(0, immediates(w, h, offset, groups.first))
                pass.setTransientBindGroup(
                    0, builtOn.createBindGroup(
                        GPUBindGroupDescriptor(
                            layout = region.groupLayout(), label = "image stats", entries = arrayOf(
                                GPUBindGroupEntry(0, textureView = views[i]),
                                GPUBindGroupEntry(1, buffer = partials),
                            )
                        )
                    )
                )
                pass.dispatchWorkgroups(groups.first, groups.second)
                offset += groups.first * groups.second
            }
            finish(pass, partials, count)
        } finally {
            pass.endAndRelease(*views.toTypedArray())
            partials.close()
        }
    }

    /** Folds [count] partials from [partials] into [total] and [values]. */
    private fun finish(pass: GPUComputePassEncoder, partials: GPUBuffer, count: Int) {
        val finish = Pipelines.finish()
        pass.setPipeline(finish)
        pass.setImmediates(0, immediates(count, 0, 0, 0))
        pass.setTransientBindGroup(
            0, builtOn.createBindGroup(
                GPUBindGroupDescriptor(
                    layout = finish.groupLayout(), label = "image stats", entries = arrayOf(
                        GPUBindGroupEntry(0, buffer = partials),
                        GPUBindGroupEntry(1, buffer = total),
                        GPUBindGroupEntry(2, buffer = values),
                    )
                )
            )
        )
        pass.dispatchWorkgroups(1)
    }

    companion object {
        /** Four vec4<f32>: min, max, sum and count, per channel. */
        private const val PARTIAL_BYTES = 64L

        /** [WgslNetwork.STATS_STRUCT]: three vec4<f32>. */
        private const val VALUES_BYTES = 48L

        /** Texels a workgroup reduces: 16x8 threads of 4x4 each. */
        private const val REGION_W = 64
        private const val REGION_H = 32

        private fun ceilDiv(a: Int, b: Int) = (a + b - 1) / b

        // Exactly the shaders' immediates: setImmediates sends the whole capacity.
        private val immediateBytes = ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder())

        private fun immediates(a: Int, b: Int, c: Int, d: Int): ByteBuffer {
            val bytes = immediateBytes
            bytes.clear()
            bytes.putInt(a).putInt(b).putInt(c).putInt(d)
            bytes.flip()
            return bytes
        }

        private const val TAG = "ImageStats"

        // Render thread only.
        private var failedOn: GPUDevice? = null

        /**
         * Bumped when stats turn off for a device after a GPU error: what was made with them may
         * hold the failed result, so a holder that sees it change drops it.
         */
        var failures = 0
            private set

        private val off get() = failedOn === WebGpuRenderer.device

        /**
         * [image]'s, made again if it changed since; null without a base level, for which a filter
         * reads [neutral].
         */
        fun of(image: Image): ImageStats? {
            if (off) return null
            // Without tiles of its own (a page the app draws), there is nothing to measure.
            val base = image.mipmaps.firstOrNull()
                ?.takeIf { it.textures.isNotEmpty() && it.textures.size == it.tilesCols * it.tilesRows }
                ?: return null
            val stats = image.stats?.takeIf { it.current } ?: ImageStats().also { image.stats = it }
            val from = listOf<Any>(image.contentVersion)
            if (stats.sources != from) stats.make(from) { stats.reduce(it, base) }
            return stats
        }

        /**
         * [images]' together, [held] reused, and only re-reduced if one changed; null if none has a
         * base level. Otherwise [held] or a new one, which the caller owns: [destroy] it when done.
         */
        fun combine(images: List<Image>, held: ImageStats?): ImageStats? {
            if (off) return null
            val parts = images.mapNotNull { of(it) }
            if (parts.isEmpty()) return null
            val stats = held?.takeIf { it.current } ?: ImageStats()
            // Each part itself, not its image's version: a side can become another image at the
            // same version.
            val from = parts.map { it to it.generation }
            if (stats.sources == from) return stats
            stats.make(from) { encoder ->
                val partials = stats.builtOn.createBuffer(
                    GPUBufferDescriptor(
                        size = parts.size * PARTIAL_BYTES,
                        usage = BufferUsage.Storage or BufferUsage.CopyDst,
                    )
                )
                try {
                    parts.forEachIndexed { i, part ->
                        encoder.copyBufferToBuffer(part.total, 0, partials, i * PARTIAL_BYTES, PARTIAL_BYTES)
                    }
                    val pass = encoder.beginComputePass(GPUComputePassDescriptor(label = "image stats"))
                    try {
                        stats.finish(pass, partials, parts.size)
                    } finally {
                        pass.endAndRelease()
                    }
                } finally {
                    partials.close()
                }
            }
            return stats
        }

        private var neutralBuffer: GPUBuffer? = null
        private var neutralOn: GPUDevice? = null

        /** Min 0, max 1, average 0.5: what a filter reads where there is nothing to measure. */
        fun neutral(): GPUBuffer {
            val device = WebGpuRenderer.device
            neutralBuffer?.takeIf { neutralOn === device }?.let { return it }
            val buffer = device.createBuffer(
                GPUBufferDescriptor(
                    label = "neutral image stats", size = VALUES_BYTES,
                    usage = BufferUsage.CopySrc or BufferUsage.CopyDst,
                )
            )
            val data = ByteBuffer.allocateDirect(VALUES_BYTES.toInt()).order(ByteOrder.nativeOrder())
            for (value in floatArrayOf(0f, 1f, 0.5f)) repeat(4) { data.putFloat(value) }
            data.flip()
            device.queue.writeBuffer(buffer, 0, data)
            neutralBuffer = buffer
            neutralOn = device
            return buffer
        }

        /** Copies [stats], or [neutral], into [dst]. Outside any pass. */
        fun copy(encoder: GPUCommandEncoder, stats: GPUBuffer?, dst: GPUBuffer) {
            encoder.copyBufferToBuffer(stats ?: neutral(), 0, dst, 0, VALUES_BYTES)
        }

        /** The uniform buffer a filter binds as `ImageStats`, filled by [copy]. */
        fun target(label: String): GPUBuffer = WebGpuRenderer.device.createBuffer(
            GPUBufferDescriptor(
                label = "$label stats", size = VALUES_BYTES,
                usage = BufferUsage.Uniform or BufferUsage.CopyDst,
            )
        )
    }

    // Built on first use, per device; never closed.
    private object Pipelines {
        private var builtOn: GPUDevice? = null
        private var region: GPUComputePipeline? = null
        private var finish: GPUComputePipeline? = null

        private fun forgetReplacedDevice() {
            val device = WebGpuRenderer.device
            if (builtOn !== device) {
                region?.let { forgetGroupLayout(it) }
                finish?.let { forgetGroupLayout(it) }
                region = null
                finish = null
                builtOn = device
            }
        }

        fun region(): GPUComputePipeline {
            forgetReplacedDevice()
            return region ?: build(REGION, "image stats region").also { region = it }
        }

        fun finish(): GPUComputePipeline {
            forgetReplacedDevice()
            return finish ?: build(FINISH, "image stats finish").also { finish = it }
        }

        private fun build(code: String, label: String): GPUComputePipeline {
            val device = WebGpuRenderer.device
            val module = device.createShaderModule(
                GPUShaderModuleDescriptor(label = label, shaderSourceWGSL = GPUShaderSourceWGSL(COMMON + code))
            )
            // The pipeline keeps its own reference to the module.
            try {
                return device.createComputePipeline(
                    GPUComputePipelineDescriptor(
                        label = label,
                        compute = GPUComputeState(module, entryPoint = "main"),
                    )
                )
            } finally {
                module.close()
            }
        }
    }
}

private const val COMMON = """
struct Partial {
    lo: vec4<f32>,
    hi: vec4<f32>,
    sum: vec4<f32>,
    count: vec4<f32>,
}

const BIG = 3.0e38;

// By bits: a compiler may take x == x as always true.
fn finite(v: vec4<f32>) -> vec4<bool> {
    let exponent = bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u);
    return exponent != vec4<u32>(0x7f800000u);
}

var<workgroup> lo_s: array<vec4<f32>, 128>;
var<workgroup> hi_s: array<vec4<f32>, 128>;
var<workgroup> sum_s: array<vec4<f32>, 128>;
var<workgroup> n_s: array<vec4<f32>, 128>;

// Folds the workgroup's 128 into index 0. Every invocation calls it.
fn fold(li: u32, lo: vec4<f32>, hi: vec4<f32>, sum: vec4<f32>, n: vec4<f32>) {
    lo_s[li] = lo;
    hi_s[li] = hi;
    sum_s[li] = sum;
    n_s[li] = n;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
        if (li < s) {
            lo_s[li] = min(lo_s[li], lo_s[li + s]);
            hi_s[li] = max(hi_s[li], hi_s[li + s]);
            sum_s[li] = sum_s[li] + sum_s[li + s];
            n_s[li] = n_s[li] + n_s[li + s];
        }
        workgroupBarrier();
    }
}
"""

/** One partial per [ImageStats.REGION_W] x [ImageStats.REGION_H] region of a tile. */
private const val REGION = """
struct Region {
    extent: vec2<u32>,
    base: u32,
    groups_x: u32,
}

var<immediate> region: Region;
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> partials: array<Partial>;

@compute @workgroup_size(16, 8)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    var lo = vec4<f32>(BIG);
    var hi = vec4<f32>(-BIG);
    var sum = vec4<f32>(0.0);
    var n = vec4<f32>(0.0);
    let origin = group.xy * vec2<u32>(64u, 32u) + local.xy * 4u;
    for (var y = 0u; y < 4u; y++) {
        for (var x = 0u; x < 4u; x++) {
            let p = origin + vec2<u32>(x, y);
            if (all(p < region.extent)) {
                // NaN and infinities, which an HDR image can hold, are left out.
                let c = textureLoad(src, p, 0);
                let ok = finite(c);
                lo = min(lo, select(vec4<f32>(BIG), c, ok));
                hi = max(hi, select(vec4<f32>(-BIG), c, ok));
                sum += select(vec4<f32>(0.0), c, ok);
                n += select(vec4<f32>(0.0), vec4<f32>(1.0), ok);
            }
        }
    }
    fold(li, lo, hi, sum, n);
    if (li == 0u) {
        partials[region.base + group.y * region.groups_x + group.x] =
            Partial(lo_s[0], hi_s[0], sum_s[0], n_s[0]);
    }
}
"""

/** All partials into the total and the values filters read. */
private const val FINISH = """
struct Count {
    n: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct Values {
    minimum: vec4<f32>,
    maximum: vec4<f32>,
    average: vec4<f32>,
}

var<immediate> count: Count;
@group(0) @binding(0) var<storage, read> partials: array<Partial>;
@group(0) @binding(1) var<storage, read_write> total: Partial;
@group(0) @binding(2) var<storage, read_write> values: Values;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32) {
    var lo = vec4<f32>(BIG);
    var hi = vec4<f32>(-BIG);
    var sum = vec4<f32>(0.0);
    var n = vec4<f32>(0.0);
    for (var i = li; i < count.n; i += 128u) {
        let p = partials[i];
        lo = min(lo, p.lo);
        hi = max(hi, p.hi);
        sum += p.sum;
        n += p.count;
    }
    fold(li, lo, hi, sum, n);
    if (li == 0u) {
        let t = Partial(lo_s[0], hi_s[0], sum_s[0], n_s[0]);
        total = t;
        // A channel with nothing measured reads neutral.
        let seen = t.count > vec4<f32>(0.0);
        values = Values(
            select(vec4<f32>(0.0), t.lo, seen),
            select(vec4<f32>(1.0), t.hi, seen),
            select(vec4<f32>(0.5), t.sum / max(t.count, vec4<f32>(1.0)), seen),
        );
    }
}
"""
