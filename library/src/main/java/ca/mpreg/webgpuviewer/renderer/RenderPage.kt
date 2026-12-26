package ca.mpreg.webgpuviewer.renderer

import android.graphics.RectF
import androidx.webgpu.BlendFactor
import androidx.webgpu.BlendOperation
import androidx.webgpu.CompareFunction
import androidx.webgpu.FilterMode
import androidx.webgpu.GPUBindGroupDescriptor
import androidx.webgpu.GPUBindGroupEntry
import androidx.webgpu.GPUBlendComponent
import androidx.webgpu.GPUBlendState
import androidx.webgpu.GPUColorTargetState
import androidx.webgpu.GPUConstantEntry
import androidx.webgpu.GPUDepthStencilState
import androidx.webgpu.GPUFragmentState
import androidx.webgpu.GPUPrimitiveState
import androidx.webgpu.GPURenderPassEncoder
import androidx.webgpu.GPURenderPipeline
import androidx.webgpu.GPURenderPipelineDescriptor
import androidx.webgpu.GPUSamplerDescriptor
import androidx.webgpu.GPUShaderModule
import androidx.webgpu.GPUShaderModuleDescriptor
import androidx.webgpu.GPUShaderSourceWGSL
import androidx.webgpu.GPUStencilFaceState
import androidx.webgpu.GPUTexture
import androidx.webgpu.GPUTextureView
import androidx.webgpu.GPUVertexState
import androidx.webgpu.OptionalBool
import androidx.webgpu.PrimitiveTopology.Companion.TriangleList
import androidx.webgpu.TextureFormat
import ca.mpreg.webgpuviewer.filter.Lut3dTexture
import ca.mpreg.webgpuviewer.renderer.RenderPage.HEADER
import ca.mpreg.webgpuviewer.renderer.RenderPage.TILE_HEADER
import ca.mpreg.webgpuviewer.renderer.RenderPage.TILE_SAMPLER_FS
import ca.mpreg.webgpuviewer.renderer.RenderPage.draw
import ca.mpreg.webgpuviewer.renderer.RenderPage.drawMaskedRect
import ca.mpreg.webgpuviewer.renderer.RenderPage.drawTile
import ca.mpreg.webgpuviewer.renderer.RenderPage.plainVariant
import ca.mpreg.webgpuviewer.renderer.RenderPage.render
import ca.mpreg.webgpuviewer.renderer.RenderPage.renderFast
import ca.mpreg.webgpuviewer.renderer.RenderPage.samplerVariant
import ca.mpreg.webgpuviewer.renderer.RenderPage.variantFor
import ca.mpreg.webgpuviewer.viewer.ImagePage
import ca.mpreg.webgpuviewer.viewer.StripEdges
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Draws a single image into a render pass. Every path that draws a page's live content comes
 * through here: the continuous viewer and the paged viewer when no page turn is in flight.
 * [ImagePage.ImageSingle.renderPage]/[ImagePage.ImageSingle.renderBackground] are the page-level
 * counterparts, sharing [variantFor]/[drawTile]/[drawMaskedRect] with this object.
 *
 * Three shaders, picked per call:
 *  - [render] - the resolve a [Sampler] supplies, in linear light: Catmull-Rom magnifying, a box
 *    filter minifying, unless [TileRenderer]'s samplers say otherwise. Sharp and expensive, so
 *    bound to a fixed 2x2-tile window - safe only because its one caller, [TileRenderer]'s tile
 *    generation, always targets a single tile-sized destination.
 *  - [renderFast] - one bilinear tap per pixel, also in linear light (so a [TileRenderer] tile
 *    popping in over it never shows a brightness seam) unless the device can't sample that way, see
 *    [drawTile], or unless called with `linear = false`,
 *    which skips the sRGB<->linear round trip for [ImagePage.ImageSingle.highQuality] false content where
 *    that correctness isn't worth the cost. Draws every tile the viewport overlaps separately,
 *    so the viewport can be any size or position without a window falling short.
 *
 * A cached transition's own snapshot seeds with [ImagePage.ImageSingle.renderPage] (`masked = false`),
 * then layers in [TileRenderer]'s tiles as they land - see [Transition.getCachedTexture].
 */
object RenderPage {
    private val device get() = WebGpuRenderer.device

    // Each exactly its struct's size: setImmediates sends the whole capacity.
    private val quadBytes = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(PLACEMENT_BYTES + 16).order(ByteOrder.nativeOrder())
    }
    private val tileBytes = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(PLACEMENT_BYTES + 16).order(ByteOrder.nativeOrder())
    }

    /** dst_rect, src_rect, content, dst_size - the part [HEADER] and [TILE_HEADER] share. */
    internal const val PLACEMENT_BYTES = 48

    private fun putPlacement(buffer: ByteBuffer, p: Image.Placement, dst: GPUTexture) {
        buffer.putFloat(p.dstLeft)
        buffer.putFloat(p.dstTop)
        buffer.putFloat(p.dstLeft + p.dstWidth)
        buffer.putFloat(p.dstTop + p.dstHeight)
        buffer.putFloat(p.srcLeft)
        buffer.putFloat(p.srcTop)
        buffer.putFloat(p.srcLeft + p.srcWidth)
        buffer.putFloat(p.srcTop + p.srcHeight)
        buffer.putFloat(p.contentWidth)
        buffer.putFloat(p.contentHeight)
        buffer.putFloat(dst.width.toFloat())
        buffer.putFloat(dst.height.toFloat())
    }

    /**
     * One of the three shaders, with a pipeline built per target format on first use.
     *
     * Per format because a pipeline bakes its colour target's: the same shader draws an SDR page
     * into an 8-bit target and an HDR page into a float one, often in the same frame.
     */
    internal class Variant(build: (format: Int, lut: Boolean) -> GPURenderPipeline) {
        private val plain = FormatKeyed { build(it, false) }
        private val withLut = FormatKeyed { build(it, true) }
        fun pipeline(format: Int, lut: Boolean = false): GPURenderPipeline =
            (if (lut) withLut else plain)[format]
    }

    /**
     * This frame's image LUT, null for none. Set by [TileRenderer.newFrame]; frames hold the render
     * mutex, so one global serves every viewer. Tile draws only: [render] also feeds
     * [ImageFilterChain], and its tiles get the LUT when [TileRenderer] blits them.
     */
    internal var lut: Lut3dTexture? = null

    private fun tileHeader(lut: Boolean) =
        TILE_HEADER + if (lut) Lut3dTexture.wgsl(0, 2) else NO_LUT

    private fun filteredHeader(lut: Boolean) =
        FILTERED_HEADER + if (lut) Lut3dTexture.wgsl(0, 2) else NO_LUT

    /** How [drawTile] resolves a tile: in [linear] light or not, for a pass with [depthStencil]'s attachment. */
    internal class TileVariant(val linear: Boolean, val depthStencil: GPUDepthStencilState?) {
        /** Reads all four texels itself, from the tiles next to this one where it must. */
        val fourReads = Variant { format, lut ->
            buildPipeline(
                tileHeader(lut) + TILE_VS_MAIN + if (linear) TILE_SAMPLER_FS else TILE_PLAIN_FS,
                format, depthStencil,
            )
        }

        /** The texture unit's own blend: linear light if it reads an sRGB view, whose colours come decoded. */
        val oneRead = Variant { format, lut ->
            buildPipeline(
                filteredHeader(lut) + if (linear) FILTERED_LINEAR_FS else FILTERED_PLAIN_FS,
                format, depthStencil,
            )
        }

        /** As this, without linear light. */
        val plain: TileVariant by lazy { if (linear) TileVariant(false, depthStencil) else this }
    }

    // Every caller of renderFast is inside ImageViewerState/ImageViewerContinuousState's own
    // render pass, which always attaches TileRenderer's stencil buffer (see [stencilViewFor]) -
    // so these pipelines can carry the stencil test directly, skipping a pixel
    // TileRenderer's blit already wrote (stencil == 1) instead of shading it a second time.
    private val uncoveredOnly = GPUDepthStencilState(
        format = TextureFormat.Stencil8,
        depthWriteEnabled = OptionalBool.False,
        depthCompare = CompareFunction.Always,
        stencilFront = GPUStencilFaceState(compare = CompareFunction.NotEqual),
        stencilBack = GPUStencilFaceState(compare = CompareFunction.NotEqual),
        stencilReadMask = 0xFF,
    )

    // A no-op stencil state (always passes, never writes), purely to be valid in that same pass.
    private val noStencilTest = GPUDepthStencilState(
        format = TextureFormat.Stencil8,
        depthWriteEnabled = OptionalBool.False,
        depthCompare = CompareFunction.Always,
    )

    private val samplerVariant = TileVariant(linear = true, uncoveredOnly)
    private val plainVariantMasked = TileVariant(linear = false, noStencilTest)

    // Stencil-free, for Transition's cache-seed pass, which has no stencil attachment: it fills once,
    // then tiles blit on top in later passes via ordinary blending.
    private val samplerVariantUnmasked = TileVariant(linear = true, null)
    private val plainVariant = TileVariant(linear = false, null)

    private val tileSampler by lazy {
        device.createSampler(
            GPUSamplerDescriptor(magFilter = FilterMode.Linear, minFilter = FilterMode.Linear)
        )
    }

    /** Pipelines for enlarging and shrinking draws, held until [release]. Render thread. */
    internal class Filtered(var magnify: Sampler, var minify: Sampler) {
        private val up = SamplerPipelines("resolve") { s, format -> buildResolve(s, format) }
        private val down = SamplerPipelines("resolve") { s, format -> buildResolve(s, format) }

        fun pipeline(shrinking: Boolean, format: Int): GPURenderPipeline =
            if (shrinking) down.pipeline(minify, format) else up.pipeline(magnify, format)

        fun release() {
            up.release()
            down.release()
        }
    }

    private fun buildResolve(sampler: Sampler, format: Int) = buildPipeline(
        HEADER + VS_MAIN + sampler.code + RESOLVE_MAIN, format, constants = sampler.constants()
    )

    /** Uncached, for [Sampler.validate]. Render thread. */
    internal fun buildResolve(sampler: Sampler) {
        buildResolve(sampler, TextureFormat.RGBA8Unorm).close()
    }

    private fun buildPipeline(
        code: String,
        format: Int,
        depthStencil: GPUDepthStencilState? = null,
        constants: Array<GPUConstantEntry> = emptyArray(),
    ): GPURenderPipeline {
        val shaderModule = device.createShaderModule(
            GPUShaderModuleDescriptor(shaderSourceWGSL = GPUShaderSourceWGSL(code))
        )

        // The pipeline keeps its own reference to the module.
        try {
            return createPipeline(shaderModule, format, depthStencil, constants)
        } finally {
            shaderModule.close()
        }
    }

    private fun createPipeline(
        shaderModule: GPUShaderModule,
        format: Int,
        depthStencil: GPUDepthStencilState?,
        constants: Array<GPUConstantEntry>,
    ): GPURenderPipeline {
        return device.createRenderPipeline(
            GPURenderPipelineDescriptor(
                vertex = GPUVertexState(shaderModule, entryPoint = "vs_main"),
                fragment = GPUFragmentState(
                    shaderModule, entryPoint = "fs_main", constants = constants, targets = arrayOf(
                        GPUColorTargetState(
                            format = format, blend = GPUBlendState(
                                color = GPUBlendComponent(
                                    srcFactor = BlendFactor.SrcAlpha,
                                    dstFactor = BlendFactor.OneMinusSrcAlpha,
                                    operation = BlendOperation.Add
                                ), alpha = GPUBlendComponent(
                                    srcFactor = BlendFactor.One,
                                    dstFactor = BlendFactor.OneMinusSrcAlpha,
                                    operation = BlendOperation.Add
                                )
                            )
                        )
                    )
                ),
                primitive = GPUPrimitiveState(topology = TriangleList),
                depthStencil = depthStencil,
            )
        )
    }

    /**
     * As [ca.mpreg.webgpuviewer.draw.Draw.rect], but with a no-op stencil state declared so it's
     * valid to use inside ImageViewerState/Continuous's stencil-attached pass - the shared
     * [ca.mpreg.webgpuviewer.draw.Draw.rect] pipeline has none, and every other place it's used
     * (transitions, etc.) has no stencil attachment at all, so it can't just gain one here.
     * [ImagePage.ImageSingle.renderPage]'s background rect is the only thing that needs this twin.
     */
    private const val MASKED_RECT_SHADER = """
struct Params {
    rect: vec4<f32>,
    color: vec4<f32>,
}

var<immediate> params: Params;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0)
    );

    let pos = positions[vertex_index];
    let x = mix(params.rect.x, params.rect.z, pos.x);
    let y = mix(params.rect.y, params.rect.w, pos.y);

    var out: VertexOutput;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return params.color;
}
"""

    private val maskedRectPipelines = FormatKeyed { format ->
        val shaderModule = device.createShaderModule(
            GPUShaderModuleDescriptor(shaderSourceWGSL = GPUShaderSourceWGSL(MASKED_RECT_SHADER))
        )
        device.createRenderPipeline(
            GPURenderPipelineDescriptor(
                vertex = GPUVertexState(module = shaderModule, entryPoint = "vs_main"),
                fragment = GPUFragmentState(
                    module = shaderModule, entryPoint = "fs_main", targets = arrayOf(
                        GPUColorTargetState(
                            format = format, blend = GPUBlendState(
                                color = GPUBlendComponent(
                                    srcFactor = BlendFactor.SrcAlpha,
                                    dstFactor = BlendFactor.OneMinusSrcAlpha,
                                    operation = BlendOperation.Add
                                ), alpha = GPUBlendComponent(
                                    srcFactor = BlendFactor.One,
                                    dstFactor = BlendFactor.OneMinusSrcAlpha,
                                    operation = BlendOperation.Add
                                )
                            )
                        )
                    )
                ),
                primitive = GPUPrimitiveState(topology = TriangleList),
                depthStencil = GPUDepthStencilState(
                    format = TextureFormat.Stencil8,
                    depthWriteEnabled = OptionalBool.False,
                    depthCompare = CompareFunction.Always,
                )
            )
        )
    }

    private val maskedRectByteBuffer = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(32).order(ByteOrder.nativeOrder())
    }

    internal fun drawMaskedRect(
        pass: GPURenderPassEncoder,
        /** Format of [pass]'s colour attachment - see [Variant]. */
        format: Int,
        x1: Float,
        y1: Float,
        x2: Float,
        y2: Float,
        color: Int
    ) {
        val r = ((color shr 16) and 0xFF) / 255f
        val g = ((color shr 8) and 0xFF) / 255f
        val b = (color and 0xFF) / 255f
        val a = ((color ushr 24) and 0xFF) / 255f

        val byteBuffer = maskedRectByteBuffer.get()
        byteBuffer.clear()
        byteBuffer.putFloat(x1)
        byteBuffer.putFloat(y1)
        byteBuffer.putFloat(x2)
        byteBuffer.putFloat(y2)
        byteBuffer.putFloat(r)
        byteBuffer.putFloat(g)
        byteBuffer.putFloat(b)
        byteBuffer.putFloat(a)
        byteBuffer.flip()

        pass.setPipeline(maskedRectPipelines[format])
        pass.setImmediates(0, byteBuffer)
        pass.draw(6)
    }

    /**
     * Immediates, bindings and source helpers shared by both resolves. Geometry comes from the CPU:
     * [dst_rect] in target pixels, [src_rect] the window texels mapped onto it, [content] the
     * window's image texels. Texture sizes never enter in - tiles may be padded (see [Mipmap]),
     * and reads clamp to [content].
     */
    private const val HEADER = """
struct Uniforms {
    dst_rect: vec4<f32>,
    src_rect: vec4<f32>,
    content: vec2<f32>,
    dst_size: vec2<f32>,
    tile_size: f32,
}

var<immediate> transform: Uniforms;
@group(0) @binding(1) var src_tex0: texture_2d<f32>;
@group(0) @binding(2) var src_tex1: texture_2d<f32>;
@group(0) @binding(3) var src_tex2: texture_2d<f32>;
@group(0) @binding(4) var src_tex3: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

/** The window position, in texels, that [uv] across the destination maps to. */
fn src_at(uv: vec2<f32>) -> vec2<f32> {
    return mix(transform.src_rect.xy, transform.src_rect.zw, uv);
}

/** Source texels one destination pixel spans. */
fn src_per_dst() -> vec2<f32> {
    return (transform.src_rect.zw - transform.src_rect.xy) /
        (transform.dst_rect.zw - transform.dst_rect.xy);
}

fn tileLoad(i: i32, pos: vec2<i32>) -> vec4<f32> {
    if (i == 0) { return textureLoad(src_tex0, pos, 0); }
    if (i == 1) { return textureLoad(src_tex1, pos, 0); }
    if (i == 2) { return textureLoad(src_tex2, pos, 0); }
    return textureLoad(src_tex3, pos, 0);
}

// Fetch by position across the whole quad, picking the tile the position falls in. This is what
// makes filtering work at a tile boundary: the four slots are separate textures, so anything
// that resolves within one tile has no access to its neighbour's edge texels.
fn load(pos: vec2<i32>) -> vec4<f32> {
    let ts = i32(transform.tile_size);
    let tile_x = select(0, 1, pos.x >= ts);
    let tile_y = select(0, 1, pos.y >= ts);
    let idx = tile_y * 2 + tile_x;

    let pos0 = pos - vec2<i32>(tile_x, tile_y) * ts;
    return tileLoad(idx, pos0);
}
"""

    private const val VS_MAIN = """
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), // Top-left
        vec2<f32>(0.0, 1.0), // Bottom-left
        vec2<f32>(1.0, 0.0), // Top-right
        vec2<f32>(1.0, 0.0), // Top-right
        vec2<f32>(0.0, 1.0), // Bottom-left
        vec2<f32>(1.0, 1.0)  // Bottom-right
    );

    let uv = uvs[vertex_index];
    let pixel_pos = mix(transform.dst_rect.xy, transform.dst_rect.zw, uv);

    // Target pixels to NDC, y flipped.
    var out: VertexOutput;
    out.position = vec4<f32>(
        (pixel_pos.x / transform.dst_size.x) * 2.0 - 1.0,
        1.0 - (pixel_pos.y / transform.dst_size.y) * 2.0,
        0.0, 1.0
    );
    out.uv = uv;
    return out;
}
"""

    /**
     * Immediates, bindings and vertex stage shared by [renderFast] and
     * [ImagePage.ImageSingle.renderPage]'s per-tile draws - one tile a draw, with the tiles right
     * of and below it for reads past its far edges. As [HEADER], [dst_rect] and [src_rect] place
     * it and [content] is the tile's image texels, padding excluded.
     */
    private const val TILE_HEADER = """
struct TileUniforms {
    dst_rect: vec4<f32>,
    src_rect: vec4<f32>,
    content: vec2<f32>,
    dst_size: vec2<f32>,
    // Texels reads clamp to: min.xy, max.zw, exclusive.
    read_rect: vec4<f32>,
}

var<immediate> transform: TileUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(4) var src_right: texture_2d<f32>;
@group(0) @binding(5) var src_down: texture_2d<f32>;
@group(0) @binding(6) var src_corner: texture_2d<f32>;

fn tile_load(p: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(transform.content);
    let past = p >= size;
    if (past.x && past.y) {
        return textureLoad(src_corner, p - size, 0);
    }
    if (past.x) {
        return textureLoad(src_right, vec2<i32>(p.x - size.x, p.y), 0);
    }
    if (past.y) {
        return textureLoad(src_down, vec2<i32>(p.x, p.y - size.y), 0);
    }
    return textureLoad(src_tex, p, 0);
}

struct TileVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn tile_to_linear(srgb: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(pow(max(srgb.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), srgb.a);
}

fn tile_to_srgb(linear_rgb: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(pow(max(linear_rgb.rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)), linear_rgb.a);
}
"""

    private const val NO_LUT = """
fn apply_lut(rgb: vec3<f32>) -> vec3<f32> {
    return rgb;
}
"""

    private const val TILE_VS_MAIN = """
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> TileVertexOutput {
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0)
    );

    let uv = uvs[vertex_index];
    let pixel_pos = mix(transform.dst_rect.xy, transform.dst_rect.zw, uv);

    var out: TileVertexOutput;
    out.position = vec4<f32>(
        (pixel_pos.x / transform.dst_size.x) * 2.0 - 1.0,
        1.0 - (pixel_pos.y / transform.dst_size.y) * 2.0,
        0.0, 1.0
    );
    out.uv = uv;
    return out;
}
"""

    /**
     * Fragment stage for [renderFast]: one bilinear resolve per pixel, in approximate
     * (gamma-2.2) linear light - see [tile_to_linear]/[tile_to_srgb].
     */
    private const val TILE_SAMPLER_FS = """
@fragment
fn fs_main(in: TileVertexOutput) -> @location(0) vec4<f32> {
    let pos = mix(transform.src_rect.xy, transform.src_rect.zw, in.uv);
    let p = pos - 0.5;
    let base = floor(p);

    let min_coord = vec2<i32>(transform.read_rect.xy);
    let max_coord = vec2<i32>(transform.read_rect.zw) - 1;
    let i0 = clamp(vec2<i32>(base), min_coord, max_coord);
    let i1 = clamp(vec2<i32>(base) + 1, min_coord, max_coord);
    let f = p - base;

    let c00 = tile_to_linear(tile_load(vec2<i32>(i0.x, i0.y)));
    let c10 = tile_to_linear(tile_load(vec2<i32>(i1.x, i0.y)));
    let c01 = tile_to_linear(tile_load(vec2<i32>(i0.x, i1.y)));
    let c11 = tile_to_linear(tile_load(vec2<i32>(i1.x, i1.y)));

    let linear_col = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
    let col = tile_to_srgb(linear_col);
    return vec4<f32>(apply_lut(col.rgb) * col.a, col.a);
}
"""

    /**
     * Fragment stage for `linear = false`: [TILE_SAMPLER_FS]'s bilinear tap with the sRGB<->linear
     * round trip removed - see the class doc for the tradeoff this makes.
     */
    private const val TILE_PLAIN_FS = """
@fragment
fn fs_main(in: TileVertexOutput) -> @location(0) vec4<f32> {
    let pos = mix(transform.src_rect.xy, transform.src_rect.zw, in.uv);
    let p = pos - 0.5;
    let base = floor(p);

    let min_coord = vec2<i32>(transform.read_rect.xy);
    let max_coord = vec2<i32>(transform.read_rect.zw) - 1;
    let i0 = clamp(vec2<i32>(base), min_coord, max_coord);
    let i1 = clamp(vec2<i32>(base) + 1, min_coord, max_coord);
    let f = p - base;

    let c00 = tile_load(vec2<i32>(i0.x, i0.y));
    let c10 = tile_load(vec2<i32>(i1.x, i0.y));
    let c01 = tile_load(vec2<i32>(i0.x, i1.y));
    let c11 = tile_load(vec2<i32>(i1.x, i1.y));

    let col = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
    return vec4<f32>(apply_lut(col.rgb) * col.a, col.a);
}
"""

    /**
     * Bindings and vertex stage of the one-read shaders. As [TILE_HEADER], but [src_rect] and [read_rect]
     * are in texture coordinates, the latter the texel centres the read clamps to, inclusive.
     */
    private const val FILTERED_HEADER = """
struct TileUniforms {
    dst_rect: vec4<f32>,
    src_rect: vec4<f32>,
    content: vec2<f32>,
    dst_size: vec2<f32>,
    read_rect: vec4<f32>,
}

var<immediate> transform: TileUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(4) var src_sampler: sampler;

struct TileVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> TileVertexOutput {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0)
    );

    let corner = corners[vertex_index];
    let pixel_pos = mix(transform.dst_rect.xy, transform.dst_rect.zw, corner);

    var out: TileVertexOutput;
    out.position = vec4<f32>(
        (pixel_pos.x / transform.dst_size.x) * 2.0 - 1.0,
        1.0 - (pixel_pos.y / transform.dst_size.y) * 2.0,
        0.0, 1.0
    );
    out.uv = mix(transform.src_rect.xy, transform.src_rect.zw, corner);
    return out;
}

fn read(uv: vec2<f32>) -> vec4<f32> {
    let at = clamp(uv, transform.read_rect.xy, transform.read_rect.zw);
    return textureSampleLevel(src_tex, src_sampler, at, 0.0);
}
"""

    private const val FILTERED_PLAIN_FS = """
@fragment
fn fs_main(in: TileVertexOutput) -> @location(0) vec4<f32> {
    let col = read(in.uv);
    return vec4<f32>(apply_lut(col.rgb) * col.a, col.a);
}
"""

    /** The sRGB curve through square roots, a fraction of a [pow]'s cost and within half an 8-bit step. */
    private const val FILTERED_LINEAR_FS = """
fn encode(c: vec3<f32>) -> vec3<f32> {
    let s1 = sqrt(c);
    let s2 = sqrt(s1);
    let s3 = sqrt(s2);
    let curve = 0.585122381 * s1 + 0.783140355 * s2 - 0.368262736 * s3;
    return select(curve, 12.92 * c, c < vec3<f32>(0.0031308));
}

@fragment
fn fs_main(in: TileVertexOutput) -> @location(0) vec4<f32> {
    let col = read(in.uv);
    return vec4<f32>(apply_lut(encode(col.rgb)) * col.a, col.a);
}
"""

    /**
     * [Sampler] host for the window, with [HEADER]'s `load`: the bounds over its image texels,
     * padding excluded, and a fragment stage drawing `resolve`'s colour premultiplied.
     */
    private const val RESOLVE_MAIN = """
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // The pixel centre maps to the footprint's middle, so the start is half a footprint back.
    let size = src_per_dst();
    let bounds = vec4<i32>(vec2<i32>(0), vec2<i32>(transform.content) - 1);
    let c = resolve(src_at(in.uv) - 0.5 * size, size, bounds);
    // Colour unclamped: an HDR tile's is legitimately outside [0,1].
    let a = clamp(c.a, 0.0, 1.0);
    return vec4<f32>(c.rgb * a, a);
}
"""

    /**
     * Draw an image into [pass] with the filtered shader. Takes a pass rather than an encoder so
     * a whole frame's draws can share one - a pass per image costs an attachment load/store each,
     * which dominates frame cost on tile-based GPUs. Opening/ending the pass is the caller's job.
     */
    internal fun render(
        pass: GPURenderPassEncoder,
        image: Image,
        dst: GPUTexture,
        x: Float,
        y: Float,
        scale: Float,
        filtered: Filtered,
        /** See [Image.prepareForRender]. */
        extend: Extend? = null,
        /** See [Image.prepareForRender]. */
        levelZero: Boolean = false,
        /** See [Image.prepareForRender]. */
        source: Mipmap? = null,
    ) {
        val res = image.prepareForRender(dst, x, y, scale, extend, levelZero, source) ?: return
        // Decided here rather than per fragment: it is one value for the whole draw, and a shader
        // carrying both resolves needs registers for the union of them. Against
        // [Image.MipMapForDraw.scale], not the caller's - picking a mip level moves the scale the
        // draw resolves at, and moves it toward 1, the very boundary being tested.
        draw(pass, dst, res, filtered.pipeline(res.scale < 1f, dst.format))
    }

    /** Picks one of the 4 tile variants - shared by [renderFast] and [ImagePage.ImageSingle.renderPage]. */
    internal fun variantFor(linear: Boolean, masked: Boolean): TileVariant = when {
        linear && masked -> samplerVariant
        linear -> samplerVariantUnmasked
        masked -> plainVariantMasked
        else -> plainVariant
    }

    /**
     * Draw an image into [pass], one bilinear tap per pixel. [linear] picks [samplerVariant]'s
     * linear-light gamma correction over [plainVariant]'s straight sRGB sampling - pass `false`
     * for [ImagePage.ImageSingle.highQuality] false content. [masked] picks the twin valid inside a
     * stencil-attached pass; pass `false` only when the pass has no stencil attachment.
     */
    internal fun renderFast(
        pass: GPURenderPassEncoder,
        image: Image,
        dst: GPUTexture,
        x: Float,
        y: Float,
        scale: Float,
        linear: Boolean = true,
        masked: Boolean = true,
        /** Only this part of [image], in its pixels, in place - see [Image.prepareTilesForRender]. */
        src: RectF? = null,
        filtered: ImageFilterChain.Regions? = null,
        edges: StripEdges? = null,
    ) = renderImageTiled(pass, image, dst, x, y, scale, variantFor(linear, masked), src, filtered, edges)

    /**
     * As [render], for [renderFast]/[ImagePage.ImageSingle.renderPage] - draws every tile
     * separately. [filtered]'s made parts come from its level, the rest from [image],
     * each once: drawn over each other, a translucent page would blend twice.
     */
    internal fun renderImageTiled(
        pass: GPURenderPassEncoder,
        image: Image,
        dst: GPUTexture,
        x: Float,
        y: Float,
        scale: Float,
        variant: TileVariant,
        src: RectF? = null,
        filtered: ImageFilterChain.Regions? = null,
        edges: StripEdges? = null,
    ) {
        val regions = filtered
        if (regions == null) {
            for (tile in image.prepareTilesForRender(dst, x, y, scale, src, edges = edges)) {
                drawTile(pass, dst, tile, variant, image.useImageLut)
            }
            return
        }
        val crop = src ?: image.cropRect?.let(::RectF)
        fun part(rect: ImageRect, source: Mipmap?, read: ImageRect?) {
            val r = RectF(rect.left, rect.top, rect.right, rect.bottom)
            if (crop != null && !r.intersect(crop)) return
            val limit = read?.let { RectF(it.left, it.top, it.right, it.bottom) }
            for (tile in image.prepareTilesForRender(dst, x, y, scale, r, source, limit, edges)) {
                drawTile(pass, dst, tile, variant, image.useImageLut)
            }
        }
        regions.unmade.forEach { part(it, null, null) }
        regions.level?.let { level -> regions.made.forEach { part(it.rect, level, it.read) } }
    }

    private fun draw(
        pass: GPURenderPassEncoder,
        dst: GPUTexture,
        res: Image.MipMapForDraw,
        pipeline: GPURenderPipeline,
    ) {
        val byteBuffer = quadBytes.get()
        byteBuffer.clear()
        putPlacement(byteBuffer, res.placement, dst)
        byteBuffer.putFloat(res.mipmap.tilesize.toFloat())
        // Struct padding.
        byteBuffer.putFloat(0f).putFloat(0f).putFloat(0f)
        byteBuffer.flip()

        val entries = res.quad.tileViews.mapIndexed { i, view ->
            GPUBindGroupEntry(1 + i, textureView = view)
        }.toTypedArray()

        pass.setPipeline(pipeline)
        pass.setImmediates(0, byteBuffer)
        pass.setTransientBindGroup(
            0, device.createBindGroup(
                GPUBindGroupDescriptor(layout = pipeline.groupLayout(), entries = entries)
            )
        )

        pass.draw(6)
    }

    /**
     * Draws [tile], its texture unit doing the filtering: four reads and a power curve per pixel kept a weak
     * GPU busy for longer than a frame. Only the last texel at an edge shared with the next tile takes
     * [drawFourReads], for that tile's half of it.
     */
    internal fun drawTile(
        pass: GPURenderPassEncoder,
        dst: GPUTexture,
        tile: Image.TileForDraw,
        variant: TileVariant,
        useLut: Boolean,
    ) {
        // Without linear light in hardware, plain throughout: the difference is small, the four reads' cost isn't.
        val variant = if (WebGpuRenderer.srgbViews || tile.texture.format != TextureFormat.RGBA8Unorm) {
            variant
        } else {
            variant.plain
        }
        val view = if (variant.linear) tile.srgbView else tile.view
        if (view == null) {
            drawFourReads(pass, dst, tile, tile.placement, variant, useLut)
            return
        }

        val p = tile.placement
        val right = p.srcLeft + p.srcWidth
        val bottom = p.srcTop + p.srcHeight
        // A read limit past the content reaches the next tile's texels, from half a texel before the edge.
        val innerRight = if (tile.read[2] > p.contentWidth) min(right, p.contentWidth - 0.5f) else right
        val innerBottom = if (tile.read[3] > p.contentHeight) min(bottom, p.contentHeight - 0.5f) else bottom
        if (innerRight > p.srcLeft && innerBottom > p.srcTop) {
            drawOneRead(
                pass, dst, tile, p.part(p.srcLeft, p.srcTop, innerRight, innerBottom),
                variant, view, useLut,
            )
        }
        if (innerRight < right) {
            val left = max(innerRight, p.srcLeft)
            drawFourReads(pass, dst, tile, p.part(left, p.srcTop, right, bottom), variant, useLut)
        }
        if (innerBottom < bottom && innerRight > p.srcLeft) {
            val top = max(innerBottom, p.srcTop)
            drawFourReads(pass, dst, tile, p.part(p.srcLeft, top, innerRight, bottom), variant, useLut)
        }
    }

    /** The part of this placement showing texels [left], [top] to [right], [bottom], in place. */
    private fun Image.Placement.part(left: Float, top: Float, right: Float, bottom: Float): Image.Placement {
        val sx = dstWidth / srcWidth
        val sy = dstHeight / srcHeight
        return Image.Placement(
            dstLeft + sx * (left - srcLeft), dstTop + sy * (top - srcTop),
            sx * (right - left), sy * (bottom - top),
            left, top, right - left, bottom - top,
            contentWidth, contentHeight,
        )
    }

    private fun drawOneRead(
        pass: GPURenderPassEncoder,
        dst: GPUTexture,
        tile: Image.TileForDraw,
        placement: Image.Placement,
        variant: TileVariant,
        view: GPUTextureView,
        useLut: Boolean,
    ) {
        val lut = if (useLut) lut else null
        // The texture's size, padding and all: that is what coordinates are fractions of.
        val w = tile.texture.width.toFloat()
        val h = tile.texture.height.toFloat()
        val byteBuffer = tileBytes.get()
        byteBuffer.clear()
        putPlacement(
            byteBuffer,
            Image.Placement(
                placement.dstLeft, placement.dstTop, placement.dstWidth, placement.dstHeight,
                placement.srcLeft / w, placement.srcTop / h, placement.srcWidth / w, placement.srcHeight / h,
                placement.contentWidth, placement.contentHeight,
            ),
            dst,
        )
        byteBuffer.putFloat((tile.read[0] + 0.5f) / w)
        byteBuffer.putFloat((tile.read[1] + 0.5f) / h)
        byteBuffer.putFloat((min(tile.read[2], placement.contentWidth) - 0.5f) / w)
        byteBuffer.putFloat((min(tile.read[3], placement.contentHeight) - 0.5f) / h)
        byteBuffer.flip()
        val entries = arrayOf(
            GPUBindGroupEntry(1, textureView = view),
            GPUBindGroupEntry(4, sampler = tileSampler),
        )
        drawBound(pass, byteBuffer, variant.oneRead.pipeline(dst.format, lut != null), entries, lut)
    }

    private fun drawFourReads(
        pass: GPURenderPassEncoder,
        dst: GPUTexture,
        tile: Image.TileForDraw,
        placement: Image.Placement,
        variant: TileVariant,
        useLut: Boolean,
    ) {
        val lut = if (useLut) lut else null
        val byteBuffer = tileBytes.get()
        byteBuffer.clear()
        putPlacement(byteBuffer, placement, dst)
        tile.read.forEach { byteBuffer.putFloat(it) }
        byteBuffer.flip()
        val entries = arrayOf(
            GPUBindGroupEntry(1, textureView = tile.view),
            GPUBindGroupEntry(4, textureView = tile.right),
            GPUBindGroupEntry(5, textureView = tile.down),
            GPUBindGroupEntry(6, textureView = tile.corner),
        )
        drawBound(pass, byteBuffer, variant.fourReads.pipeline(dst.format, lut != null), entries, lut)
    }

    private fun drawBound(
        pass: GPURenderPassEncoder,
        immediates: ByteBuffer,
        pipeline: GPURenderPipeline,
        entries: Array<GPUBindGroupEntry>,
        lut: Lut3dTexture?,
    ) {
        pass.setPipeline(pipeline)
        pass.setImmediates(0, immediates)
        // [uncoveredOnly] tests against 1 - see [TileRenderer.blitPipelineStencilWrite], the only thing
        // that ever writes this attachment. Pipelines without the test ignore it.
        pass.setStencilReference(1)
        val all = if (lut == null) {
            entries
        } else {
            entries + arrayOf(
                GPUBindGroupEntry(2, textureView = lut.view!!),
                GPUBindGroupEntry(3, sampler = lut.sampler),
            )
        }
        pass.setTransientBindGroup(
            0, device.createBindGroup(
                GPUBindGroupDescriptor(layout = pipeline.groupLayout(), entries = all)
            )
        )
        pass.draw(6)
    }
}
