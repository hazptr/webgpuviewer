package ca.mpreg.webgpuviewer.renderer

import android.util.Log
import androidx.webgpu.BufferUsage
import androidx.webgpu.ErrorFilter
import androidx.webgpu.ErrorType
import androidx.webgpu.FilterMode
import androidx.webgpu.GPUBindGroup
import androidx.webgpu.GPUBindGroupDescriptor
import androidx.webgpu.GPUBindGroupEntry
import androidx.webgpu.GPUBuffer
import androidx.webgpu.GPUBufferDescriptor
import androidx.webgpu.GPUCommandEncoder
import androidx.webgpu.GPUComputePassDescriptor
import androidx.webgpu.GPUComputePipeline
import androidx.webgpu.GPUComputePipelineDescriptor
import androidx.webgpu.GPUComputeState
import androidx.webgpu.GPUConstantEntry
import androidx.webgpu.GPUDevice
import androidx.webgpu.GPUExtent3D
import androidx.webgpu.GPUPassTimestampWrites
import androidx.webgpu.GPUSampler
import androidx.webgpu.GPUSamplerDescriptor
import androidx.webgpu.GPUShaderModuleDescriptor
import androidx.webgpu.GPUShaderSourceWGSL
import androidx.webgpu.GPUTextureDescriptor
import androidx.webgpu.GPUTextureView
import androidx.webgpu.TextureFormat
import androidx.webgpu.TextureUsage
import ca.mpreg.webgpuviewer.renderer.ImageFilterWgsl.Companion.TEST_SIDE
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.coroutines.EmptyCoroutineContext

/**
 * The only [ImageFilter]: passes, textures, bindings, sizes and the scales it runs at all come from
 * WGSL source with mpv-user-shader-style pass headers, run per image block.
 *
 * Nothing here knows the network. `HOOKED` is the block, a pass without `//!SAVE` replaces it, and
 * textures between passes are sized from the block and reused once their last reader has run.
 *
 * A block runs the passes whose `//!WHEN` accepts the page scale, or none. Bindings hold while the
 * block size, those passes and the [params] do, so a block costs one `dispatchWorkgroups` per pass
 * in one compute pass.
 *
 * Holds GPU objects for one chain's block size: one viewer per instance. If the device can't
 * build it, or runs out of memory doing so, [supported] goes false for good.
 *
 * @throws IllegalArgumentException if [source] is not in that format.
 */
class ImageFilterWgsl(source: String, private val label: String = "Wgsl") : ImageFilter() {

    private val network = WgslNetwork.parse(source)

    init {
        require(network.stages.isNotEmpty()) { "$label: no pass" }
    }

    /** What the WGSL type holds as a Float; a constant outside fails the pipeline. */
    enum class ParamType(
        internal val wgsl: String,
        internal val lowest: kotlin.Float,
        internal val highest: kotlin.Float,
    ) {
        Float("f32", -kotlin.Float.MAX_VALUE, kotlin.Float.MAX_VALUE),
        Int("i32", -2147483648f, 2147483520f),
        UInt("u32", 0f, 4294967040f),

        /** 0 or 1; `//!DEFAULT true` or `false`. */
        Bool("bool", 0f, 1f),

        /** An index into [Param.options], declared `u32`; `//!DEFAULT` names one. */
        Enum("u32", 0f, 4294967040f),
    }

    /** Passes read it by declaring `override <name>`. */
    class Param internal constructor(
        val name: String,
        /** Empty without `//!DESC`. */
        val description: String,
        val type: ParamType,
        /** Null for none; 0 for [ParamType.UInt] without one. */
        val minimum: Float?,
        /** Null for none. */
        val maximum: Float?,
        val default: Float,
        /** [ParamType.Enum]'s names, by value; empty for other types. */
        val options: List<String> = emptyList(),
    ) {
        internal fun coerce(value: Float): Float {
            val clamped = value.coerceIn(minimum ?: type.lowest, maximum ?: type.highest)
                .coerceIn(type.lowest, type.highest)
            return if (type == ParamType.Float) clamped else Math.round(clamped.toDouble()).toFloat()
        }
    }

    val params: List<Param> get() = network.params

    // Replaced, never written.
    @Volatile
    private var latest = network.defaults()

    // Render thread only, so it can't change between sizing a tile and running it.
    private var values = latest

    private fun indexOf(name: String): Int =
        network.params.indexOfFirst { it.name == name }.also {
            require(it >= 0) { "$label: no //!PARAM $name" }
        }

    operator fun get(name: String): Float = latest[indexOf(name)]

    /**
     * Any thread. Redoes what the filter made, rebuilding its pipelines.
     *
     * @throws IllegalArgumentException if there is no such param, [value] is NaN, or it puts a
     *   `//!HALO` out of range.
     */
    operator fun set(name: String, value: Float) {
        val i = indexOf(name)
        require(!value.isNaN()) { "$label: $name is NaN" }
        val v = network.params[i].coerce(value)
        synchronized(this) {
            if (latest[i] == v) return
            val changed = latest.copyOf().also { it[i] = v }
            network.halo(network.stages, changed)
            latest = changed
        }
        WebGpuRenderer.dispatcher.dispatch(EmptyCoroutineContext) {
            values = latest
            onUpdate?.invoke()
        }
    }

    /**
     * Runs the network once on a blank [TEST_SIDE]-pixel tile, so a shader the device rejects
     * fails here, with the device's message, not as [supported] going false on first use. Call
     * before giving it to a viewer. Does nothing without WebGPU, or for a filter whose `//!WHEN`
     * accepts none of [TEST_PAGES].
     *
     * @throws IllegalArgumentException with the device's message.
     */
    suspend fun validate() {
        if (!WebGpuRenderer.isAvailable) return
        val error = withContext(WebGpuRenderer.dispatcher) {
            val (page, scale) = TEST_PAGES.firstNotNullOfOrNull { page ->
                TEST_SCALES.firstOrNull { applies(it, page) }?.let { page to it }
            } ?: return@withContext null
            ErrorScopes.pumpingEvents {
                forgetReplacedDevice()
                try {
                    testRun(scale, page).also { error ->
                        if (error != null) pipelines.values.forEach { ComputePipelines.evict(it) }
                    }
                } finally {
                    cleanup()
                }
            }
        }
        require(error == null) { error.orEmpty() }
    }

    /** The first error building and running [pageScale]'s passes, or null. */
    private suspend fun testRun(pageScale: Float, page: PageSize): String? {
        val plan = try {
            network.plan(info(pageScale, page).active, TEST_SIDE, pageScale, page, values)
        } catch (e: IllegalArgumentException) {
            return e.message
        }
        val device = device
        val owned = ArrayList<() -> Unit>()
        val filters =
            intArrayOf(ErrorFilter.Internal, ErrorFilter.OutOfMemory, ErrorFilter.Validation)
        filters.forEach { device.pushErrorScope(it) }
        var error: String? = null
        try {
            val input = device.createTexture(
                GPUTextureDescriptor(
                    label = "$label test input", size = GPUExtent3D(TEST_SIDE, TEST_SIDE),
                    format = TextureFormat.RGBA8Unorm, usage = TextureUsage.TextureBinding,
                )
            )
            owned.add { input.destroyAndRelease() }
            val view = input.createView().also { view -> owned.add { view.close() } }
            val textures = Textures(plan, view, values, owned)
            val encoder = device.createCommandEncoder()
            val side = TEST_SIDE.toFloat()
            val placement = FilterPlacement(0f, 0f, side, side, pageScale, 1f, side * pageScale, 0)
            val stored = if (network.prepasses.isEmpty()) {
                null
            } else {
                newResults().also { made ->
                    owned.add { made.values.forEach { it.destroyAndRelease() } }
                    val tile = BaseTile(input, 0, 0, TEST_SIDE, TEST_SIDE, TEST_SIDE, TEST_SIDE)
                    runPrepasses(encoder, listOf(tile), made, values)
                }
            }
            dispatch(encoder, textures, placement, null, stored)
            device.queue.submitAndRelease(encoder)
        } catch (e: IllegalArgumentException) {
            error = e.message
        } finally {
            // Popped before anything suspends: frames run meanwhile, and their errors would land in
            // these scopes. Innermost first.
            val pops = List(filters.size) { ErrorScopes.popMessage(device) }
            try {
                device.queue.onSubmittedWorkDone()
                for (pop in pops) {
                    val message = pop.await()
                    if (error == null) error = message
                }
            } finally {
                release(owned)
            }
        }
        return error
    }

    override val supported: Boolean get() = !failed

    @Volatile
    private var failed = false

    private class ScaleInfo(
        val active: List<WgslNetwork.Stage>, val usable: Boolean, val scale: Float, val halo: Int,
        val grid: Int,
    )

    /**
     * The passes whose `//!WHEN` accept [pageScale], and whether they can run: reading a skipped
     * pass's output, or a non-square result, leaves the filter out at that scale, not failed for
     * good. Cached: asked for every tile.
     */
    private fun info(pageScale: Float, page: PageSize? = null): ScaleInfo {
        val values = values
        if (values !== infosValues) {
            infos.clear()
            infosValues = values
        }
        val sized = page ?: WgslNetwork.NOMINAL_PAGE
        val key = pageScale to sized.takeIf { usesPage }
        infos[key]?.let { return it }
        val active = network.active(pageScale, sized, values)
        var found = ScaleInfo(active, false, 1f, 0, 1)
        if (active.isNotEmpty()) {
            try {
                val plan = network.plan(active, REFERENCE_SIDE, pageScale, sized, values)
                // By growth, as a fixed offset (`HOOKED.w 16 -`) is no fraction.
                val twice = network.plan(active, 2 * REFERENCE_SIDE, pageScale, sized, values)
                val result = plan.result
                require(result.width == result.height) {
                    "writes ${result.width}x${result.height}, which is not square"
                }
                found = ScaleInfo(
                    active, true, result.width.toFloat() / REFERENCE_SIDE,
                    network.halo(active, values),
                    plan.steps.zip(twice.steps).maxOf { (a, b) ->
                        maxOf(
                            gridOf(b.width - a.width, REFERENCE_SIDE),
                            gridOf(b.height - a.height, REFERENCE_SIDE),
                        )
                    },
                )
            } catch (e: IllegalArgumentException) {
                Log.w(TAG, "$label left out at scale $pageScale", e)
            }
        }
        // Scale varies continuously in a pinch; unbounded, this grows all session.
        if (infos.size >= MAX_INFOS) infos.clear()
        infos[key] = found
        return found
    }

    private val infos = HashMap<Pair<Float, PageSize?>, ScaleInfo>()
    private var infosValues: FloatArray? = null

    private class KeptPlan(
        val size: Int, val scale: Float, val page: PageSize, val values: FloatArray,
        val plan: WgslNetwork.Plan,
    )

    /** [info]'s passes sized for a [size]-square input; caches the last. */
    private fun planFor(size: Int, pageScale: Float, page: PageSize?): WgslNetwork.Plan {
        val sized = page ?: WgslNetwork.NOMINAL_PAGE
        lastPlan?.let {
            if (it.size == size && it.scale == pageScale && it.values === values &&
                (!usesPage || it.page == sized)
            ) return it.plan
        }
        val plan = network.plan(info(pageScale, page).active, size, pageScale, sized, values)
        lastPlan = KeptPlan(size, pageScale, sized, values, plan)
        return plan
    }

    private var lastPlan: KeptPlan? = null

    override val usesPage: Boolean get() = network.usesPage

    override fun applies(pageScale: Float, page: PageSize?) = info(pageScale, page).usable

    override fun scale(pageScale: Float, page: PageSize?) = info(pageScale, page).scale

    override fun outputSize(size: Int, pageScale: Float, page: PageSize?) =
        if (info(pageScale, page).usable) planFor(size, pageScale, page).result.width else size

    override fun halo(pageScale: Float, page: PageSize?) = info(pageScale, page).halo

    override fun grid(pageScale: Float, page: PageSize?) = info(pageScale, page).grid

    override fun fits(size: Int, pageScale: Float, page: PageSize?): Boolean {
        if (!info(pageScale, page).usable) return false
        return try {
            val plan = planFor(size, pageScale, page)
            plan.result.width == plan.result.height && memoryError(plan) == null
        } catch (e: IllegalArgumentException) {
            // Size expressions fail for this size and scale.
            false
        }
    }

    override fun signature(pageScale: Float): String {
        // By index: `//!DESC` need not be unique.
        val stages = network.stages
        return "$label[${
            info(pageScale).active.joinToString(",") {
                stages.indexOf(it).toString()
            }
        }]${values.joinToString(",", "(", ")")}"
    }

    override fun prepare(input: GPUTextureView, size: Int, pageScale: Float, page: PageSize?) =
        prepare(input, size, pageScale, page, false)

    override fun prepareProbe(input: GPUTextureView, size: Int, pageScale: Float, page: PageSize?) =
        prepare(input, size, pageScale, page, true)

    private fun prepare(
        input: GPUTextureView,
        size: Int,
        pageScale: Float,
        page: PageSize?,
        probing: Boolean
    ): FilterOutput {
        check(!failed) { "$label unavailable" }
        try {
            val plan = planFor(size, pageScale, page)
            forgetReplacedDevice()
            var t = textures
            val values = values
            if (t == null || t.input !== input || t.signature != plan.signature || t.values !== values) {
                // Cleared first, so [fail] can't destroy these twice if the build throws.
                textures = null
                t?.destroy()
                // Here, not in [encode], so a throw lets the caller fall back. GPU errors arrive
                // later via [fail], which drops what was made with it.
                t = create(plan, input, values, probing)
                textures = t
            }
            return t.output
        } catch (e: Throwable) {
            if (probing) Log.w(TAG, "$label can't run at ${size}px", e) else fail(e)
            throw e
        }
    }

    override val name: String get() = label

    override fun inputsKey(images: List<Image>, pageScale: Float): Any? {
        val stages = if (usesPage) network.stages else info(pageScale).active
        return if (stages.any { it.readsStores }) resultsKey(images, values) else null
    }

    /**
     * The pre-passes as text, with their stores: another filter with the same, in any file, shares
     * their results - see [SharedResults].
     */
    private val prepassSignature: String = network.prepasses.joinToString("\n//!PASS\n") {
        "${it.pass} ${it.groupsX} ${it.groupsY}\n${it.code}"
    } + network.stores.joinToString("\n", "\n//!STORES\n") { "${it.name} ${it.bytes}" }

    /**
     * Each image by identity, content and whether it has tiles yet; then the params the pre-passes
     * use, by name, as another file numbers its own; then the pre-passes.
     */
    private fun resultsKey(images: List<Image>, values: FloatArray): Any = Triple(
        images.map { Triple(it, it.contentVersion, hasBaseTiles(it)) },
        network.prepasses.flatMap { it.params }.distinct()
            .map { network.params[it].name to values[it] }.sortedBy { it.first },
        prepassSignature,
    )

    private val storeBytes = network.stores.associate { it.name to it.bytes.toLong() }

    // Uniform as well whatever binds them: identical pre-passes share them, read as either.
    private fun newResults(): Map<String, GPUBuffer> {
        val made = LinkedHashMap<String, GPUBuffer>()
        try {
            for (store in network.stores) {
                made[store.name] = device.createBuffer(
                    GPUBufferDescriptor(
                        label = "$label ${store.name}", size = store.bytes.toLong(),
                        usage = BufferUsage.Storage or BufferUsage.CopySrc or BufferUsage.Uniform,
                    )
                )
            }
        } catch (e: Throwable) {
            made.values.forEach { it.destroyAndRelease() }
            throw e
        }
        return made
    }

    /**
     * [images]' pre-pass results at [values], those its passes were built with, run in a
     * submission of their own if not held, so the queue runs them before the dispatch that reads
     * them. A GPU error fails the filter.
     */
    private fun resultsFor(images: List<Image>, values: FloatArray): Map<String, GPUBuffer> {
        val key = resultsKey(images, values)
        SharedResults[key]?.let { return it }
        val device = device
        val filters = intArrayOf(ErrorFilter.Internal, ErrorFilter.OutOfMemory, ErrorFilter.Validation)
        filters.forEach { device.pushErrorScope(it) }
        // Null if the build threw: the scopes still report.
        var made: Map<String, GPUBuffer>? = null
        try {
            val buffers = newResults()
            val encoder = device.createCommandEncoder()
            try {
                runPrepasses(encoder, images.flatMap { baseTiles(it).orEmpty() }, buffers, values)
            } catch (e: Throwable) {
                encoder.close()
                buffers.values.forEach { it.destroyAndRelease() }
                throw e
            }
            device.queue.submitAndRelease(encoder)
            made = buffers
        } finally {
            repeat(filters.size) {
                ErrorScopes.pop(device) { type ->
                    // Not for another filter to read either.
                    made?.let { SharedResults.remove(key, it) }
                    fail(IllegalStateException("${ErrorType.toString(type)} in $label's pre-passes"))
                }
            }
        }
        SharedResults.put(key, made, images, network.stores.sumOf { it.bytes.toLong() })
        return made
    }

    /**
     * Encodes every pre-pass, in order: a `//!REDUCE` one over each of [tiles], a `//!ONCE` one
     * once, all into [buffers], which start zeroed.
     */
    private fun runPrepasses(
        encoder: GPUCommandEncoder,
        tiles: List<BaseTile>,
        buffers: Map<String, GPUBuffer>,
        values: FloatArray,
    ) {
        val views = tiles.map { it.texture.createView() }
        val pass = encoder.beginComputePass(GPUComputePassDescriptor(label = "$label pre-passes"))
        try {
            for (stage in network.prepasses) {
                val pipeline = pipelineFor(stage, values)
                pass.setPipeline(pipeline)
                fun bind(view: GPUTextureView?) = pass.setTransientBindGroup(
                    0, device.createBindGroup(
                        GPUBindGroupDescriptor(
                            layout = pipeline.groupLayout(), label = "$label ${stage.name}",
                            entries = Array(stage.bindings.size) { j ->
                                val binding = stage.bindings[j]
                                when (binding.kind) {
                                    WgslNetwork.Kind.Sampled -> GPUBindGroupEntry(binding.index, textureView = view!!)
                                    WgslNetwork.Kind.Store ->
                                        GPUBindGroupEntry(binding.index, buffer = buffers.getValue(binding.store!!))
                                    WgslNetwork.Kind.Sampler ->
                                        GPUBindGroupEntry(binding.index, sampler = linearSampler())
                                    else -> error("${stage.name}: ${binding.kind} in a pre-pass")
                                }
                            },
                        )
                    )
                )
                if (stage.pass == WgslNetwork.Pass.Once) {
                    if (stage.readsHook) pass.setImmediates(0, hook(0f, 0f, 0f, 0f, 0f))
                    bind(null)
                    pass.dispatchWorkgroups(stage.groupsX, stage.groupsY)
                    continue
                }
                for ((i, tile) in tiles.withIndex()) {
                    if (stage.readsHook) {
                        pass.setImmediates(
                            0, hook(
                                tile.x.toFloat(), tile.y.toFloat(), tile.pageWidth.toFloat(),
                                tile.pageHeight.toFloat(), tile.width.toFloat(),
                            )
                        )
                    }
                    bind(views[i])
                    pass.dispatchWorkgroups(
                        (tile.width + stage.blockX - 1) / stage.blockX,
                        (tile.height + stage.blockY - 1) / stage.blockY,
                    )
                }
            }
        } finally {
            pass.endAndRelease(*views.toTypedArray())
        }
    }

    /** A pre-pass's HookInfo: at the image's scale, [outputSize] the tile's side, seed 0. */
    private fun hook(x: Float, y: Float, width: Float, height: Float, outputSize: Float): ByteBuffer {
        val bytes = hookBytes
        bytes.clear()
        bytes.putFloat(x).putFloat(y).putFloat(width).putFloat(height)
        bytes.putFloat(1f).putFloat(1f).putFloat(outputSize).putInt(0)
        bytes.flip()
        return bytes
    }

    override fun encode(
        encoder: GPUCommandEncoder,
        placement: FilterPlacement,
        timestampWrites: GPUPassTimestampWrites?,
    ) {
        val t = textures ?: return
        if (failed) return
        try {
            val stored = if (t.stores.isEmpty()) null else resultsFor(placement.images, t.values)
            if (failed) return
            dispatch(encoder, t, placement, timestampWrites, stored)
        } catch (e: Exception) {
            fail(e)
        }
    }

    // Exactly HookInfo's size: setImmediates sends the whole capacity.
    private val hookBytes =
        ByteBuffer.allocateDirect(HOOK_INFO_BYTES).order(ByteOrder.nativeOrder())

    private fun dispatch(
        encoder: GPUCommandEncoder,
        t: Textures,
        placement: FilterPlacement,
        timestampWrites: GPUPassTimestampWrites?,
        stored: Map<String, GPUBuffer>?,
    ) {
        // Outside the pass, as copies must be. The bind groups stay fixed; only the values change.
        for ((name, dst) in t.stores) {
            encoder.copyBufferToBuffer(stored!!.getValue(name), 0, dst, 0, storeBytes.getValue(name))
        }
        val bytes = hookBytes
        bytes.clear()
        bytes.putFloat(placement.originX).putFloat(placement.originY)
        bytes.putFloat(placement.width).putFloat(placement.height)
        bytes.putFloat(placement.pageScale).putFloat(placement.inputScale)
        bytes.putFloat(placement.outputSize).putInt(placement.seed)
        bytes.flip()
        // One pass: WebGPU orders dispatches and inserts barriers within it, and a begin/end
        // per stage per tile is real work on a tiler.
        val compute = encoder.beginComputePass(
            GPUComputePassDescriptor(label = label, timestampWrites = timestampWrites)
        )
        try {
            for (p in t.dispatches) {
                compute.setPipeline(p.pipeline)
                // Only a pass declaring them: its layout has room for nothing else.
                if (p.readsHook) compute.setImmediates(0, bytes)
                compute.setBindGroup(0, p.bindGroup)
                compute.dispatchWorkgroups(p.groupsX, p.groupsY)
            }
        } finally {
            compute.endAndRelease()
        }
    }

    /** Frees everything; [prepare] rebuilds unless [failed]. */
    override fun cleanup() {
        textures?.destroy()
        textures = null
        pipelines.values.forEach { ComputePipelines.release(it) }
        pipelines.clear()
        gpuSampler?.close()
        gpuSampler = null
        lastPlan = null
    }

    /** For good: the chain skips this via [supported]. */
    private fun fail(e: Throwable) {
        if (failed) return
        failed = true
        Log.w(TAG, "$label unavailable", e)
        // One may be what failed; don't hand it to another reader.
        pipelines.values.forEach { ComputePipelines.evict(it) }
        try {
            cleanup()
        } catch (cleanupError: Exception) {
            Log.w(TAG, "$label cleanup after failure", cleanupError)
        }
        // Deferred: this can be mid-block, and the holder drops everything made with it.
        WebGpuRenderer.dispatcher.dispatch(EmptyCoroutineContext) { onUpdate?.invoke() }
    }

    // Objects of a device that was lost and replaced are dropped, not closed: calling into them
    // crashed in native code.
    private var builtOn: GPUDevice? = null

    private fun forgetReplacedDevice() {
        val current = device
        if (builtOn != null && builtOn !== current) {
            textures = null
            // [ComputePipelines] forgets them itself.
            pipelines.clear()
            gpuSampler = null
        }
        builtOn = current
    }

    // Held from [ComputePipelines] until [cleanup].
    private val pipelines = HashMap<WgslNetwork.Stage, RefCache.Entry<GPUComputePipeline>>()

    private var pipelinesValues: FloatArray? = null

    private fun pipelineFor(stage: WgslNetwork.Stage, values: FloatArray): GPUComputePipeline {
        if (values !== pipelinesValues) {
            pipelines.values.forEach { ComputePipelines.release(it) }
            pipelines.clear()
            pipelinesValues = values
        }
        return pipelines.getOrPut(stage) {
            // Only its own, so other passes' changes reuse it.
            val key = stage.code + stage.params.joinToString("") { "\n//${values[it]}" }
            ComputePipelines.acquire(key) { build(stage, values) }
        }.value
    }

    private fun build(stage: WgslNetwork.Stage, values: FloatArray): GPUComputePipeline {
        val module = device.createShaderModule(
            GPUShaderModuleDescriptor(
                label = stage.name,
                // After, so the device's line numbers stay the file's.
                shaderSourceWGSL = GPUShaderSourceWGSL(
                    stage.code + HOOK_INFO + WgslNetwork.ORDERED_FLOAT
                )
            )
        )
        // The pipeline keeps its own reference to the module.
        try {
            return device.createComputePipeline(
                GPUComputePipelineDescriptor(
                    label = "$label ${stage.name}",
                    compute = GPUComputeState(
                        module, entryPoint = "main",
                        constants = Array(stage.params.size) {
                            val i = stage.params[it]
                            GPUConstantEntry(network.params[i].name, values[i].toDouble())
                        },
                    )
                )
            )
        } finally {
            module.close()
        }
    }

    private var gpuSampler: GPUSampler? = null

    private fun linearSampler(): GPUSampler = gpuSampler ?: device.createSampler(
        GPUSamplerDescriptor(
            label = label,
            magFilter = FilterMode.Linear,
            minFilter = FilterMode.Linear
        )
    ).also { gpuSampler = it }

    private var textures: Textures? = null

    /** One dispatch and its fixed bindings. */
    private class Dispatch(
        val pipeline: GPUComputePipeline,
        val bindGroup: GPUBindGroup,
        val groupsX: Int,
        val groupsY: Int,
        val readsHook: Boolean,
    )

    /**
     * Builds [Textures] so a partial failure frees what was made: the constructor registers each
     * GPU object in `owned`, as the half-built instance is unreachable once it throws.
     */
    private fun create(
        plan: WgslNetwork.Plan,
        input: GPUTextureView,
        values: FloatArray,
        probing: Boolean
    ): Textures {
        val device = device
        val owned = ArrayList<() -> Unit>()
        var built: Textures? = null
        // A bad shader, binding or OOM only shows later as an invalid object, so scope it; the
        // scopes close once everything is built and answer later.
        device.pushErrorScope(ErrorFilter.Validation)
        device.pushErrorScope(ErrorFilter.OutOfMemory)
        try {
            return Textures(plan, input, values, owned).also { built = it }
        } catch (e: Throwable) {
            release(owned)
            throw e
        } finally {
            repeat(2) {
                ErrorScopes.pop(device) { type ->
                    val error = IllegalStateException("${ErrorType.toString(type)} building $label")
                    if (!probing) {
                        fail(error)
                        return@pop
                    }
                    // A size only being timed: drop what it made, if still held, and carry on.
                    Log.w(TAG, "$label probe", error)
                    val made = built
                    if (made != null && textures === made) {
                        textures = null
                        made.destroy()
                    }
                }
            }
        }
    }

    /** Why [plan]'s textures can't be built, or null: fails a bad file or huge block before the GPU does. */
    private fun memoryError(plan: WgslNetwork.Plan): String? {
        val limit = WebGpuRenderer.maxTextureDimension2D
        var bytes = 0L
        if (plan.input.width !in 1..limit) {
            return "$label: a ${plan.input.width}-texel block is past the device's limit"
        }
        for (slot in plan.slots) {
            if (slot.width > limit || slot.height > limit) {
                return "$label: a ${slot.width}x${slot.height} texture is past the device's limit"
            }
            bytes += slot.width.toLong() * slot.height * WgslNetwork.bytesPerTexel(slot.format)
        }
        if (bytes > MAX_TEXTURE_BYTES) {
            return "$label: ${plan.input.width}-texel blocks need ${bytes shr 20}MB of textures"
        }
        return null
    }

    /** Newest first: bind groups before the views they hold, views before their textures. */
    private fun release(owned: MutableList<() -> Unit>) {
        for (i in owned.indices.reversed()) {
            try {
                owned[i]()
            } catch (e: Exception) {
                Log.w(TAG, "$label release", e)
            }
        }
        owned.clear()
    }

    /**
     * One plan's textures and bind groups. Rebuilt only when the (fixed) block size, the running
     * passes or the params change.
     *
     * Each is a Dawn handle of its own, and only close() drops it - nothing releases one when it
     * is garbage collected.
     */
    private inner class Textures(
        plan: WgslNetwork.Plan,
        val input: GPUTextureView,
        val values: FloatArray,
        private val owned: MutableList<() -> Unit>
    ) {
        val signature = plan.signature
        val dispatches: List<Dispatch>

        /** What the last pass to replace `HOOKED` writes. */
        val output: FilterOutput

        /** What its passes bind of the stores, by name, filled by copying before each dispatch. */
        val stores: Map<String, GPUBuffer>

        init {
            memoryError(plan)?.let { throw IllegalArgumentException(it) }

            // CopySrc is only for the one a cache copies from; the rest share a layout.
            val slotOutputs = plan.slots.map { slot ->
                val texture = device.createTexture(
                    GPUTextureDescriptor(
                        label = "$label feature", size = GPUExtent3D(slot.width, slot.height),
                        format = slot.format,
                        usage = TextureUsage.StorageBinding or TextureUsage.TextureBinding or TextureUsage.CopySrc,
                    )
                )
                owned.add { texture.destroyAndRelease() }
                val view = texture.createView().also { view -> owned.add { view.close() } }
                FilterOutput(texture, view)
            }

            val read = plan.steps.flatMap { it.stage.bindings }.mapNotNull { it.store }.toSet()
            stores = network.stores.filter { it.name in read }.associate { store ->
                store.name to device.createBuffer(
                    GPUBufferDescriptor(
                        label = "$label ${store.name}", size = store.bytes.toLong(),
                        usage = BufferUsage.Storage or BufferUsage.CopyDst or
                                (if (store.uniform) BufferUsage.Uniform else 0),
                    )
                ).also { buffer -> owned.add { buffer.destroyAndRelease() } }
            }

            fun view(ref: WgslNetwork.Ref): GPUTextureView =
                if (ref === plan.input) input else slotOutputs[ref.slot].view

            val linear = linearSampler()
            dispatches = plan.steps.map { step ->
                val pipeline = pipelineFor(step.stage, values)
                var sampled = 0
                val entries = Array(step.stage.bindings.size) { j ->
                    val binding = step.stage.bindings[j]
                    when (binding.kind) {
                        WgslNetwork.Kind.Sampled ->
                            GPUBindGroupEntry(
                                binding.index,
                                textureView = view(step.reads[sampled++])
                            )

                        WgslNetwork.Kind.Storage ->
                            GPUBindGroupEntry(binding.index, textureView = view(step.writes))

                        WgslNetwork.Kind.Sampler -> GPUBindGroupEntry(
                            binding.index,
                            sampler = linear
                        )

                        WgslNetwork.Kind.Store ->
                            GPUBindGroupEntry(binding.index, buffer = stores.getValue(binding.store!!))
                    }
                }
                val group = device.createBindGroup(
                    GPUBindGroupDescriptor(
                        layout = pipeline.groupLayout(),
                        label = label,
                        entries = entries
                    )
                )
                owned.add { group.close() }
                Dispatch(
                    pipeline, group,
                    (step.width + step.stage.blockX - 1) / step.stage.blockX,
                    (step.height + step.stage.blockY - 1) / step.stage.blockY,
                    step.stage.readsHook,
                )
            }
            output = slotOutputs[plan.result.slot]
        }

        fun destroy() = release(owned)
    }

    companion object {
        private const val TAG = "ImageFilterWgsl"

        /** Bounds a bad file; the largest networks need 512MB at 256px blocks. */
        private val MAX_TEXTURE_BYTES: Long get() = maxOf(256L shl 20, BUDGET_BYTES)

        /** Input side [scale] is measured at. */
        private const val REFERENCE_SIDE = 1024

        /** Scales [info] caches. */
        private const val MAX_INFOS = 32

        /** [validate] runs at the first of these the network applies at. */
        private val TEST_SCALES = floatArrayOf(1f, 2f, 0.5f)

        private val TEST_PAGES = listOf(
            WgslNetwork.NOMINAL_PAGE,
            PageSize(512, 768),
            PageSize(4096, 6144),
            PageSize(1536, 1024),
        )

        /** A 1/[MAX_GRID] scale leaves one texel. */
        private const val TEST_SIDE = MAX_GRID

        /** Pre-pass results held, across every filter: a long strip shows a dozen pages. */
        private const val MAX_SHARED_RESULTS = 32
        private const val MAX_SHARED_BYTES = 16L shl 20

        /**
         * Pre-pass results by [resultsKey], shared by every filter, so two whose pre-passes match
         * run them once per image. Render thread only.
         *
         * Dropped, not destroyed, when evicted: a copy from them may be recorded, not yet
         * submitted, and Dawn frees them once nothing uses them.
         */
        private object SharedResults {
            private class Entry(val buffers: Map<String, GPUBuffer>, val images: List<Image>, val bytes: Long)

            private var builtOn: GPUDevice? = null

            // Least recently used first.
            private val entries = LinkedHashMap<Any, Entry>(16, 0.75f, true)
            private var bytes = 0L

            // A lost device's objects crash when called into: forgotten, not closed.
            private fun forgetReplacedDevice() {
                val device = WebGpuRenderer.device
                if (builtOn != null && builtOn !== device) {
                    entries.clear()
                    bytes = 0
                }
                builtOn = device
            }

            operator fun get(key: Any): Map<String, GPUBuffer>? {
                forgetReplacedDevice()
                return entries[key]?.buffers
            }

            fun put(key: Any, buffers: Map<String, GPUBuffer>, images: List<Image>, size: Long) {
                forgetReplacedDevice()
                entries.remove(key)?.let { drop(it) }
                val added = Entry(buffers, images, size)
                entries[key] = added
                bytes += size
                // A cleaned-up image's are no use to anyone; then the least recently used. Never
                // the one just added: the caller copies from it next.
                entries.values.removeAll { entry ->
                    (entry !== added && entry.images.any { it.mipmaps.isEmpty() }).also { if (it) drop(entry) }
                }
                val order = entries.iterator()
                while ((entries.size > MAX_SHARED_RESULTS || bytes > MAX_SHARED_BYTES) && order.hasNext()) {
                    val eldest = order.next()
                    if (eldest.key == key) continue
                    order.remove()
                    drop(eldest.value)
                }
            }

            fun remove(key: Any, buffers: Map<String, GPUBuffer>) {
                val entry = entries[key]?.takeIf { it.buffers === buffers } ?: return
                entries.remove(key)
                drop(entry)
            }

            private fun drop(entry: Entry) {
                bytes -= entry.bytes
                entry.buffers.values.forEach { it.close() }
            }
        }

        /** Field order is [dispatch]'s write order. */
        private const val HOOK_INFO = """

struct HookInfo {
    origin: vec2<f32>,
    page_size: vec2<f32>,
    page_scale: f32,
    input_scale: f32,
    output_size: f32,
    page_seed: u32,
}
"""
        private const val HOOK_INFO_BYTES = 32

        /** The filter in the library's WGSL resource [file]. */
        fun load(file: String, label: String = file) =
            ImageFilterWgsl(readWgslResource(file), label)
    }
}
