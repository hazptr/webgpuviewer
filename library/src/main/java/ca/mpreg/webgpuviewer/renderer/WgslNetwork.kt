package ca.mpreg.webgpuviewer.renderer

import androidx.webgpu.TextureFormat
import kotlin.math.ceil
import kotlin.math.floor

/**
 * A parsed WGSL network file: passes with mpv user shader headers.
 *
 * Validated here, with messages naming the pass, so a bad file fails when its [ImageFilterWgsl] is
 * built, not as a GPU error on the first block.
 */
internal class WgslNetwork(
    /** The passes run per block or tile; [prepasses] run before them. */
    val stages: List<Stage>,
    /** Input pixels of page around an output pixel it reads, for passes without `//!HALO`. */
    private val fileHalo: SzExpr?,
    val params: List<ImageFilterWgsl.Param>,
    /** `//!REDUCE` and `//!ONCE` passes, in file order: once per image or page, before [stages]. */
    val prepasses: List<Stage> = emptyList(),
    /** What [prepasses] `//!STORE`, for later passes to read by name. */
    val stores: List<Store> = emptyList(),
    /** The passes that run, and the scale, may differ by page. */
    val usesPage: Boolean = false,
) {

    enum class Kind { Sampled, Storage, Sampler, Store }

    /** [Stage.pass]: per block or tile, over each tile of the image, or once. */
    enum class Pass { Image, Reduce, Once }

    class SamplerHeader(val params: List<ImageFilterWgsl.Param>, val reach: Int)

    /**
     * [store]: the [Store] a [Kind.Store] binding is, [writable] if bound `read_write`, [uniform]
     * if bound `var<uniform>`.
     */
    class Binding(
        val index: Int,
        val kind: Kind,
        val store: String? = null,
        val writable: Boolean = false,
        val uniform: Boolean = false,
    )

    /** A buffer of [bytes], zeroed before the first pre-pass; [uniform] if any pass binds it so. */
    class Store(val name: String, val bytes: Int, val uniform: Boolean)

    /** One pass: an mpv user shader header and its WGSL. */
    class Stage(
        val name: String,
        val code: String,
        /** Textures for the pass's `texture_2d` bindings, in binding order. */
        val binds: List<String>,
        /** What it writes, or null to replace `HOOKED`. */
        val save: String?,
        val width: SzExpr,
        val height: SzExpr,
        val `when`: SzExpr?,
        val halo: SzExpr?,
        val bindings: List<Binding>,
        val storageFormat: Int,
        val blockX: Int,
        val blockY: Int,
        /** Indices in [params] of those it declares as `override`s. */
        val params: List<Int>,
        /** Whether it declares a `var<immediate>`, which can only be a `HookInfo`. */
        val readsHook: Boolean,
        val pass: Pass = Pass.Image,
        /** A [Pass.Once] pass's workgroups. */
        val groupsX: Int = 1,
        val groupsY: Int = 1,
    ) {
        val readsStores: Boolean get() = bindings.any { it.kind == Kind.Store }
    }

    /** A texture as a pass sees it. The tile itself has no [format]. */
    class Ref(val width: Int, val height: Int, val format: Int?, val written: Int) {
        var slot = -1

        /** Last step to read it; [Int.MAX_VALUE] for the network's result. */
        var lastRead = written
    }

    /** One pass, sized for a tile. */
    class Step(
        val stage: Stage,
        val width: Int,
        val height: Int,
        val reads: List<Ref>,
        val writes: Ref
    )

    /** A texture shared by [Ref]s whose lifetimes don't overlap. */
    class SlotSpec(val width: Int, val height: Int, val format: Int)

    /** A tile's passes, the sizes they write and the textures holding them. */
    class Plan(
        val input: Ref,
        val steps: List<Step>,
        val slots: List<SlotSpec>,
        /** What the last pass to replace `HOOKED` wrote. */
        val result: Ref,
        /** Fixes the textures and bindings: a plan that matches needs nothing rebuilt. */
        val signature: String,
    )

    fun active(
        scale: Float, page: PageSize = NOMINAL_PAGE, values: FloatArray = defaults()
    ): List<Stage> {
        val env = named(values) + mapOf(
            "HOOKED.w" to NOMINAL_TILE / scale.toDouble(),
            "HOOKED.h" to NOMINAL_TILE / scale.toDouble(),
            "OUTPUT.w" to NOMINAL_TILE.toDouble(),
            "OUTPUT.h" to NOMINAL_TILE.toDouble(),
            "PAGE.w" to page.width.toDouble(),
            "PAGE.h" to page.height.toDouble(),
        )
        // NaN, from a zero size, also rejects.
        return stages.filter { s ->
            val `when` = s.`when`?.eval(env) ?: 1.0
            `when` != 0.0 && !`when`.isNaN()
        }
    }

    fun defaults() = FloatArray(params.size) { params[it].default }

    private fun named(values: FloatArray) =
        params.indices.associate { params[it].name to values[it].toDouble() }

    /**
     * Input pixels of page around the tile needed: the most any of [active] reads, with [params] at
     * [values]. Throws if a `//!HALO` comes to less than 0 or more than [MAX_HALO].
     */
    fun halo(active: List<Stage>, values: FloatArray): Int {
        val env = named(values)
        return active.maxOfOrNull { stage ->
            val expr = stage.halo ?: fileHalo ?: return@maxOfOrNull 0
            val halo = ceil(expr.eval(env))
            require(halo in 0.0..MAX_HALO.toDouble()) {
                "${stage.name}: //!HALO ${expr.source} is $halo, not 0 to $MAX_HALO"
            }
            halo.toInt()
        } ?: 0
    }

    /**
     * Size [active] for a [side]-pixel square tile at page [scale], reusing each texture once its last
     * reader has run. Throws if a pass reads something unwritten, or none replaces `HOOKED`.
     */
    fun plan(
        active: List<Stage>, side: Int, scale: Float, page: PageSize = NOMINAL_PAGE,
        values: FloatArray = defaults(),
    ): Plan {
        val params = named(values)
        val input = Ref(side, side, null, -1)
        val names = LinkedHashMap<String, Ref>().apply { put("HOOKED", input) }
        val steps = ArrayList<Step>()
        active.forEachIndexed { i, stage ->
            val env = HashMap(params)
            env["OUTPUT.w"] = side * scale.toDouble()
            env["OUTPUT.h"] = side * scale.toDouble()
            // Else PAGE is a `//!SAVE`, unknown where its pass is skipped.
            if (usesPage) {
                env["PAGE.w"] = page.width.toDouble()
                env["PAGE.h"] = page.height.toDouble()
            }
            for ((name, ref) in names) {
                env["$name.w"] = ref.width.toDouble()
                env["$name.h"] = ref.height.toDouble()
            }
            val reads = stage.binds.map { b ->
                names[b] ?: bad("${stage.name}: //!BIND $b was not written before it")
            }
            reads.forEach { it.lastRead = i }
            val w = floor(stage.width.eval(env, true))
            val h = floor(stage.height.eval(env, true))
            require(w.isFinite() && h.isFinite() && w >= 1 && h >= 1 && w <= Int.MAX_VALUE && h <= Int.MAX_VALUE) {
                "${stage.name}: ${w}x$h is not a size"
            }
            val writes = Ref(w.toInt(), h.toInt(), stage.storageFormat, i)
            names[stage.save ?: "HOOKED"] = writes
            steps.add(Step(stage, w.toInt(), h.toInt(), reads, writes))
        }
        val result = names.getValue("HOOKED")
        require(result !== input) { "no pass without //!SAVE ran, so nothing replaced HOOKED" }
        result.lastRead = Int.MAX_VALUE

        val slots = ArrayList<SlotSpec>()
        val resident = ArrayList<Ref>()
        steps.forEachIndexed { i, step ->
            val out = step.writes
            val free = slots.indices.firstOrNull { k ->
                val slot = slots[k]
                slot.width == out.width && slot.height == out.height && slot.format == out.format &&
                        resident[k].lastRead < i
            } ?: -1
            if (free >= 0) {
                resident[free] = out
                out.slot = free
            } else {
                out.slot = slots.size
                slots.add(SlotSpec(out.width, out.height, out.format!!))
                resident.add(out)
            }
        }
        // By index: `//!DESC` need not be unique.
        val signature = steps.joinToString(",") { "${stages.indexOf(it.stage)}:${it.width}x${it.height}" }
        return Plan(input, steps, slots, result, signature)
    }

    /**
     * [format] and [access]: the type's template arguments, else empty. [used] false: declared but
     * never read, so the pipeline's layout has no such binding.
     */
    private class Found(
        val binding: Binding,
        val format: String,
        val access: String,
        val used: Boolean = true,
    )

    private class Draft {
        var desc: String? = null
        val hooks = ArrayList<String>()
        val binds = ArrayList<String>()
        var save: String? = null
        var width: String? = null
        var height: String? = null
        var `when`: String? = null
        var components: Int? = null
        var compute: List<Int>? = null
        var halo: String? = null
        var pass = Pass.Image
        val stores = ArrayList<Pair<String, Int>>()
        var groups: List<Int>? = null
        val code = StringBuilder()

        /** Set by any non-blank body line; the next directive then starts another pass. */
        var hasBody = false
    }

    private class ParamDraft(val name: String) {
        var desc: String? = null
        var type: String? = null
        var default: String? = null
        var minimum: String? = null
        var maximum: String? = null
        var options: String? = null

        /** False ends the block. Null [key]: not a directive. */
        fun accept(key: String?, value: String?): Boolean {
            when {
                key == "DESC" && desc == null -> desc = value
                key == "TYPE" && type == null -> type = value
                key == "DEFAULT" && default == null -> default = value
                key == "MINIMUM" && minimum == null -> minimum = value
                key == "MAXIMUM" && maximum == null -> maximum = value
                key == "OPTIONS" && options == null -> options = value
                else -> return false
            }
            return true
        }
    }

    companion object {
        private const val MAX_HALO = 256
        private const val MAX_PASSES = 64

        /**
         * For atomic min and max of floats: `float_to_ordered` maps every finite f32 to a u32 of
         * the same order, `ordered_to_float` back. Added to every pass.
         */
        const val ORDERED_FLOAT = """

fn float_to_ordered(f: f32) -> u32 {
    let u = bitcast<u32>(f);
    return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u);
}

fn ordered_to_float(u: u32) -> f32 {
    return bitcast<f32>(select(~u, u & 0x7fffffffu, (u & 0x80000000u) != 0u));
}
"""

        /**
         * Compatibility mode's maxUniformBufferBindingSize and maxStorageBuffersPerShaderStage, the
         * lowest a device has; the store total bounds a bad file, as every block copies them.
         */
        private const val MAX_UNIFORM_BYTES = 16384
        private const val MAX_STORAGE_BUFFERS = 4
        private const val MAX_STORE_BYTES = 1 shl 20

        /** Texels past its footprint a [Sampler] reads without `//!REACH`: Catmull-Rom's. */
        const val DEFAULT_REACH = 2
        private const val MAX_REACH = 16

        /** Bounds a bad file. */
        private const val MAX_PARAMS = 64
        private const val MAX_OPTIONS = 64

        /** Compatibility mode's `maxComputeInvocationsPerWorkgroup`, the lowest a device has. */
        private const val MAX_INVOCATIONS = 128

        /**
         * The tile `//!WHEN` is evaluated against. Only ratios mean anything: `OUTPUT.w HOOKED.w /`
         * is the page scale; an absolute size is this one's.
         */
        private const val NOMINAL_TILE = 256

        val NOMINAL_PAGE = PageSize(1024, 1536)

        /** Hooks a pass may name; both mean the tile between draw and resize. */
        private val HOOKS = setOf("MAIN", "RGB")

        fun bytesPerTexel(format: Int): Int = when (format) {
            TextureFormat.RGBA8Unorm -> 4
            TextureFormat.RGBA16Float -> 8
            else -> 16
        }

        private val NAME = Regex("""[A-Za-z_][A-Za-z0-9_]*""")

        private val DIRECTIVE = Regex("""^\s*//!(\w+)\s*(.*?)\s*$""")
        private val BINDING = Regex(
            """@group\(0\)\s*@binding\((\d+)\)\s*var(?:<[^>]*>)?\s+\w+\s*:\s*""" +
                    """(texture_storage_2d|texture_2d|sampler)\b(?:<\s*(\w+)(?:\s*,\s*(\w+))?)?"""
        )
        private val GROUP = Regex("""@group\(""")
        private val OVERRIDE = Regex("""\boverride\s+(\w+)""")
        private val COMPUTE = Regex("""@compute[^{]*?\bfn\s+main\s*\(""")
        private val WORKGROUP = Regex("""@workgroup_size\(\s*(\d+)\s*(?:,\s*(\d+))?""")
        private val INTEGER = Regex("""[+-]?\d+""")
        private val COMMENT = Regex("""//[^\r\n]*|/\*[\s\S]*?\*/""")
        private val IMMEDIATE = Regex("""\bvar\s*<\s*immediate\s*>\s*\w+\s*:\s*(\w+)""")
        private val HOOK_STRUCT = Regex("""\bstruct\s+HookInfo\b""")
        /** Index, address space, access, name and the type's first word of a buffer binding. */
        private val BUFFER_BINDING = Regex(
            """@group\(0\)\s*@binding\((\d+)\)\s*var\s*<\s*(uniform|storage)\s*(?:,\s*(read_write|read)\s*)?>""" +
                """\s*(\w+)\s*:\s*(\w+)"""
        )

        private val FORMATS = mapOf(
            "rgba16float" to TextureFormat.RGBA16Float,
            "rgba8unorm" to TextureFormat.RGBA8Unorm,
        )

        /** Per-pass directives; one after a pass's body starts the next pass. */
        private val PASS_KEYS =
            setOf(
                "DESC",
                "HOOK",
                "BIND",
                "SAVE",
                "WIDTH",
                "HEIGHT",
                "WHEN",
                "COMPONENTS",
                "COMPUTE",
                "REDUCE",
                "ONCE",
                "STORE",
                "GROUPS",
            )

        private fun toIntOrNull(text: String): Int? =
            if (INTEGER.matches(text)) text.toIntOrNull() else null

        private fun param(draft: ParamDraft): ImageFilterWgsl.Param {
            val name = draft.name
            val type = when (draft.type ?: "float") {
                "float" -> ImageFilterWgsl.ParamType.Float
                "int" -> ImageFilterWgsl.ParamType.Int
                "uint" -> ImageFilterWgsl.ParamType.UInt
                "bool" -> ImageFilterWgsl.ParamType.Bool
                "enum" -> ImageFilterWgsl.ParamType.Enum
                else -> bad("PARAM $name: TYPE ${draft.type}: float, int, uint, bool or enum")
            }
            val isEnum = type == ImageFilterWgsl.ParamType.Enum
            val fixedRange = isEnum || type == ImageFilterWgsl.ParamType.Bool
            require(!fixedRange || (draft.minimum == null && draft.maximum == null)) {
                "PARAM $name: a ${draft.type} has no MINIMUM or MAXIMUM"
            }
            require(isEnum || draft.options == null) { "PARAM $name: OPTIONS is for an enum" }
            val options = draft.options?.split(Regex("""\s+"""))?.filter { it.isNotEmpty() }.orEmpty()
            if (isEnum) {
                require(options.isNotEmpty()) { "PARAM $name: an enum needs //!OPTIONS" }
                require(options.size <= MAX_OPTIONS) { "PARAM $name: more than $MAX_OPTIONS options" }
                require(options.all { NAME.matches(it) }) { "PARAM $name: OPTIONS must be names" }
                require(options.toSet().size == options.size) { "PARAM $name: an option twice" }
            }
            fun number(text: String): Float = when (type) {
                ImageFilterWgsl.ParamType.Float -> text.toFloatOrNull()?.takeIf { it.isFinite() }
                ImageFilterWgsl.ParamType.Int -> toIntOrNull(text)?.toFloat()
                ImageFilterWgsl.ParamType.UInt -> toIntOrNull(text)?.takeIf { it >= 0 }?.toFloat()
                ImageFilterWgsl.ParamType.Bool -> when (text) {
                    "true" -> 1f
                    "false" -> 0f
                    else -> null
                }
                ImageFilterWgsl.ParamType.Enum -> options.indexOf(text).takeIf { it >= 0 }?.toFloat()
            } ?: bad("PARAM $name: $text is not ${if (isEnum) "one of its OPTIONS" else "a ${type.wgsl}"}")
            val min = draft.minimum?.let(::number)
                ?: if (type == ImageFilterWgsl.ParamType.UInt || isEnum) 0f else null
            val max = draft.maximum?.let(::number) ?: if (isEnum) options.size - 1f else null
            val default = draft.default ?: bad("PARAM $name: no //!DEFAULT")
            val value = number(default)
            require((min == null || value >= min) && (max == null || value <= max)) {
                "PARAM $name: $default is not within ${min ?: "-inf"} to ${max ?: "inf"}"
            }
            return ImageFilterWgsl.Param(name, draft.desc.orEmpty(), type, min, max, value, options)
        }

        /**
         * A [Sampler]'s headers: `//!PARAM`s, each declared as an `override` (WebGPU rejects a
         * constant its module doesn't declare), and at most one `//!REACH`.
         */
        fun sampler(source: String): SamplerHeader {
            val drafts = LinkedHashMap<String, ParamDraft>()
            var reach: Int? = null
            var open: ParamDraft? = null
            for (line in source.split(Regex("""\r\n|\r|\n"""))) {
                val match = DIRECTIVE.matchEntire(line)
                if (open?.accept(match?.groupValues?.get(1), match?.groupValues?.get(2)) == true) continue
                open = null
                if (match == null) continue
                val (key, value) = match.destructured
                if (key == "REACH") {
                    require(reach == null) { "//!REACH given twice" }
                    reach = toIntOrNull(value)?.takeIf { it in 0..MAX_REACH }
                        ?: bad("REACH $value: 0 to $MAX_REACH")
                    continue
                }
                require(key == "PARAM") { "unknown //!$key" }
                require(NAME.matches(value)) { "PARAM $value: not a name" }
                require(value !in drafts) { "PARAM $value: declared twice" }
                require(drafts.size < MAX_PARAMS) { "more than $MAX_PARAMS params" }
                open = ParamDraft(value).also { drafts[value] = it }
            }
            val declared = OVERRIDE.findAll(COMMENT.replace(source, "")).map { it.groupValues[1] }.toSet()
            val params = drafts.values.map {
                require(it.name in declared) { "PARAM ${it.name}: no `override ${it.name}`" }
                param(it)
            }
            return SamplerHeader(params, reach ?: DEFAULT_REACH)
        }

        fun parse(source: String): WgslNetwork {
            var fileHalo: String? = null
            val drafts = ArrayList<Draft>()
            var current: Draft? = null
            fun next(): Draft {
                require(drafts.size < MAX_PASSES) { "more than $MAX_PASSES passes" }
                return Draft().also { drafts.add(it); current = it }
            }
            val paramDrafts = LinkedHashMap<String, ParamDraft>()
            var param: ParamDraft? = null
            for (line in source.split(Regex("""\r\n|\r|\n"""))) {
                val match = DIRECTIVE.matchEntire(line)
                val open = param
                if (open != null) {
                    // Its block ends at the first line not its own, so a pass's //!DESC right
                    // after it would be taken as the param's.
                    if (open.accept(match?.groupValues?.get(1), match?.groupValues?.get(2))) {
                        // Kept, as comments, so the device's line numbers match the file's.
                        current?.code?.append(line)?.append('\n')
                        continue
                    }
                    param = null
                }
                if (match == null) {
                    current?.let {
                        it.code.append(line).append('\n')
                        if (line.isNotBlank()) it.hasBody = true
                    }
                    continue
                }
                val (key, value) = match.destructured

                if (key == "PARAM") {
                    require(NAME.matches(value)) { "PARAM $value: not a name" }
                    require(value !in paramDrafts) { "PARAM $value: declared twice" }
                    require(paramDrafts.size < MAX_PARAMS) { "more than $MAX_PARAMS params" }
                    param = ParamDraft(value).also { paramDrafts[value] = it }
                    current?.code?.append(line)?.append('\n')
                    continue
                }

                if (key == "HALO") {
                    // Parsed once every param is known: one may come later in the file.
                    val halo = value
                    // Before any pass: every pass's default. In a header: that pass's.
                    val draft = current
                    if (draft == null || draft.hasBody) {
                        if (drafts.isEmpty()) {
                            fileHalo = halo
                            continue
                        }
                        next().halo = halo
                    } else {
                        draft.halo = halo
                    }
                    continue
                }

                require(key in PASS_KEYS) { "unknown //!$key" }
                val draft = current?.takeIf { !it.hasBody } ?: next()
                when (key) {
                    "DESC" -> draft.desc = value
                    "HOOK" -> draft.hooks.add(value)
                    "BIND" -> {
                        require(NAME.matches(value)) { "BIND $value: not a name" }
                        draft.binds.add(value)
                    }

                    "SAVE" -> {
                        require(NAME.matches(value)) { "SAVE $value: not a name" }
                        draft.save = value
                    }

                    "WIDTH" -> draft.width = value
                    "HEIGHT" -> draft.height = value
                    "WHEN" -> draft.`when` = value
                    "COMPONENTS" -> draft.components = toIntOrNull(value)?.takeIf { it in 1..4 }
                        ?: bad("COMPONENTS $value: 1 to 4")

                    "COMPUTE" -> {
                        val numbers = value.split(Regex("""\s+""")).map { toIntOrNull(it) }
                        require((numbers.size == 2 || numbers.size == 4) && numbers.all { it != null && it >= 1 }) {
                            "COMPUTE $value: block width and height, then optionally threads"
                        }
                        draft.compute = numbers.map { it!! }
                    }

                    "REDUCE", "ONCE" -> {
                        require(value.isEmpty()) { "//!$key takes nothing" }
                        require(draft.pass == Pass.Image) { "a pass is one of //!REDUCE or //!ONCE" }
                        draft.pass = if (key == "REDUCE") Pass.Reduce else Pass.Once
                    }

                    "STORE" -> {
                        val fields = value.split(Regex("""\s+"""))
                        val bytes = fields.getOrNull(1)?.let(::toIntOrNull)
                        require(fields.size == 2 && NAME.matches(fields[0]) && bytes != null) {
                            "STORE $value: a name, then its size in bytes"
                        }
                        require(bytes in 4..MAX_STORE_BYTES && bytes % 4 == 0) {
                            "STORE ${fields[0]}: $bytes bytes, not a multiple of 4 from 4 to $MAX_STORE_BYTES"
                        }
                        draft.stores.add(fields[0] to bytes)
                    }

                    "GROUPS" -> {
                        val numbers = value.split(Regex("""\s+""")).map { toIntOrNull(it) }
                        require(numbers.size == 2 && numbers.all { it != null && it in 1..65535 }) {
                            "GROUPS $value: workgroups across and down, 1 to 65535"
                        }
                        draft.groups = numbers.map { it!! }
                    }
                }
            }
            require(drafts.isNotEmpty()) { "no pass" }

            // WebGPU rejects a constant its module doesn't declare.
            val names = paramDrafts.keys.toList()
            val declared = drafts.map { d ->
                OVERRIDE.findAll(d.code).map { names.indexOf(it.groupValues[1]) }.filter { it >= 0 }.distinct().toList()
            }
            val params = paramDrafts.values.map(::param)

            fun halo(text: String) = SzExpr.parse(text) { it in paramDrafts }

            val saved = HashSet<String>()
            val stores = LinkedHashMap<String, Int>()
            val uniformStores = HashSet<String>()
            var usesPage = false
            var ordinarySeen = false
            val built = drafts.mapIndexed { i, d ->
                val name = d.desc ?: "pass$i"
                val code = d.code.toString()
                require(d.hooks.all { it in HOOKS }) { "$name: //!HOOK must be MAIN or RGB" }
                val found = BINDING.findAll(code).map { m ->
                    val kind = when (m.groupValues[2]) {
                        "texture_2d" -> Kind.Sampled
                        "texture_storage_2d" -> Kind.Storage
                        else -> Kind.Sampler
                    }
                    Found(
                        Binding(toIntOrNull(m.groupValues[1]) ?: bad("$name: binding index"), kind),
                        m.groupValues[3], m.groupValues[4]
                    )
                }.toList() + BUFFER_BINDING.findAll(code).map { m ->
                    val index = toIntOrNull(m.groupValues[1]) ?: bad("$name: binding index")
                    val uniform = m.groupValues[2] == "uniform"
                    val variable = m.groupValues[4]
                    val reads = Regex("""\b$variable\b""").findAll(COMMENT.replace(code, "")).count()
                    val store = variable.takeIf { it in stores || d.stores.any { (own, _) -> own == it } }
                        ?: bad("$name: $variable is not an earlier or own //!STORE")
                    if (uniform) uniformStores.add(store)
                    val writable = m.groupValues[3] == "read_write"
                    val binding = Binding(index, Kind.Store, store, writable = writable, uniform = uniform)
                    Found(binding, "", "", used = reads > 1)
                }.toList()
                // Only group 0 is bound; any other would be missing at draw time.
                require(GROUP.findAll(code).count() == found.size) {
                    "$name: every binding must be `@group(0) @binding(n) var name: type;`"
                }
                require(found.map { it.binding.index }.toSet().size == found.size) {
                    "$name: two bindings share an index"
                }
                val storageBuffers = found.count { it.binding.kind == Kind.Store && !it.binding.uniform }
                require(storageBuffers <= MAX_STORAGE_BUFFERS) {
                    "$name: more than $MAX_STORAGE_BUFFERS var<storage> stores, the most a device may bind"
                }
                require(found.none { it.binding.kind == Kind.Sampled && it.format != "f32" }) {
                    "$name: texture_2d bindings must be texture_2d<f32>"
                }
                require(COMPUTE.containsMatchIn(code)) { "$name: no @compute fn main" }
                require(found.count { it.binding.kind == Kind.Sampled } == d.binds.size) {
                    "$name: //!BIND count differs from its texture_2d bindings"
                }
                val pre = d.pass != Pass.Image
                if (pre) {
                    require(!ordinarySeen) { "$name: //!REDUCE and //!ONCE passes come before the others" }
                    val kind = "//!${d.pass.name.uppercase()}"
                    val sized = d.width != null || d.height != null
                    require(d.save == null && !sized && d.`when` == null && d.halo == null) {
                        "$name: a $kind pass has no //!SAVE, //!WIDTH, //!HEIGHT, //!WHEN or //!HALO"
                    }
                    require(found.none { it.binding.kind == Kind.Storage }) {
                        "$name: a //!${d.pass.name.uppercase()} pass writes only what it //!STOREs"
                    }
                    if (d.pass == Pass.Reduce) {
                        require(d.binds.all { it == "HOOKED" } && d.binds.size <= 1) {
                            "$name: a //!REDUCE pass //!BINDs only HOOKED, a tile of the image"
                        }
                    } else {
                        require(d.binds.isEmpty()) { "$name: a //!ONCE pass reads no texture" }
                    }
                    require(d.groups == null || d.pass == Pass.Once) { "$name: //!GROUPS is for a //!ONCE pass" }
                    require(d.stores.map { it.first }.toSet().size == d.stores.size) {
                        "$name: a //!STORE is declared twice"
                    }
                    for ((store, _) in d.stores) {
                        require(store !in stores && store != "HOOKED" && store != "OUTPUT") {
                            "$name: //!STORE $store is declared twice"
                        }
                        require(found.any { it.used && it.binding.store == store && it.binding.writable }) {
                            "$name: //!STORE $store needs a var<storage, read_write> $store the pass uses"
                        }
                    }
                } else {
                    ordinarySeen = true
                    require(d.stores.isEmpty() && d.groups == null) {
                        "$name: //!STORE and //!GROUPS are for //!REDUCE and //!ONCE passes"
                    }
                    require(found.none { it.binding.writable }) {
                        "$name: a store is read here as var<uniform> or var<storage, read>"
                    }
                }
                val storage = found.filter { it.binding.kind == Kind.Storage }
                if (!pre) {
                    require(storage.size == 1) { "$name: needs exactly one texture_storage_2d" }
                    require(storage[0].access == "write") { "$name: the texture_storage_2d must be write-only" }
                }
                for (b in d.binds) require(b == "HOOKED" || b in saved) {
                    "$name: //!BIND $b is not HOOKED or an earlier //!SAVE"
                }
                val format = if (pre) {
                    0
                } else {
                    FORMATS[storage[0].format] ?: bad("$name: storage format ${storage[0].format}")
                }

                val workgroup = WORKGROUP.find(code) ?: bad("$name: no @workgroup_size")
                val wx = toIntOrNull(workgroup.groupValues[1]) ?: 0
                val wy = toIntOrNull(workgroup.groupValues[2].ifEmpty { "1" }) ?: 0
                require(wx >= 1 && wy >= 1) { "$name: @workgroup_size must be numbers" }
                require(wx * wy <= MAX_INVOCATIONS) { "$name: more than $MAX_INVOCATIONS invocations" }
                // //!COMPUTE's threads are ignored: @workgroup_size sets them.
                val blockX = d.compute?.get(0) ?: wx
                val blockY = d.compute?.get(1) ?: wy
                // Tiles are powers of two: so it divides an interior one, whose edge page_size can't
                // stop a read past.
                require(d.pass != Pass.Reduce || (powerOfTwo(blockX) && powerOfTwo(blockY))) {
                    "$name: a //!REDUCE pass's ${blockX}x$blockY block must be powers of two"
                }

                val page = { variable: String ->
                    (variable == "PAGE.w" || variable == "PAGE.h").also { if (it) usesPage = true }
                }
                val sizes = { variable: String ->
                    val texture = variable.substringBefore('.')
                    texture == "HOOKED" || texture == "OUTPUT" || texture in saved || page(variable) ||
                            variable in paramDrafts
                }
                val nominal = { variable: String ->
                    variable.startsWith("HOOKED.") || variable.startsWith("OUTPUT.") || page(variable) ||
                            variable in paramDrafts
                }
                val save = d.save.takeIf { it != "HOOKED" }
                require(save != "OUTPUT") { "$name: //!SAVE OUTPUT is the target's size, not a texture" }
                val uncommented = COMMENT.replace(code, "")
                val immediates = IMMEDIATE.findAll(uncommented).toList()
                require(immediates.all { it.groupValues[1] == "HookInfo" }) {
                    "$name: a var<immediate> must be a HookInfo"
                }
                require(!HOOK_STRUCT.containsMatchIn(uncommented)) {
                    "$name: HookInfo is added to every pass; don't define it"
                }
                val stage = Stage(
                    name, code, d.binds, save,
                    SzExpr.parse(d.width ?: "HOOKED.w", sizes),
                    SzExpr.parse(d.height ?: "HOOKED.h", sizes),
                    d.`when`?.let { SzExpr.parse(it, nominal) },
                    d.halo?.let(::halo),
                    found.filter { it.used }.map { it.binding }.sortedBy { it.index },
                    format, blockX, blockY, declared[i], immediates.isNotEmpty(),
                    d.pass, d.groups?.get(0) ?: 1, d.groups?.get(1) ?: 1,
                )
                if (save != null) saved.add(save)
                for ((store, bytes) in d.stores) stores[store] = bytes
                stage
            }
            for (store in uniformStores) require(stores.getValue(store) <= MAX_UNIFORM_BYTES) {
                "$store: ${stores.getValue(store)} bytes, over a uniform's $MAX_UNIFORM_BYTES"
            }
            require(stores.values.sum() <= MAX_STORE_BYTES) { "more than $MAX_STORE_BYTES bytes //!STOREd" }
            val (prepasses, stages) = built.partition { it.pass != Pass.Image }
            require(stages.isNotEmpty()) { "no pass runs per tile" }
            require(stages.any { it.save == null }) { "no pass is without //!SAVE, so nothing replaces HOOKED" }
            val storeList = stores.map { (name, bytes) -> Store(name, bytes, name in uniformStores) }
            return WgslNetwork(stages, fileHalo?.let(::halo), params, prepasses, storeList, usesPage).also {
                // Catches a constant out of range; others are checked as values change.
                it.halo(stages, it.defaults())
            }
        }

        private fun powerOfTwo(n: Int) = n > 0 && n and (n - 1) == 0

        private fun bad(message: String): Nothing = throw IllegalArgumentException(message)
    }
}
