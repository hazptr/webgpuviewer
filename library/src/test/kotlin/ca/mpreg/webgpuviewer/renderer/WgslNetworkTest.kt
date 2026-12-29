package ca.mpreg.webgpuviewer.renderer

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class WgslNetworkTest {
    private fun res(n: String) = WgslNetwork::class.java.getResourceAsStream(n)!!.bufferedReader().readText()

    private fun fails(msg: String, src: String) {
        try {
            WgslNetwork.parse(src); fail("accepted: $msg")
        } catch (e: IllegalArgumentException) {
        }
    }

    private val known = { _: String -> true }

    private fun eval(text: String, vararg vars: Pair<String, Double>) = SzExpr.parse(text, known).eval(mapOf(*vars))

    private val pass = """
//!DESC a
//!HOOK MAIN
//!BIND HOOKED
//!COMPUTE 8 8
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var o: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
"""

    private val reduce = """
//!DESC count
//!REDUCE
//!BIND HOOKED
//!STORE hist 1024
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> hist: array<atomic<u32>, 256>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { atomicAdd(&hist[0], u32(textureLoad(t, id.xy, 0).r)); }
"""

    private val once = """
//!DESC finish
//!ONCE
//!GROUPS 1 1
//!STORE levels 16
@group(0) @binding(0) var<storage, read> hist: array<u32, 256>;
@group(0) @binding(1) var<storage, read_write> levels: vec4<f32>;
@compute @workgroup_size(1)
fn main() { levels = vec4<f32>(f32(hist[0])); }
"""

    private val apply = pass
        .replace("@compute", "@group(0) @binding(2) var<uniform> levels: vec4<f32>;\n@compute")
        .replace("{}", "{ let l = levels; }")

    @Test
    fun prepasses() {
        val net = WgslNetwork.parse(reduce + once + apply)
        assertEquals(listOf(WgslNetwork.Pass.Reduce, WgslNetwork.Pass.Once), net.prepasses.map { it.pass })
        assertEquals(1, net.stages.size)
        assertEquals(listOf("hist", "levels"), net.stores.map { it.name })
        assertTrue(net.stores.single { it.name == "levels" }.uniform)
        assertTrue(!net.stores.single { it.name == "hist" }.uniform)
        assertTrue(net.stages.single().readsStores)
        assertEquals(1, net.prepasses[1].groupsX)

        fails("a pre-pass after an ordinary one", reduce + apply + once)
        fails("an undeclared store", pass.replace("@compute", "@group(0) @binding(2) var<uniform> x: vec4<f32>;\n@compute"))
        fails("an ordinary pass writing a store", reduce + once + apply.replace("var<uniform> levels", "var<storage, read_write> levels"))
        fails("STORE on an ordinary pass", pass.replace("//!BIND HOOKED", "//!BIND HOOKED\n//!STORE x 16"))
        fails("a store nothing writes", reduce + once.replace("levels = vec4<f32>(f32(hist[0]));", "") + apply)
        fails("REDUCE binding a SAVE", reduce.replace("//!BIND HOOKED", "//!BIND OTHER") + once + apply)
        failsWith(
            "finish: a //!ONCE pass reads no texture",
            reduce + once.replace("//!ONCE", "//!ONCE\n//!BIND HOOKED")
                .replace("@compute", "@group(0) @binding(2) var t: texture_2d<f32>;\n@compute") + apply,
        )
        fails("GROUPS on REDUCE", reduce.replace("//!REDUCE", "//!REDUCE\n//!GROUPS 2 2") + once + apply)
        fails("both kinds", reduce.replace("//!REDUCE", "//!REDUCE\n//!ONCE") + once + apply)
        fails("STORE size", reduce.replace("hist 1024", "hist 1022") + once + apply)
        failsWith(
            "finish: //!STORE hist is declared twice",
            reduce + once.replace("//!STORE levels 16", "//!STORE levels 16\n//!STORE hist 16") + apply,
        )
        failsWith(
            "count: a //!REDUCE pass's 8x6 block must be powers of two",
            reduce.replace("@workgroup_size(8, 8)", "@workgroup_size(8, 6)") + once + apply,
        )
        failsWith(
            "levels: 16400 bytes, over a uniform's 16384",
            reduce + once.replace("levels 16", "levels 16400") + apply,
        )
        fails("only pre-passes", reduce + once)
    }

    @Test
    fun expressions() {
        assertEquals(1.0, eval("OUTPUT.w HOOKED.w / 1.3 >", "OUTPUT.w" to 300.0, "HOOKED.w" to 200.0), 0.0)
        assertEquals(0.0, eval("OUTPUT.w HOOKED.w / 1.3 >", "OUTPUT.w" to 200.0, "HOOKED.w" to 200.0), 0.0)
        assertEquals(2.0, eval("1 2 3 ?"), 0.0)
        assertEquals(3.0, eval("0 2 3 ?"), 0.0)
        assertEquals(42.0, eval("HOOKED.w 2 *", "HOOKED.w" to 21.0), 0.0)
        assertEquals(1.0, eval("1 0 ||  0 !  &&"), 0.0)
        assertEquals(8.0, SzExpr.parse("HOOKED.w 3 + 4 / 4 *", known).eval(mapOf("HOOKED.w" to 7.0), true), 0.0)
        for (bad in listOf("", "1 +", "1 2", "1foo", "HOOKED.x", "1 2 3")) {
            try {
                SzExpr.parse(bad, known); fail("accepted \"$bad\"")
            } catch (e: IllegalArgumentException) {
            }
        }
    }

    @Test
    fun shipped() {
        val net = WgslNetwork.parse(res("identity.wgsl"))
        assertEquals(1, net.stages.size)
        assertEquals(1, net.active(0.5f).size)
        assertEquals(1, net.active(2f).size)
        assertEquals(0, net.halo(net.active(2f), net.defaults()))
        val plan = net.plan(net.active(2f), 100, 2f)
        assertEquals(100, plan.result.width)
        assertEquals(100, plan.result.height)
        assertEquals(1, plan.steps.size)
        assertTrue(plan.steps[0].reads.single() === plan.input)
        assertTrue(plan.steps[0].writes === plan.result)
        assertEquals(1, plan.slots.size)
    }

    @Test
    fun samplers() {
        for ((name, reach) in listOf("catmull_rom.wgsl" to 2, "box_downscale.wgsl" to 0)) {
            val code = res(name)
            assertTrue(name, "fn resolve(src_start: vec2<f32>, scale: vec2<f32>, b: vec4<i32>)" in code)
            assertEquals(name, reach, WgslNetwork.sampler(code).reach)
            fails("a sampler is not a network", code)
        }
    }

    @Test
    fun samplerParams() {
        val body = "override sharpness: f32;\nfn resolve() {}\n"
        val params = WgslNetwork.sampler(
            "//!PARAM sharpness\n//!TYPE float\n//!DEFAULT 0.5\n//!MINIMUM 0\n//!MAXIMUM 1\n$body"
        ).params
        assertEquals("sharpness", params.single().name)
        assertEquals(0.5f, params.single().default)
        assertEquals(0, WgslNetwork.sampler(res("catmull_rom.wgsl")).params.size)
        samplerFails("//!PARAM sharpness\n//!DEFAULT 0.5\nfn resolve() {}\n")
        samplerFails("//!PARAM sharpness\n//!DEFAULT 0.5\n// override sharpness: f32;\n")
        samplerFails("//!PARAM sharpness\n$body")
        samplerFails("//!HOOK MAIN\n$body")
    }

    @Test
    fun boolParam() {
        val body = "override sharp: bool;\nfn resolve() {}\n"
        val param = WgslNetwork.sampler("//!PARAM sharp\n//!TYPE bool\n//!DEFAULT true\n$body").params.single()
        assertEquals(ImageFilterWgsl.ParamType.Bool, param.type)
        assertEquals(1f, param.default)
        samplerFails("//!PARAM sharp\n//!TYPE bool\n//!DEFAULT 1\n$body")
        samplerFails("//!PARAM sharp\n//!TYPE bool\n//!DEFAULT true\n//!MAXIMUM 1\n$body")
    }

    @Test
    fun enumParam() {
        val body = "override kernel: u32;\nfn resolve() {}\n"
        val head = "//!PARAM kernel\n//!TYPE enum\n"
        val param = WgslNetwork.sampler("$head//!OPTIONS box tent  lanczos\n//!DEFAULT tent\n$body").params.single()
        assertEquals(listOf("box", "tent", "lanczos"), param.options)
        assertEquals(1f, param.default)
        assertEquals(2f, param.maximum)
        assertEquals(2f, param.coerce(9f))
        samplerFails("$head//!DEFAULT tent\n$body")
        samplerFails("$head//!OPTIONS box tent\n//!DEFAULT 1\n$body")
        samplerFails("$head//!OPTIONS box box\n//!DEFAULT box\n$body")
        samplerFails("$head//!OPTIONS box 2x\n//!DEFAULT box\n$body")
        samplerFails("//!PARAM k\n//!OPTIONS a b\n//!DEFAULT 0\noverride k: f32;\n")
    }

    @Test
    fun reach() {
        val body = "fn resolve() {}\n"
        assertEquals(WgslNetwork.DEFAULT_REACH, WgslNetwork.sampler(body).reach)
        assertEquals(3, WgslNetwork.sampler("//!REACH 3\n$body").reach)
        assertEquals(0, WgslNetwork.sampler("//!PARAM k\n//!DEFAULT 1\n//!REACH 0\noverride k: f32;\n$body").reach)
        samplerFails("//!REACH 3\n//!REACH 3\n$body")
        samplerFails("//!REACH -1\n$body")
        samplerFails("//!REACH 17\n$body")
        samplerFails("//!REACH two\n$body")
    }

    private fun failsWith(message: String, src: String) {
        try {
            WgslNetwork.parse(src)
            fail("accepted: $message")
        } catch (e: IllegalArgumentException) {
            assertEquals(message, e.message)
        }
    }

    private fun samplerFails(src: String) {
        try {
            WgslNetwork.sampler(src)
            fail(src)
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test
    fun optional() {
        val bare = WgslNetwork.parse(pass.replace("//!HOOK MAIN\n", "").replace("//!COMPUTE 8 8\n", "")).stages.single()
        assertEquals(8, bare.blockX)
        assertEquals(8, bare.blockY)
        // Block and threads differ: 16x16 output pixels per 8x8 workgroup.
        val blocks = WgslNetwork.parse(pass.replace("COMPUTE 8 8", "COMPUTE 16 16")).stages.single()
        assertEquals(16, blocks.blockX)

        // A later pass reads the second x.
        val first = pass.replace("//!COMPUTE", "//!SAVE x\n//!COMPUTE")
        val net = WgslNetwork.parse(first + first.replace("//!DESC a", "//!DESC b") + pass.replace("BIND HOOKED", "BIND x"))
        val plan = net.plan(net.stages, 10, 1f)
        assertTrue(plan.steps[2].reads.single() === plan.steps[1].writes)
    }

    @Test
    fun page() {
        val wide = PageSize(1600, 2400)
        val tall = PageSize(3200, 9600)
        val sized = pass.replace("//!COMPUTE", "//!WIDTH HOOKED.w 4800 PAGE.w / *\n//!HEIGHT HOOKED.h 4800 PAGE.w / *\n//!COMPUTE")
        val net = WgslNetwork.parse(sized)
        assertTrue(net.usesPage)
        assertEquals(192, net.plan(net.stages, 64, 1f, wide).result.width)
        assertEquals(64, net.plan(net.stages, 64, 1f, tall).result.width)

        val gated = WgslNetwork.parse(pass.replace("//!COMPUTE", "//!WHEN PAGE.h 4000 <\n//!COMPUTE"))
        assertTrue(gated.usesPage)
        assertEquals(1, gated.active(1f, wide).size)
        assertEquals(0, gated.active(1f, tall).size)

        assertTrue(!WgslNetwork.parse(pass).usesPage)
        fails("PAGE in HALO", "//!HALO PAGE.w\n$pass")
        fails("bare PAGE", pass.replace("//!COMPUTE", "//!WHEN PAGE\n//!COMPUTE"))

        val saved = WgslNetwork.parse(
            pass.replace("//!COMPUTE", "//!SAVE PAGE\n//!COMPUTE") +
                pass.replace("//!COMPUTE", "//!WIDTH PAGE.w\n//!COMPUTE")
        )
        assertTrue(!saved.usesPage)
        assertEquals(64, saved.plan(saved.stages, 64, 1f, wide).result.width)
        // Its pass skipped, the page doesn't show through.
        assertTrue(runCatching { saved.plan(saved.stages.drop(1), 64, 1f, wide) }.isFailure)
    }

    @Test
    fun paramsInSizes() {
        val net = WgslNetwork.parse(
            "//!PARAM target\n//!DEFAULT 200\n" + pass.replace(
                "//!COMPUTE",
                "//!WIDTH HOOKED.w target * PAGE.w /\n//!HEIGHT HOOKED.h target * PAGE.w /\n" +
                    "//!WHEN PAGE.w target <\n//!COMPUTE"
            )
        )
        val page = PageSize(100, 150)
        fun width(target: Float) =
            floatArrayOf(target).let { net.plan(net.active(1f, page, it), 64, 1f, page, it).result.width }
        assertEquals(128, net.plan(net.active(1f, page), 64, 1f, page).result.width)
        assertEquals(256, width(400f))
        assertTrue(net.active(1f, page, floatArrayOf(100f)).isEmpty())
        fails("an unknown param", pass.replace("//!COMPUTE", "//!WIDTH HOOKED.w target *\n//!COMPUTE"))
    }

    @Test
    fun planSignature() {
        val net = WgslNetwork.parse(
            pass.replace("//!COMPUTE", "//!WHEN PAGE.w PAGE.h <\n//!COMPUTE") +
                pass.replace("//!COMPUTE", "//!WHEN PAGE.w PAGE.h >=\n//!COMPUTE")
        )
        fun signature(page: PageSize) = net.plan(net.active(1f, page), 64, 1f, page).signature
        assertTrue(signature(PageSize(100, 200)) != signature(PageSize(200, 100)))
        assertEquals(signature(PageSize(100, 200)), signature(PageSize(300, 400)))
    }

    @Test
    fun rejects() {
        WgslNetwork.parse(pass)
        fails("empty", "")
        fails("hook", pass.replace("//!HOOK MAIN", "//!HOOK LUMA"))
        fails("no workgroup size", pass.replace("@workgroup_size(8, 8)", ""))
        fails("too many invocations", pass.replace("COMPUTE 8 8", "COMPUTE 16 16").replace("(8, 8)", "(16, 16)"))
        fails("bind unknown", pass.replace("BIND HOOKED", "BIND nope"))
        fails("bind count", pass.replace("//!BIND HOOKED\n", ""))
        fails("all saved", pass.replace("//!COMPUTE", "//!SAVE x\n//!COMPUTE"))
        fails("save output", pass.replace("//!COMPUTE", "//!SAVE OUTPUT\n//!COMPUTE"))
        fails("group1", pass.replace("@group(0) @binding(0)", "@group(1) @binding(0)"))
        fails("dup idx", pass.replace("@binding(1)", "@binding(0)"))
        fails("read_write", pass.replace(", write>", ", read_write>"))
        fails("format", pass.replace("rgba16float", "r32float"))
        fails("u32", pass.replace("texture_2d<f32>", "texture_2d<u32>"))
        fails("no compute fn", pass.replace("@compute", ""))
        fails("halo", "//!HALO 99999\n$pass")
        fails("halo neg", "//!HALO -1\n$pass")
        fails("unknown directive", pass.replace("//!COMPUTE 8 8", "//!FOO 2\n//!COMPUTE 8 8"))
        fails("bad width", pass.replace("//!COMPUTE", "//!WIDTH HOOKED.w +\n//!COMPUTE"))
    }

    @Test
    fun hookInfo() {
        fun readsHook(src: String) = WgslNetwork.parse(src).stages.single().readsHook
        val hooked = pass.replace("@compute", "var<immediate> hook: HookInfo;\n@compute")
        assertTrue(readsHook(hooked))
        assertTrue(!readsHook(pass))
        assertTrue(!readsHook(pass.replace("@compute", "// var<immediate> hook: HookInfo;\n@compute")))
        assertTrue(!readsHook(pass.replace("@compute", "/* var<immediate> h: HookInfo; */\n@compute")))
        fails("other immediate", hooked.replace("HookInfo", "vec4<f32>"))
        fails("own HookInfo", pass.replace("@compute", "struct HookInfo { a: f32 }\n@compute"))
    }

    private val param = "//!PARAM g\n//!DESC grain\n//!DEFAULT 4.5\n//!MINIMUM 0\n//!MAXIMUM 10\n\n"

    private fun declares(vararg overrides: String) =
        pass.replace("@compute", overrides.joinToString("") { "$it\n" } + "@compute")

    private val withG = param + declares("override g: f32 = 1.0;")

    @Test
    fun params() {
        val n = "//!PARAM n\n//!TYPE uint\n//!DEFAULT 3\n"
        val net = WgslNetwork.parse(param + n + declares("override  n :u32;", "override g: f32 = 1.0;", "override own: f32 = 2.0;"))
        assertEquals(listOf("g", "n"), net.params.map { it.name })
        assertEquals("grain", net.params[0].description)
        assertEquals(4.5f, net.params[0].default)
        assertEquals(10f, net.params[0].maximum)
        assertEquals(ImageFilterWgsl.ParamType.UInt, net.params[1].type)
        assertEquals("", net.params[1].description)
        assertEquals(0f, net.params[1].minimum)
        assertEquals(null, net.params[1].maximum)
        assertEquals(3f, net.params[1].default)
        assertEquals(listOf(1, 0), net.stages.single().params)

        // Between passes too, without joining either; each pass gets only what it declares.
        val two = pass + withG.replace("//!DESC a", "//!DESC b")
        assertEquals(listOf(emptyList(), listOf(0)), WgslNetwork.parse(two).stages.map { it.params })
        // Undeclared: only the halo might read it.
        assertEquals(ImageFilterWgsl.ParamType.Float, WgslNetwork.parse(param + pass).params.single().type)
        // Untyped in WGSL.
        assertEquals(listOf(0), WgslNetwork.parse(param + declares("override g = 1.0;")).stages.single().params)

        fails("no default", param.replace("//!DEFAULT 4.5\n", "") + pass)
        fails("out of range", param.replace("4.5", "11") + pass)
        fails("int", param.replace("//!DEFAULT", "//!TYPE int\n//!DEFAULT") + pass)
        fails("type", param.replace("//!DEFAULT", "//!TYPE vec2\n//!DEFAULT") + pass)
        fails("twice", param + withG)
        fails("name", param.replace("PARAM g", "PARAM 1g") + pass)
        // Beside its override, and kept there so line numbers hold.
        val beside = pass.replace("@compute", param.trimEnd() + "\noverride g: f32;\n@compute")
        val inPass = WgslNetwork.parse(beside)
        assertEquals("grain", inPass.params.single().description)
        assertEquals(listOf(0), inPass.stages.single().params)
        assertTrue(inPass.stages.single().code, inPass.stages.single().code.startsWith(beside.substringAfter("//!COMPUTE 8 8\n")))
        WgslNetwork.parse(pass.replace("//!COMPUTE", "$param//!COMPUTE"))
        fails("too many", (0..64).joinToString("") { "//!PARAM p$it\n//!DEFAULT 0\n" } + pass)
    }

    @Test
    fun coerce() {
        val net = WgslNetwork.parse(
            param + "//!PARAM i\n//!TYPE int\n//!DEFAULT 2\n\n//!PARAM u\n//!TYPE uint\n//!DEFAULT 2\n\n" + pass
        )
        val (g, i, u) = net.params
        assertEquals(10f, g.coerce(20f))
        assertEquals(0f, g.coerce(-1f))
        assertEquals(0.25f, g.coerce(0.25f))
        assertEquals(3f, i.coerce(2.5f))
        assertEquals(-3f, i.coerce(-2.6f))
        // Unbounded, yet still what the WGSL type holds: past it, the pipeline fails.
        assertEquals(2147483520f, i.coerce(Float.POSITIVE_INFINITY))
        assertEquals(-2147483648f, i.coerce(-1e30f))
        assertEquals(0f, u.coerce(-5f))
        assertEquals(4294967040f, u.coerce(1e30f))
        val f = WgslNetwork.parse("//!PARAM f\n//!DEFAULT 0\n\n$pass").params.single()
        assertEquals(Float.MAX_VALUE, f.coerce(Float.POSITIVE_INFINITY))
    }

    @Test
    fun haloExpression() {
        // Before the param it names.
        val net = WgslNetwork.parse("//!HALO g 3 * 1 +\n$withG")
        assertEquals(15, net.halo(net.stages, net.defaults()))
        assertEquals(31, net.halo(net.stages, floatArrayOf(10f)))
        try {
            net.halo(net.stages, floatArrayOf(-1f)); fail("accepted a negative halo")
        } catch (e: IllegalArgumentException) {
        }
        fails("unknown param", "//!HALO h\n$withG")
        fails("texture size", "//!HALO HOOKED.w\n$pass")
        fails("default out of range", "//!HALO g 100 *\n$withG")
    }
}
