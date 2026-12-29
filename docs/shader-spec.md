# Writing filters

A filter is one WGSL file, of one of two kinds:

- An **image filter**: compute passes that change the image. The format is
  [mpv's user shader headers](https://libmpv.org/manual/mpv#options-glsl-shaders), with WGSL
  compute shaders (entry point `main`) for the pass bodies.
- A **sampler**: a `resolve` function that resizes the image.

`ImageFilterWgsl` reads image filters and `Sampler` reads samplers. Both reject a file that breaks
these rules, with a message naming the pass or param. Templates of each are at the end.

## Title and description

Optional `///` lines at the top: the name, a blank `///`, then the description. A blank `///`
starts a new paragraph. The library treats them as comments; tools that list filters show them.

```wgsl
/// Soft grain
///
/// Blurs by a radius, then adds grain.
```

## Params

Values the viewer can change, in both kinds. A `//!PARAM` block, a line that isn't `//!`, then a
WGSL `override` of the same name:

```wgsl
//!PARAM radius
//!DESC Blur radius, in pixels.
//!TYPE uint
//!DEFAULT 2
//!MAXIMUM 16
override radius: u32 = 2u;
```

| Directive | Meaning |
|---|---|
| `//!PARAM name` | Starts the block. The `override` of this name gets its value. |
| `//!DESC text` | Shown under its control. |
| `//!TYPE type` | `float` (the default), `int`, `uint`, `bool` or `enum`. |
| `//!DEFAULT value` | Required. |
| `//!MINIMUM n` / `//!MAXIMUM n` | Optional bounds, which set values are clamped to; not for `bool` or `enum`. |
| `//!OPTIONS a b c` | An enum's choices, by name; its value is the index. |

| `//!TYPE` | `override` type | `//!DEFAULT` | Bounds |
|---|---|---|---|
| `float` | `f32` | a number | optional |
| `int` | `i32` | a whole number | optional |
| `uint` | `u32` | a whole number ≥ 0 | optional; 0 at least |
| `bool` | `bool` | `true` or `false` | none |
| `enum` | `u32` | an option's name | none; `//!OPTIONS` needed |

- Names, and an enum's options, are letters, digits and `_`, not starting with a digit. At most
  64 params, and 64 distinct options each. The default must be within the bounds.
- The block ends at the first line not its own. Put it just above its `override`, inside the pass:
  there it stays a comment of the WGSL.
- Declare the `override` without `@id`. Its initializer, if any, is not used: the app always
  sets the value. A type that doesn't match fails the filter if a value doesn't convert.
- A new value rebuilds the pipelines of the passes that declare it. Other overrides are left
  alone.
- Expressions can use them by name, so one can set a size, a scale or a halo. A param that only
  does that still needs its `override`.

## Image filters

Passes, each its directives then its WGSL. A directive after code starts the next pass, and WGSL
before a pass's first directive is ignored. A one-pass filter needs only `//!BIND HOOKED` and its
bindings. At least one pass has no `//!SAVE`: its output replaces `HOOKED`, the network's result.

### Pass directives

| Directive | Meaning |
|---|---|
| `//!DESC name` | Names the pass in errors; `pass0`, `pass1`, ... without it. |
| `//!BIND TEX` | A texture it reads: one per `texture_2d` binding, in binding order. `HOOKED` is the image; other names, earlier passes' `//!SAVE`. |
| `//!HALO expr` | Pixels read around each one (see [Halo](#halo)): before the first pass, every pass's; among a pass's directives, its own. |
| `//!SAVE TEX` | Names the output for later passes to `//!BIND`. Without it, the output replaces `HOOKED`. Saving a name again replaces it for later passes. |

### Bindings

Every binding is in `@group(0)`, each with its own index. The names below are examples.

| Declaration | Meaning |
|---|---|
| `var input_tex: texture_2d<f32>;` | One per `//!BIND`, in its order. |
| `var output_tex: texture_storage_2d<rgba16float, write>;` | Exactly one, write-only; `rgba16float` or `rgba8unorm`. The pass's output takes this format. |
| `var linear_sampler: sampler;` | Optional: bilinear, clamped to the edge. |
| `var<uniform> name: T;` / `var<storage, read> name: T;` | Optional: a [pre-pass](#pre-passes)'s store, by its name. |

The entry point is

```wgsl
@compute @workgroup_size(x, y) fn main(@builtin(global_invocation_id) id: vec3<u32>)
```

with `x × y ≤ 128`. Return early where `id.xy` is outside the output's `textureDimensions`: the
last workgroups overhang it. Textures are reused once their last reader has run.

### Halo

Image filters run on square blocks of the image, 64, 128 or 256 px as the device manages, each
given `//!HALO` pixels of real image around it. So `//!HALO` must cover all the passes read
around a pixel: the total over passes that read each other, written once. The network uses the
largest `//!HALO` of the passes that run, rounded up, and it must be 0 to 256 at the param
values in use. Too small, and seams show on the block grid.

### Advanced pass directives

| Directive | Meaning |
|---|---|
| `//!WIDTH expr` / `//!HEIGHT expr` | The output's size; `HOOKED.w` / `HOOKED.h` by default. `HOOKED.w 2 *` for a 2× upscaler. |
| `//!WHEN expr` | Runs only when nonzero, with `HOOKED.w` 256 ÷ page scale and `OUTPUT.w` 256. As an image filter, whose output serves every zoom, it's asked as at 100%: once, or per image if it uses `PAGE`. The file is test-run at the first of scale 1, 2 and 0.5 it runs at, on a 1024×1536 page, else 512×768, 4096×6144 or 1536×1024; if it runs on none, it isn't tested. |
| `//!COMPUTE bw bh [tx ty]` | Output pixels per workgroup; `@workgroup_size`'s by default (one per invocation). Threads, if given, are ignored: `@workgroup_size` sets them. Only compute passes are supported. |
| `//!HOOK MAIN` | Accepted (`MAIN` or `RGB`), for mpv; does nothing, as there's only one place a pass runs. |
| `//!COMPONENTS n` | Accepted (1 to 4), for mpv; does nothing. |

The output must be square. As a tile filter, any multiple of the input works. As an image filter
the multiple must be in 64ths, so that neighbouring blocks meet: 2×, 1.5×, 1.25×, 0.5×, down to
1/64×, but not 4/3× or 1.2×. With several image filters, that goes for their product after each
one, and the denominators multiply: 1.5× twice is in quarters. Where it doesn't fit, the page's
tiles are left blank and the reason is logged. The file is only checked for square.

The app widens the halo to suit a fraction. A pass in between, such as one a third the size, is
yours to line up: `hook.origin` says where its input starts.

A pass at 1/2, 1/4 and so on, in a filter after a fractional one, multiplies the denominator too: after
181/64×, one at 1/2 is in 128ths, and doesn't fit. Put such a filter first, or round to a coarser
fraction, such as 32nds.

`//!WIDTH` and `//!HEIGHT` for a page about 4800 pixels wide, to the nearest 64th below, and a pass
for smaller pages only:

```wgsl
//!WIDTH HOOKED.w 4800 64 * PAGE.w / * 64 /
//!HEIGHT HOOKED.h 4800 64 * PAGE.w / * 64 /
//!WHEN PAGE.w 4000 <
```

### Expressions

mpv's reverse Polish notation, space-separated: numbers, names, and
`! + - * / % > < >= <= == != && || ?` (`c a b ?` is `a` if `c` is nonzero, else `b`).
`HOOKED.w 2 *` doubles the width; `radius 2 * 1 +` is twice the radius plus one. In `//!WIDTH` and
`//!HEIGHT`, `/` drops the fraction: multiply first, or by a decimal, as in `HOOKED.w 1.5 *`.

`OUTPUT` is the size the result will be resized to, so `OUTPUT.w HOOKED.w /` is the page scale.
In `//!WHEN` those are for a nominal 256-pixel tile: ratios mean something, absolute sizes don't.

`PAGE` is the whole image the filter is given, in pixels, after the image filters before it, uncropped.
`HOOKED` is only a block of it. What runs, and its scale, may then differ from page to page, and
between the two images of a spread. As a tile filter it's the same at every zoom, counts the image
filters too, and a spread's two images share the larger's.

Which names each takes:

| Directive | Names |
|---|---|
| `//!WIDTH` / `//!HEIGHT` | `NAME.w` and `NAME.h` of `HOOKED`, `OUTPUT`, `PAGE` or an earlier pass's `//!SAVE`, and params. |
| `//!WHEN` | `HOOKED.w`, `HOOKED.h`, `OUTPUT.w`, `OUTPUT.h`, `PAGE.w`, `PAGE.h` and params. |
| `//!HALO` | Params only. |

### Pre-passes

Passes that run before the others, once per image, to work something out about the whole image:
min and max, a histogram, percentiles, peaks. What they `//!STORE` every later pass can read.

```wgsl
//!DESC count
//!REDUCE
//!BIND HOOKED
//!STORE hist 1024
@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> hist: array<atomic<u32>, 256>;
...

//!DESC levels
//!ONCE
//!STORE levels 16
@group(0) @binding(0) var<storage, read> hist: array<u32, 256>;
@group(0) @binding(1) var<storage, read_write> levels: vec4<f32>;
...

//!DESC apply
//!BIND HOOKED
@group(0) @binding(1) var<uniform> levels: vec4<f32>;
...
```

| Directive | Meaning |
|---|---|
| `//!REDUCE` | Runs over every tile of the image, one dispatch each: `HOOKED` is the tile, `hook.origin` where it is in the image. A spread's two images go into the same results. |
| `//!ONCE` | Runs once, with no texture: to set starting values before the reduces, or to finish after them (percentiles, peaks, a sum over a count). |
| `//!STORE name bytes` | Names a buffer of that many bytes (a multiple of 4), zeroed before the first pre-pass. At most 1 MB in all. |
| `//!GROUPS x y` | A `//!ONCE` pass's workgroups; 1 1 by default. |

- **Order:** pre-passes come before every other pass in the file, and run in file order, all of
  them before any other pass.
- **Binding a store:** by its name, as the variable's: `var<storage, read_write>` to write it
  (the pass that stores it must), `var<storage, read>` or `var<uniform>` to read it. Ordinary
  passes only read. A store read as a uniform is at most 16 KB, and a pass binds at most 4 as
  `var<storage>`: the most every device allows.
- **A reduce's bounds:** check pixels against `hook.page_size`, not `textureDimensions`: a
  tile's texture can be a few texels wider than its real pixels. Its block, `//!COMPUTE`'s or
  `@workgroup_size`'s, must be powers of two, so it divides a tile.
- **What they see:** the image as decoded, before any filter, whatever runs before this filter:
  stored values, sRGB-encoded, extended sRGB in an HDR image. A pre-pass can't write a texture,
  or `//!SAVE`, `//!WIDTH`, `//!HEIGHT`, `//!WHEN` or `//!HALO`.
- **Nothing to measure:** over a page with no image of its own, a `//!REDUCE` runs on no tile,
  and the stores keep what the `//!ONCE` passes put there: treat a zero count as nothing measured.
- **When:** only when a pass that runs reads a store, once per image, again when the image's
  contents or a param a pre-pass uses change. A tile filter on a two-page spread gets both
  images' together; an image filter, each image's own. A GPU error in one fails
  the filter.
- **Shared:** filters whose pre-passes are the same, character for character, with the same
  stores and the same values for the params they use, run them once per image between them. Each
  file still works alone; copy the pre-passes into each filter that wants them.
- **Floats with atomics:** atomics are `u32` and `i32` only. `float_to_ordered(f32) -> u32` and
  `ordered_to_float(u32) -> f32`, added to every pass, map every finite float to an integer of the
  same order, so `atomicMin` and `atomicMax` work on floats. Start a minimum at `0xffffffffu`
  from a `//!ONCE` pass first. A filter may not define functions of those names.
- **Examples:** [image_stats.wgsl](examples/image_stats.wgsl), per channel min, max and average
  to paste into a filter; [auto_levels.wgsl](examples/auto_levels.wgsl), min and max in one
  short reduce pass; and
  [percentile_levels.wgsl](examples/percentile_levels.wgsl), from a histogram.

### HookInfo

Where the block is on the page. Declared for you in every pass, so none may define its own; a
pass reads it with `var<immediate> hook: HookInfo;`, and may declare no other `var<immediate>`.

```wgsl
struct HookInfo {
    origin: vec2<f32>,     // the input's texel (0, 0), from the page's top-left
    page_size: vec2<f32>,  // the page's size
    page_scale: f32,       // the scale the filter runs at
    input_scale: f32,      // input pixels per page pixel
    output_size: f32,      // the side, in pixels, the chain's result is cut to
    page_seed: u32,        // fixed per page, for noise that matches across its tiles
}
```

- `origin` and `page_size` are in the network's input pixels: a pass reading a resized texture
  scales them itself.
- As an image filter, the page is the image, `page_scale` is 1, `output_size` is the block as kept
  in the image's level, and `page_seed` is 0, as that serves every page.

A network has no resolve of its own: the app's [samplers](#samplers) resize its output.

### Image filters and tile filters

The same file can run two ways, as the app chooses:

- **Image filter** (`ImageViewerState.imageFilters`): over the whole image, in blocks, once, as
  at 100% zoom. The output is kept as a level of the image, so it serves every zoom. Needs a
  scale in 64ths. Left out where the page is shown at less than about 1/32 of that scale.
- **Tile filter** (`ImageViewerState.tileFilters`): per high-quality tile, at the zoom shown, and
  kept only as long as the tile. Less memory, more work; any square scale.

## Samplers

No `//!` lines but `//!PARAM` blocks and an optional `//!REACH` ([below](#reach)). Defines

```wgsl
fn resolve(src_start: vec2<f32>, scale: vec2<f32>, b: vec4<i32>) -> vec4<f32>
```

| | Meaning |
|---|---|
| `src_start` | The output pixel's footprint's top-left, in source texels. |
| `scale` | The footprint's size in texels: under 1 enlarges, over 1 reduces. |
| `b` | The first (`xy`) and last (`zw`) texel it may read. |
| `load(clamp(p, b.xy, b.zw))` | The only way to read a texel: sRGB, straight alpha. In an HDR tile it's extended sRGB, past 0 to 1 either way. Texel `p`'s centre is `p + 0.5`. |
| `return` | The pixel's colour, in `load`'s terms. Alpha is clamped to 0 to 1; colour is clamped only after tile filters, so an HDR tile keeps values past 1. |
| Not allowed | Bindings, `var<immediate>`, entry points, and the hosts' names: `load`, `vs_main`, `fs_main`, `VertexOutput`, `Resize`, `resize_src`, `resize_params`, `Uniforms`, `transform`, `src_tex0` to `src_tex3`, `src_at`, `src_per_dst`, `tileLoad`. |
| Reducing | Widen the kernel by `scale` where it's over 1. |
| Alpha | Weight colour by alpha, then divide by the summed alpha. |

The viewer has two: `ImageViewerState.upscaler` where a tile enlarges (Catmull-Rom by default)
and `ImageViewerState.downscaler` where it shrinks (box by default). Any sampler handles any
ratio, so either may take it.

### Reach

How many texels the kernel reads past the pixel's footprint, the source it covers: a sampler's
`//!HALO`. The app works in tiles, and a texel past a tile's edge is real only if the app made
room for it; otherwise the read clamps, and seams show between tiles. Declare it with
`//!REACH n`, 0 to 16, at most once; 2 if absent.

```wgsl
//!REACH 1
```

| Directive | Kernel |
|---|---|
| `//!REACH 0` | Box: reads only what the pixel covers. |
| `//!REACH 1` | Bilinear or tent, enlarging. |
| `//!REACH 2` | Catmull-Rom or bicubic, enlarging. The default. |
| `//!REACH 3` | Lanczos-3, enlarging. |

Reading a filter's output, the app keeps that many texels past every tile. Reading the image
itself, it draws from a window around the view, so the room depends on where the pixel is, and `b`
may be the window's edge, not the image's. Count it where the kernel reads furthest: one widened
by `scale` when reducing reaches further as the scale grows, past any fixed number, so keep it
small.

## Templates

Both are valid as they are.

### Image filter: two passes, a halo, a param, HookInfo

```wgsl
/// Soft grain
///
/// Blurs by a radius, then adds grain.

//!HALO radius 2 *

//!PARAM radius
//!DESC Blur radius, in pixels.
//!TYPE uint
//!DEFAULT 2
//!MAXIMUM 16

//!DESC blur-x
//!BIND HOOKED
//!SAVE BLURX
@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba16float, write>;
override radius: u32 = 2u;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(output_tex));
    let p = vec2<i32>(id.xy);
    if (any(p >= size)) {
        return;
    }
    let r = i32(radius);
    var sum = vec4<f32>(0.0);
    for (var d = -r; d <= r; d++) {
        sum += textureLoad(input_tex, clamp(p + vec2<i32>(d, 0), vec2<i32>(0), size - 1), 0);
    }
    textureStore(output_tex, p, sum / f32(2 * r + 1));
}

//!DESC blur-y-grain
//!BIND BLURX
@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba16float, write>;
var<immediate> hook: HookInfo;
override radius: u32 = 2u;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(output_tex));
    let p = vec2<i32>(id.xy);
    if (any(p >= size)) {
        return;
    }
    let r = i32(radius);
    var sum = vec4<f32>(0.0);
    for (var d = -r; d <= r; d++) {
        sum += textureLoad(input_tex, clamp(p + vec2<i32>(0, d), vec2<i32>(0), size - 1), 0);
    }
    // Grain from the pixel's place in the image, so it matches across blocks.
    let at = vec2<u32>(hook.origin + vec2<f32>(p) + 65536.0);
    var h = at.x * 1664525u + at.y * 1013904223u + hook.page_seed;
    h = (h ^ (h >> 16u)) * 2246822519u;
    let grain = f32(h >> 16u) / 65535.0 - 0.5;
    let c = sum / f32(2 * r + 1);
    textureStore(output_tex, p, vec4<f32>(c.rgb + 0.02 * grain, c.a));
}
```

### Sampler: a tent filter with a bool param and its reach

```wgsl
/// Tent
///
/// Bilinear when enlarging; averages what each pixel covers when reducing.

// Bilinear reads a texel past the footprint.
//!REACH 1

//!PARAM linear
//!DESC Filter in linear light, not in sRGB as stored.
//!TYPE bool
//!DEFAULT true
override linear: bool = true;

// Odd-symmetric, so an HDR tile's extended-sRGB negatives survive.
fn tent_to_linear(c: vec3<f32>) -> vec3<f32> {
    let a = abs(c);
    return sign(c) * select(pow((a + 0.055) / 1.055, vec3<f32>(2.4)), a / 12.92, a <= vec3<f32>(0.04045));
}

fn tent_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let a = abs(c);
    return sign(c) * select(1.055 * pow(a, vec3<f32>(1.0 / 2.4)) - 0.055, a * 12.92, a <= vec3<f32>(0.0031308));
}

fn resolve(src_start: vec2<f32>, scale: vec2<f32>, b: vec4<i32>) -> vec4<f32> {
    let center = src_start + 0.5 * scale;
    let s = max(scale, vec2<f32>(1.0));
    let first = vec2<i32>(floor(center - 0.5 - s));
    let last = vec2<i32>(ceil(center - 0.5 + s));

    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var y = first.y; y <= last.y; y++) {
        let wy = max(0.0, 1.0 - abs(f32(y) + 0.5 - center.y) / s.y);
        for (var x = first.x; x <= last.x; x++) {
            let w = wy * max(0.0, 1.0 - abs(f32(x) + 0.5 - center.x) / s.x);
            let c = load(clamp(vec2<i32>(x, y), b.xy, b.zw));
            let rgb = select(c.rgb, tent_to_linear(c.rgb), linear);
            sum += vec4<f32>(rgb * c.a, c.a) * w;
            total += w;
        }
    }
    let c = sum / max(total, 1e-4);
    let rgb = select(vec3<f32>(0.0), c.rgb / c.a, c.a > 0.0);
    return vec4<f32>(select(rgb, tent_to_srgb(rgb), linear), c.a);
}
```

The built-in samplers, [`catmull_rom.wgsl`](../library/src/main/resources/ca/mpreg/webgpuviewer/renderer/catmull_rom.wgsl)
and [`box_downscale.wgsl`](../library/src/main/resources/ca/mpreg/webgpuviewer/renderer/box_downscale.wgsl),
are fuller examples.
