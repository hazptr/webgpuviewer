# WebGPUViewer

An Android image viewer for comics and manga, drawn with WebGPU through
[androidx.webgpu](https://developer.android.com/jetpack/androidx/releases/webgpu). It shows pages
one at a time or as a continuous strip, and keeps them sharp at any zoom.

## Features

- **Paged and continuous reading:** horizontal or vertical, left-to-right or right-to-left, with
  two-page spreads, pinch zoom, double-tap zoom, panning and fling.
- **Page turn transitions:** slide, stack, flip, page fold, cube, sphere, fade and none.
- **High-quality tiles:** while the view is still, pages are redrawn in tiles at the resolution on
  screen, with tile size and pacing adapted to the device. Moving views draw through a fast path.
- **HDR:** extended-sRGB pages on displays that can show them, gain maps, and PQ/HLG sources;
  tone mapped on displays that can't.
- **Filters in WGSL:** image filters run once over each image; tile filters run per tile at the
  zoom shown. Both take user parameters, and can run their own pre-passes over the whole image
  first, such as its min, max and average, or a histogram for percentile levels.
  See the [shader spec](docs/shader-spec.md) and [examples](docs/examples).
- **Custom resampling:** the samplers that enlarge and shrink tiles can be replaced with your own
  WGSL, Catmull-Rom and box by default.
- **Colour:** 3D LUTs over page pixels, and post-processing over the whole frame.
- **Border trimming**, and animated pages.

## Requirements

- Android 8.0 (API 26) or later, on a device with WebGPU support.
- Jetpack Compose. A View wrapper is included for View-based layouts.

## Installation

The library is published to Maven Central as `ca.mpreg:webgpuviewer`:

```kotlin
dependencies {
    implementation("ca.mpreg:webgpuviewer:<version>")
}
```

It exposes `androidx.webgpu:webgpu` as an API dependency.

## Usage

Put an `ImageViewer` (or `ImageViewerContinuous` for a scrolling strip) in your layout, and give
its state a way to fetch pages. Page indexes are relative: 0 is the current page, -1 the one
before, 1 the one after.

```kotlin
val state = remember { ImageViewerState() }
ImageViewer(state = state)
```

From a View-based layout, use `ImageView` or `ImageViewContinuous`; each has a `state`.

Make an `Image` from decoded pixels, wrap it in a page, and return pages from `fetchPage`:

```kotlin
val image = Image(pixels, width, height)  // suspend; uploads to the GPU

val page = withContext(WebGpuRenderer.dispatcher) {
    ImagePage.ImageSingle(image).apply {
        parent = state
        x = homeX
        y = homeY
        scale = homeScale
    }
}

state.fetchPage = { index -> pages.getOrNull(current + index) }
state.onPageChange = { direction -> current += direction }
```

`Image` also takes HDR input (`hdr`, `hdrHeadroom`, `gainmap`), a background colour, and colours
to trim from the borders. Pages hold GPU memory: call `cleanup()` on a page once it's no longer
needed.

### Settings

`ImageViewerState` holds the viewer's options, among them:

| Property | Meaning |
|---|---|
| `isVertical`, `isReversed` | Reading direction. |
| `transition` | The page turn animation, such as `TransitionFlip` or `TransitionCube`. |
| `imageFilters`, `tileFilters` | Filters, such as `ImageFilterWgsl(source)`. |
| `upscaler`, `downscaler` | Resampling, such as `Sampler(source, name)`. |
| `imageLut`, `filters` | A 3D LUT over page pixels; post-processing over the frame. |
| `enableTiles` | Off draws through the fast path alone: no tiles or filters. |
| `holdUntilFinal` | Show a still view only once all its tiles are made. |
| `onTap`, `onLongTap`, `onPagePresented`, `onRenderUnavailable` | Callbacks. |

### Filters and samplers

Filters and samplers are WGSL files; [docs/shader-spec.md](docs/shader-spec.md) describes both
formats. Check one before giving it to a viewer, so a shader the device rejects fails with its
message instead of being skipped later:

```kotlin
val filter = ImageFilterWgsl(source, "Sharpen")  // throws if the file is malformed
filter.validate()                                // throws if the device rejects it
filter["strength"] = 0.5f                        // a //!PARAM
state.tileFilters = listOf(filter)

val sampler = Sampler(source, "Lanczos")
sampler.validate()
state.upscaler = sampler.with(mapOf("taps" to 3f))
```

A filter instance belongs to one viewer. Samplers are immutable: `with` returns a new one, and
assigning a different sampler redraws the tiles.

## Building

```sh
./gradlew :library:assembleRelease   # the AAR
./gradlew :library:test              # JVM unit tests
scripts/test-native.sh               # native code tests, on the host, without a device
```

## License

[MIT](LICENSE)
