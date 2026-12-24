package ca.mpreg.webgpuviewer.renderer

import androidx.webgpu.GPURequestCallback
import kotlinx.coroutines.delay
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.Executor
import kotlin.time.Duration.Companion.milliseconds

/**
 * Keeps the texture data waiting for the GPU below what Dawn stages in one buffer, 4 MB. Past that it
 * allocates and clears another, and on a slow device the render thread stood still for a frame or two each
 * time. Render thread only.
 *
 * The data goes with the frames being drawn, never in a submit of its own. So this waits only while something
 * moves: at rest a stall shows nowhere, and the next frame may be the very one waiting for its data.
 */
internal object Uploads {
    private const val MAX_IN_FLIGHT_BYTES = 3 * 1024 * 1024

    /** Without a frame for this many display frames, none is coming. */
    private const val IDLE_FRAMES = 3

    /** Whether the view being drawn moves. Any thread. */
    @Volatile
    var moving = false

    private val lock = Mutex()

    /** Written, for the next submit to take along. */
    private var unsent = 0

    /** Submitted, and not yet read by the GPU. */
    private var landing = 0

    private var lastSubmit = 0L

    /** Something was submitted, and took the data written so far with it. */
    fun onSubmit() {
        lastSubmit = System.nanoTime()
        val sent = unsent
        if (sent == 0) return
        unsent = 0
        landing += sent
        WebGpuRenderer.device.queue.onSubmittedWorkDone(Executor(Runnable::run), object : GPURequestCallback<Unit> {
            override fun onResult(result: Unit) {
                landing -= sent
            }

            // A lost device, which its callback reports.
            override fun onError(exception: Exception) {
                landing -= sent
            }
        })
    }

    /** Call before writing [bytes] of a texture; waits for earlier ones to land if there are too many. */
    suspend fun reserve(bytes: Int) = lock.withLock {
        while (isFull(bytes) && isDrawing()) {
            // Reports what landed.
            WebGpuRenderer.instance.processEvents()
            if (isFull(bytes)) delay(1.milliseconds)
        }
        unsent += bytes
    }

    private fun isFull(bytes: Int) = unsent + landing > 0 && unsent + landing + bytes > MAX_IN_FLIGHT_BYTES

    private fun isDrawing() = WebGpuRenderer.isAvailable && moving &&
            System.nanoTime() - lastSubmit < IDLE_FRAMES * WebGpuRenderer.frameNanos
}
