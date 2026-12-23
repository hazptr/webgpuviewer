package ca.mpreg.webgpuviewer.renderer

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * Keeps the texture data waiting for the GPU below what Dawn stages in one buffer, 4 MB. Past that it
 * allocates and clears another, and on a slow device the render thread stood still for a frame or two each
 * time. Render thread only.
 */
internal object Uploads {
    private const val MAX_IN_FLIGHT_BYTES = 3 * 1024 * 1024

    private val lock = Mutex()
    private var inFlight = 0

    /** Call before writing [bytes] of a texture; waits for earlier ones to land if there are too many. */
    suspend fun reserve(bytes: Int) = lock.withLock {
        if (inFlight > 0 && inFlight + bytes > MAX_IN_FLIGHT_BYTES) {
            val queue = WebGpuRenderer.device.queue
            // Sends the writes off: they otherwise wait for the next frame's submit.
            queue.submit(emptyArray())
            try {
                ErrorScopes.pumpingEvents { queue.onSubmittedWorkDone() }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                // A lost device, which its callback reports.
            }
            inFlight = 0
        }
        inFlight += bytes
    }
}
