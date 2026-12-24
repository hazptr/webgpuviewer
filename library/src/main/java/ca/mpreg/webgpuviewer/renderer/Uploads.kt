package ca.mpreg.webgpuviewer.renderer

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.time.Duration.Companion.milliseconds

/**
 * Keeps the texture data waiting for the GPU below what Dawn stages in one buffer, 4 MB. Past that it
 * allocates and clears another, and on a slow device the render thread stood still for a frame or two each
 * time. Render thread only.
 *
 * The data goes with the frames being drawn, never in a submit of its own: with no frames, nothing stands still.
 */
internal object Uploads {
    private const val MAX_IN_FLIGHT_BYTES = 3 * 1024 * 1024

    /** Without a submit for this long, nothing is moving. */
    private const val IDLE_NANOS = 100_000_000L

    private val lock = Mutex()
    private var inFlight = 0
    private var lastSubmit = 0L
    private var nextSubmit: CompletableDeferred<Unit>? = null

    /** Something was drawn, and took the data written so far with it. */
    fun onSubmit() {
        lastSubmit = System.nanoTime()
        nextSubmit?.complete(Unit)
        nextSubmit = null
    }

    /** Call before writing [bytes] of a texture; waits for earlier ones to land if there are too many. */
    suspend fun reserve(bytes: Int) = lock.withLock {
        if (inFlight > 0 && inFlight + bytes > MAX_IN_FLIGHT_BYTES) {
            if (System.nanoTime() - lastSubmit < IDLE_NANOS) awaitLanding()
            inFlight = 0
        }
        inFlight += bytes
    }

    private suspend fun awaitLanding() {
        val submit = nextSubmit ?: CompletableDeferred<Unit>().also { nextSubmit = it }
        withTimeoutOrNull((IDLE_NANOS / 1_000_000).milliseconds) { submit.await() } ?: return
        try {
            ErrorScopes.pumpingEvents { WebGpuRenderer.device.queue.onSubmittedWorkDone() }
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            // A lost device, which its callback reports.
        }
    }
}
