package ca.mpreg.webgpuviewer.renderer

import androidx.webgpu.BackendType

/** Read once, when [WebGpuRenderer] is first used, so set before that. Apart from it, as touching it starts the GPU. */
object WebGpuOptions {
    /** One of [BackendType]; Undefined takes what the device has. */
    @Volatile
    var backendType: Int = BackendType.Undefined
}
