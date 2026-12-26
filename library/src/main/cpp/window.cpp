// What androidx.webgpu leaves out for a window; see NativeWindow.kt.
//
// Its windowFromSurface returns ANativeWindow_fromSurface's pointer, which carries a
// reference the caller has to release, and offers nothing to release it with.

#include <android/native_window.h>
#include <dlfcn.h>
#include <jni.h>

extern "C" JNIEXPORT void JNICALL
Java_ca_mpreg_webgpuviewer_renderer_NativeWindow_release(JNIEnv *, jobject, jlong window) {
  if (window != 0) ANativeWindow_release(reinterpret_cast<ANativeWindow *>(window));
}

// androidx.webgpu declares its methods @FastNative, so its caller counts as running Java code while it waits in one: the
// garbage collector can't pause it, and holds up every other thread until it returns. Called from here, the wait is in
// ordinary native code.
namespace {

template <typename Function> Function androidxMethod(JNIEnv *env, const char *name) {
  void *library = dlopen("libwebgpu_c_bundled.so", RTLD_NOW | RTLD_NOLOAD);
  void *found = library != nullptr ? dlsym(library, name) : nullptr;
  if (found == nullptr) env->ThrowNew(env->FindClass("java/lang/UnsatisfiedLinkError"), name);
  return reinterpret_cast<Function>(found);
}

} // namespace

extern "C" JNIEXPORT jobject JNICALL
Java_ca_mpreg_webgpuviewer_renderer_NativeWindow_currentTexture(JNIEnv *env, jobject, jobject surface) {
  static auto *method =
      androidxMethod<jobject (*)(JNIEnv *, jobject)>(env, "Java_androidx_webgpu_GPUSurface_getCurrentTexture");
  return method != nullptr ? method(env, surface) : nullptr;
}

extern "C" JNIEXPORT void JNICALL
Java_ca_mpreg_webgpuviewer_renderer_NativeWindow_present(JNIEnv *env, jobject, jobject surface) {
  static auto *method = androidxMethod<void (*)(JNIEnv *, jobject)>(env, "Java_androidx_webgpu_GPUSurface_present");
  if (method != nullptr) method(env, surface);
}
