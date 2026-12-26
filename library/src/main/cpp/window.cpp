// What androidx.webgpu leaves out for a window; see NativeWindow.kt.
//
// Its windowFromSurface returns ANativeWindow_fromSurface's pointer, which carries a
// reference the caller has to release, and offers nothing to release it with.

#include <android/native_window.h>
#include <cstdint>
#include <dlfcn.h>
#include <jni.h>

extern "C" JNIEXPORT void JNICALL
Java_ca_mpreg_webgpuviewer_renderer_NativeWindow_release(JNIEnv *, jobject, jlong window) {
  if (window != 0) ANativeWindow_release(reinterpret_cast<ANativeWindow *>(window));
}

namespace {

// The head of the platform's ANativeWindow (system/window.h), which vendor drivers compile against, so
// its layout is fixed. The NDK leaves out the call that sets a buffer's timestamp.
struct NativeWindowAbi {
  int32_t magic;
  int32_t version;
  void *reserved[4];
  void (*incRef)(void *);
  void (*decRef)(void *);
  uint32_t flags;
  int32_t minSwapInterval;
  int32_t maxSwapInterval;
  float xdpi;
  float ydpi;
  intptr_t oem[4];
  void *setSwapInterval;
  void *deprecated[3];
  void *query;
  int (*perform)(ANativeWindow *, int, ...);
};

constexpr int32_t WINDOW_MAGIC = '_' << 24 | 'w' << 16 | 'n' << 8 | 'd';
constexpr int SET_BUFFERS_TIMESTAMP = 7;

} // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_ca_mpreg_webgpuviewer_renderer_NativeWindow_setTimestamp(JNIEnv *, jobject, jlong window, jlong nanos) {
  auto *abi = reinterpret_cast<NativeWindowAbi *>(window);
  if (abi == nullptr || abi->magic != WINDOW_MAGIC || abi->version < static_cast<int32_t>(sizeof(NativeWindowAbi)) ||
      abi->perform == nullptr) {
    return JNI_FALSE;
  }
  return abi->perform(reinterpret_cast<ANativeWindow *>(window), SET_BUFFERS_TIMESTAMP, static_cast<int64_t>(nanos)) == 0;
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
