// Copyright 2025 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "milvus-storage/ffi_jni.h"
#include "milvus-storage/ffi_c.h"
#include "jni_raii.h"
#include <arrow/result.h>
#include <arrow/util/utf8.h>
#include <boost/nowide/utf/convert.hpp>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <memory>
#include <utility>

using namespace milvus_storage::jni;

namespace milvus_storage::jni {

bool JavaStringToUtf8(JNIEnv* env, jstring value, std::string& out) {
  if (env->ExceptionCheck())
    return false;
  if (value == nullptr) {
    Throw(env, "java/lang/IllegalArgumentException", "String argument must not be null");
    return false;
  }
  const auto length = env->GetStringLength(value);
  const auto release = [env, value](const jchar* chars) { env->ReleaseStringChars(value, chars); };
  std::unique_ptr<const jchar, decltype(release)> chars(env->GetStringChars(value, nullptr), release);
  if (!chars)
    return false;
  const std::u16string_view utf16(reinterpret_cast<const char16_t*>(chars.get()), static_cast<size_t>(length));
  auto utf8 = arrow::util::UTF16StringToUTF8(utf16);
  if (!utf8.ok()) {
    Throw(env, "java/lang/IllegalArgumentException", utf8.status().message().c_str());
    return false;
  }
  out = std::move(utf8).ValueOrDie();
  if (out.find('\0') != std::string::npos) {
    Throw(env, "java/lang/IllegalArgumentException", "String contains an embedded NUL");
    return false;
  }
  if (out.size() > std::numeric_limits<uint32_t>::max()) {
    Throw(env, "java/lang/IllegalArgumentException", "String exceeds the C API length limit");
    return false;
  }
  return true;
}

jstring Utf8ToJavaString(JNIEnv* env, std::string_view utf8) {
  if (env->ExceptionCheck())
    return nullptr;
  const auto utf16 = arrow::util::UTF8StringToUTF16(utf8);
  if (!utf16.ok()) {
    Throw(env, "java/lang/IllegalArgumentException", utf16.status().message().c_str());
    return nullptr;
  }
  if (utf16->size() > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
    Throw(env, "java/lang/IllegalArgumentException", "String exceeds the JVM length limit");
    return nullptr;
  }
  return env->NewString(reinterpret_cast<const jchar*>(utf16->data()), static_cast<jsize>(utf16->size()));
}

}  // namespace milvus_storage::jni

void ThrowJavaExceptionFromFFIResult(JNIEnv* env, const struct LoonFFIResult* result) {
  if (env->ExceptionCheck() || loon_ffi_is_success(const_cast<LoonFFIResult*>(result)))
    return;
  LocalRef<jclass> cls(env, env->FindClass("io/milvus/storage/MilvusStorageException"));
  if (cls.get() == nullptr)
    return;
  jmethodID ctor = env->GetMethodID(cls.get(), "<init>", "(ILjava/lang/String;)V");
  if (ctor == nullptr)
    return;
  const char* message = loon_ffi_get_errmsg(const_cast<LoonFFIResult*>(result));
  // Native errors can contain non-UTF-8 path bytes. Replace malformed sequences
  // in diagnostics so decoding never hides the original FFI error code.
  const std::string_view bytes = message != nullptr ? message : "";
  const auto length = std::min<size_t>(bytes.size(), std::numeric_limits<jsize>::max());
  const auto utf16 = boost::nowide::utf::convert_string<char16_t>(bytes.data(), bytes.data() + length);
  LocalRef<jstring> text(
      env, env->NewString(reinterpret_cast<const jchar*>(utf16.data()), static_cast<jsize>(utf16.size())));
  if (text.get() == nullptr)
    return;
  LocalRef<jobject> exception(env, env->NewObject(cls.get(), ctor, static_cast<jint>(result->err_code), text.get()));
  if (env->ExceptionCheck())
    return;
  if (exception.get() != nullptr)
    env->Throw(static_cast<jthrowable>(exception.get()));
}

jobjectArray ConvertToJavaStringArray(JNIEnv* env, const char* const* strings, size_t count) {
  return Guard<jobjectArray>(env, nullptr, [&]() -> jobjectArray {
    if (env->ExceptionCheck())
      return nullptr;
    if (count > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
      Throw(env, "java/lang/IllegalArgumentException", "String array exceeds Java array length limit");
      return nullptr;
    }
    LocalRef<jclass> string_class(env, env->FindClass("java/lang/String"));
    if (string_class.get() == nullptr)
      return nullptr;
    LocalRef<jobjectArray> result(env, env->NewObjectArray(static_cast<jsize>(count), string_class.get(), nullptr));
    if (result.get() == nullptr)
      return nullptr;
    for (size_t i = 0; i < count; ++i) {
      if (strings[i] == nullptr) {
        Throw(env, "java/lang/IllegalArgumentException", "String array element must not be null");
        return nullptr;
      }
      LocalRef<jstring> value(env, Utf8ToJavaString(env, strings[i]));
      if (value.get() == nullptr)
        return nullptr;
      env->SetObjectArrayElement(result.get(), static_cast<jsize>(i), value.get());
      if (env->ExceptionCheck())
        return nullptr;
    }
    return result.release();
  });
}

const char** ConvertFromJavaStringArray(JNIEnv* env, jobjectArray java_array, size_t* out_count) {
  *out_count = 0;
  return Guard<const char**>(env, nullptr, [&]() -> const char** {
    if (env->ExceptionCheck() || java_array == nullptr)
      return nullptr;
    const jsize count = env->GetArrayLength(java_array);
    if (count == 0)
      return nullptr;
    auto cleanup = [env, count](const char** values) { FreeStringArray(env, values, static_cast<size_t>(count)); };
    std::unique_ptr<const char*, decltype(cleanup)> strings(
        static_cast<const char**>(calloc(static_cast<size_t>(count), sizeof(char*))), cleanup);
    if (strings.get() == nullptr) {
      Throw(env, "java/lang/OutOfMemoryError", "Cannot allocate native string array");
      return nullptr;
    }
    LocalRef<jclass> string_class(env, env->FindClass("java/lang/String"));
    if (string_class.get() == nullptr)
      return nullptr;
    for (jsize i = 0; i < count; ++i) {
      LocalRef<jobject> element(env, env->GetObjectArrayElement(java_array, i));
      if (env->ExceptionCheck())
        return nullptr;
      if (element.get() == nullptr || !env->IsInstanceOf(element.get(), string_class.get())) {
        Throw(env, "java/lang/IllegalArgumentException", "String array elements must be non-null strings");
        return nullptr;
      }
      ScopedUtf8 value(env, static_cast<jstring>(element.get()));
      if (!value.valid())
        return nullptr;
      strings.get()[i] = strdup(value.get());
      if (strings.get()[i] == nullptr) {
        Throw(env, "java/lang/OutOfMemoryError", "Cannot copy native string array element");
        return nullptr;
      }
    }
    *out_count = static_cast<size_t>(count);
    return strings.release();
  });
}

void FreeStringArray(JNIEnv*, const char** strings, size_t count) {
  if (strings != nullptr) {
    for (size_t i = 0; i < count; ++i) free(const_cast<char*>(strings[i]));
    free(strings);
  }
}
