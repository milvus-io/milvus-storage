// Copyright 2026 Zilliz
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

#pragma once

#include <memory>
#include <string>

#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/http/HttpRequest.h>
#include <aws/core/utils/memory/stl/AWSStreamFwd.h>
#include <aws/core/utils/memory/stl/AWSString.h>
#include <aws/core/utils/memory/stl/AWSStringStream.h>
#include <aws/core/utils/stream/ResponseStream.h>

#include "milvus-storage/common/constants.h"

namespace milvus_storage {

inline constexpr long kSTSConnectTimeoutMs = 1000;
inline constexpr long kSTSAttemptTimeoutMs = 5000;

struct STSRequestOptions {
  long timeout_ms = kSTSAttemptTimeoutMs;
  int32_t retry_count = DEFAULT_CREDENTIAL_REQUEST_RETRY_COUNT;
};

// STS runs under the provider's reload lock. Bound each exchange, including
// the response body, with the configured timeout. Blocking DNS can overrun it.
inline void ApplySTSTimeouts(Aws::Client::ClientConfiguration& config, const STSRequestOptions& options) {
  config.connectTimeoutMs = kSTSConnectTimeoutMs;
  config.httpRequestTimeoutMs = options.timeout_ms;
}

// SetResendableBody sets body as the content of request and makes every attempt
// send all of it. AWSHttpResourceClient retries by sending the same request
// again, and the HTTP client reads the body from the stream's current
// position, so after an attempt that uploaded the body, a retry without a
// rewind goes out with the original Content-Length and no body, and the server
// waits for a body that never arrives. The SDK's curl client creates the
// response stream at the start of each attempt, before it uploads the body, so
// the body is rewound there; clear() resets the end-of-stream flags that the
// previous upload left, without which seekg() does nothing.
inline void SetResendableBody(Aws::Http::HttpRequest& request, const Aws::String& body, const char* allocation_tag) {
  auto stream = Aws::MakeShared<Aws::StringStream>(allocation_tag);
  *stream << body;
  request.AddContentBody(stream);
  request.SetContentLength(std::to_string(body.size()));
  Aws::IOStreamFactory response_stream_factory = request.GetResponseStreamFactory();
  if (!response_stream_factory) {
    response_stream_factory = Aws::Utils::Stream::DefaultResponseStreamFactoryMethod;
  }
  request.SetResponseStreamFactory([stream, response_stream_factory] {
    stream->clear();
    stream->seekg(0);
    return response_stream_factory();
  });
}

}  // namespace milvus_storage
