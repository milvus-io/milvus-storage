// Copyright 2023 Zilliz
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
#include <cstdint>
#include <string>

namespace milvus_storage {

inline const std::string ARROW_FIELD_ID_KEY = "PARQUET:field_id";

inline const std::string GROUP_DELIMITER = ";";
inline const std::string COLUMN_DELIMITER = ",";
inline const std::string GROUP_FIELD_ID_LIST_META_KEY = "group_field_id_list";
inline const std::string STORAGE_VERSION_KEY = "storage_version";
inline constexpr char ROW_GROUP_META_KEY[] = "row_group_metadata";

inline const int64_t DEFAULT_ARROW_FILESYSTEM_S3_REQUEST_TIMEOUT_SEC = 10;
// Match Milvus minio.requestTimeoutMs for object storage I/O.
inline constexpr int64_t DEFAULT_FS_REQUEST_TIMEOUT_MS = 10000;
inline constexpr int64_t DEFAULT_CREDENTIAL_REQUEST_TIMEOUT_MS = 3000;
inline constexpr int64_t MIN_CREDENTIAL_REQUEST_TIMEOUT_MS = 500;
inline constexpr int64_t MAX_CREDENTIAL_REQUEST_TIMEOUT_MS = INT32_MAX;
inline constexpr int32_t DEFAULT_CREDENTIAL_REQUEST_RETRY_COUNT = 3;
inline constexpr int32_t MAX_CREDENTIAL_REQUEST_RETRY_COUNT = 10;

}  // namespace milvus_storage
