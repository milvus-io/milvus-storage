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

#include "milvus-storage/manifest.h"

#include <algorithm>
#include <sstream>
#include <cstring>
#include <filesystem>
#include <limits>
#include <unordered_set>

#include <arrow/status.h>
#include <arrow/result.h>
#include <avro/Compiler.hh>
#include <avro/DataFile.hh>
#include <avro/Decoder.hh>
#include <avro/Encoder.hh>
#include <avro/Specific.hh>
#include <avro/Stream.hh>
#include <boost/container_hash/hash.hpp>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "milvus-storage/common/config.h"
#include "milvus-storage/common/path_util.h"
#include "milvus-storage/common/layout.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/upload_conditional.h"
#include "milvus-storage/format/paimon/paimon_common.h"

// Specialize codec_traits for custom types in the avro namespace
namespace avro {

// Avro natively supports std::map but not std::unordered_map.
// This codec_traits bridges unordered_map to Avro's map wire format.
template <typename V>
struct codec_traits<std::unordered_map<std::string, V>> {
  static void encode(Encoder& e, const std::unordered_map<std::string, V>& m) {
    e.mapStart();
    if (!m.empty()) {
      e.setItemCount(m.size());
      for (const auto& [k, v] : m) {
        e.startItem();
        avro::encode(e, k);
        avro::encode(e, v);
      }
    }
    e.mapEnd();
  }

  static void decode(Decoder& d, std::unordered_map<std::string, V>& m) {
    m.clear();
    for (size_t n = d.mapStart(); n != 0; n = d.mapNext()) {
      for (size_t i = 0; i < n; ++i) {
        std::string key;
        avro::decode(d, key);
        V val;
        avro::decode(d, val);
        m[std::move(key)] = std::move(val);
      }
    }
  }
};

template <>
struct codec_traits<milvus_storage::api::ColumnGroupFile> {
  static void encode(Encoder& e, const milvus_storage::api::ColumnGroupFile& file) {
    avro::encode(e, file.path);
    avro::encode(e, file.start_index);
    avro::encode(e, file.end_index);
    avro::encode(e, file.properties);
  }

  static void decode(Decoder& d, milvus_storage::api::ColumnGroupFile& file) {
    avro::decode(d, file.path);
    avro::decode(d, file.start_index);
    avro::decode(d, file.end_index);
    avro::decode(d, file.properties);
  }
};

template <>
struct codec_traits<milvus_storage::api::FooterBundleInfo> {
  static void encode(Encoder& e, const milvus_storage::api::FooterBundleInfo& bundle) {
    avro::encode(e, bundle.path);
    avro::encode(e, bundle.file_size);
    avro::encode(e, bundle.min_path);
    avro::encode(e, bundle.max_path);
    avro::encode(e, bundle.format_version);
    avro::encode(e, bundle.encoding);
  }
  static void decode(Decoder& d, milvus_storage::api::FooterBundleInfo& bundle) {
    avro::decode(d, bundle.path);
    avro::decode(d, bundle.file_size);
    avro::decode(d, bundle.min_path);
    avro::decode(d, bundle.max_path);
    avro::decode(d, bundle.format_version);
    avro::decode(d, bundle.encoding);
  }
};

template <>
struct codec_traits<milvus_storage::api::ColumnGroup> {
  static void encode(Encoder& e, const milvus_storage::api::ColumnGroup& group) {
    avro::encode(e, group.columns);
    avro::encode(e, group.files);
    avro::encode(e, group.format);
    avro::encode(e, group.footer_bundles);
  }

  static void decode(Decoder& d, milvus_storage::api::ColumnGroup& group) {
    avro::decode(d, group.columns);
    avro::decode(d, group.files);
    avro::decode(d, group.format);
    avro::decode(d, group.footer_bundles);
  }
};

// Specialize codec_traits for std::shared_ptr<ColumnGroup> to enable automatic vector handling
template <>
struct codec_traits<std::shared_ptr<milvus_storage::api::ColumnGroup>> {
  static void encode(Encoder& e, const std::shared_ptr<milvus_storage::api::ColumnGroup>& group) {
    if (group) {
      avro::encode(e, *group);
    } else {
      // Encode empty fields for null group
      milvus_storage::api::ColumnGroup empty_group;
      avro::encode(e, empty_group);
    }
  }

  static void decode(Decoder& d, std::shared_ptr<milvus_storage::api::ColumnGroup>& group) {
    auto decoded_group = std::make_shared<milvus_storage::api::ColumnGroup>();
    avro::decode(d, *decoded_group);
    group = decoded_group;
  }
};

template <>
struct codec_traits<milvus_storage::api::DeltaLog> {
  static void encode(Encoder& e, const milvus_storage::api::DeltaLog& delta_log) {
    avro::encode(e, delta_log.path);
    auto type_int = static_cast<int32_t>(delta_log.type);
    avro::encode(e, type_int);
    avro::encode(e, delta_log.num_entries);
    avro::encode(e, delta_log.properties);
    avro::encode(e, delta_log.file_size);
    avro::encode(e, delta_log.memory_size);
  }

  static void decodeLegacyFields(Decoder& d, milvus_storage::api::DeltaLog& delta_log) {
    avro::decode(d, delta_log.path);
    int32_t type_int;
    avro::decode(d, type_int);
    delta_log.type = static_cast<milvus_storage::api::DeltaLogType>(type_int);
    avro::decode(d, delta_log.num_entries);
  }

  static void decode(Decoder& d, milvus_storage::api::DeltaLog& delta_log) {
    decodeLegacyFields(d, delta_log);
    // Avro resolves fields present in the writer schema before supplying defaults for missing sizes.
    avro::decode(d, delta_log.properties);
    avro::decode(d, delta_log.file_size);
    avro::decode(d, delta_log.memory_size);
  }
};

template <>
struct codec_traits<milvus_storage::api::Index> {
  static void encode(Encoder& e, const milvus_storage::api::Index& idx) {
    avro::encode(e, idx.column_name);
    avro::encode(e, idx.index_name);
    avro::encode(e, idx.index_type);
    avro::encode(e, idx.path);
    avro::encode(e, idx.field_id);
    avro::encode(e, idx.index_id);
    avro::encode(e, idx.build_id);
    avro::encode(e, idx.index_version);
    avro::encode(e, idx.num_rows);
    avro::encode(e, idx.serialized_size);
    avro::encode(e, idx.mem_size);
    avro::encode(e, idx.current_index_version);
    avro::encode(e, idx.current_scalar_index_version);
    avro::encode(e, idx.index_store_path_version);
    avro::encode(e, idx.index_file_keys);
    avro::encode(e, idx.properties);
  }

  static void decode(Decoder& d, milvus_storage::api::Index& idx) {
    avro::decode(d, idx.column_name);
    avro::decode(d, idx.index_name);
    avro::decode(d, idx.index_type);
    avro::decode(d, idx.path);
    avro::decode(d, idx.field_id);
    avro::decode(d, idx.index_id);
    avro::decode(d, idx.build_id);
    avro::decode(d, idx.index_version);
    avro::decode(d, idx.num_rows);
    avro::decode(d, idx.serialized_size);
    avro::decode(d, idx.mem_size);
    avro::decode(d, idx.current_index_version);
    avro::decode(d, idx.current_scalar_index_version);
    avro::decode(d, idx.index_store_path_version);
    avro::decode(d, idx.index_file_keys);
    avro::decode(d, idx.properties);
  }
};

template <>
struct codec_traits<milvus_storage::api::Statistics> {
  static void encode(Encoder& e, const milvus_storage::api::Statistics& stat) {
    avro::encode(e, stat.paths);
    avro::encode(e, stat.metadata);
    avro::encode(e, stat.file_size);
    avro::encode(e, stat.memory_size);
  }

  static void decode(Decoder& d, milvus_storage::api::Statistics& stat) {
    avro::decode(d, stat.paths);
    avro::decode(d, stat.metadata);
    avro::decode(d, stat.file_size);
    avro::decode(d, stat.memory_size);
  }
};

template <>
struct codec_traits<milvus_storage::api::LobFileInfo> {
  static void encode(Encoder& e, const milvus_storage::api::LobFileInfo& lob_file) {
    avro::encode(e, lob_file.path);
    avro::encode(e, lob_file.field_id);
    avro::encode(e, lob_file.total_rows);
    avro::encode(e, lob_file.valid_rows);
    avro::encode(e, lob_file.file_size_bytes);
    avro::encode(e, lob_file.total_bytes);
    avro::encode(e, lob_file.properties);
  }

  static void decode(Decoder& d, milvus_storage::api::LobFileInfo& lob_file) {
    decodeLegacy(d, lob_file);
    avro::decode(d, lob_file.total_bytes);
    avro::decode(d, lob_file.properties);
  }

  static void decodeLegacy(Decoder& d, milvus_storage::api::LobFileInfo& lob_file) {
    avro::decode(d, lob_file.path);
    avro::decode(d, lob_file.field_id);
    avro::decode(d, lob_file.total_rows);
    avro::decode(d, lob_file.valid_rows);
    avro::decode(d, lob_file.file_size_bytes);
  }
};

template <>
struct codec_traits<milvus_storage::api::VoeGroup> {
  static void encode(Encoder& e, const milvus_storage::api::VoeGroup& group) {
    avro::encode(e, group.group_id);
    avro::encode(e, group.fields);
    avro::encode(e, group.files);
    avro::encode(e, group.properties);
    avro::encode(e, group.file_size);
  }

  static void decode(Decoder& d, milvus_storage::api::VoeGroup& group) {
    avro::decode(d, group.group_id);
    avro::decode(d, group.fields);
    avro::decode(d, group.files);
    avro::decode(d, group.properties);
    avro::decode(d, group.file_size);
  }
};

template <>
struct codec_traits<milvus_storage::api::Manifest> {
  static void encode(Encoder& e, const milvus_storage::api::Manifest& m) {
    avro::encode(e, m.columnGroups());
    avro::encode(e, m.deltaLogs());
    avro::encode(e, m.stats());
    avro::encode(e, m.indexes());
    avro::encode(e, m.lobFiles());
    avro::encode(e, m.voeGroups());
    avro::encode(e, m.summary().file_size);
    avro::encode(e, m.summary().memory_size);
    e.encodeInt(static_cast<int32_t>(m.summary().file_size_missing_mask));
    e.encodeInt(static_cast<int32_t>(m.summary().memory_size_missing_mask));
  }

  static void decode(Decoder& d, milvus_storage::api::Manifest& m) {
    avro::decode(d, m.columnGroups());
    avro::decode(d, m.deltaLogs());
    avro::decode(d, m.stats());
    avro::decode(d, m.indexes());
    avro::decode(d, m.lobFiles());
    avro::decode(d, m.voeGroups());
    avro::decode(d, m.summary().file_size);
    avro::decode(d, m.summary().memory_size);
    m.summary().file_size_missing_mask = static_cast<uint32_t>(d.decodeInt());
    m.summary().memory_size_missing_mask = static_cast<uint32_t>(d.decodeInt());
  }
};

}  // namespace avro

namespace milvus_storage::api {

// Legacy manifest format magic number (used for detecting old format)
constexpr int32_t MANIFEST_MAGIC = 0x4D494C56;  // "MILV" in ASCII

// Avro schema describing the Manifest record structure.
// Field order must match codec_traits<Manifest> encode/decode order.
static const char* const MANIFEST_SCHEMA_JSON = R"({
  "type": "record",
  "name": "Manifest",
  "namespace": "milvus_storage",
  "fields": [
    {"name": "column_groups", "type": {"type": "array", "items": {
      "type": "record", "name": "ColumnGroup", "fields": [
        {"name": "columns", "type": {"type": "array", "items": "string"}},
        {"name": "files", "type": {"type": "array", "items": {
          "type": "record", "name": "ColumnGroupFile", "fields": [
            {"name": "path", "type": "string"},
            {"name": "start_index", "type": "long", "default": 0},
            {"name": "end_index", "type": "long", "default": 0},
            {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}}
          ]
        }}},
        {"name": "format", "type": "string"},
        {"name": "footer_bundles", "type": {"type": "array", "items": {
          "type": "record", "name": "FooterBundleInfo", "fields": [
            {"name": "path", "type": "string"},
            {"name": "file_size", "type": "long", "default": 0},
            {"name": "min_path", "type": "string", "default": ""},
            {"name": "max_path", "type": "string", "default": ""},
            {"name": "format_version", "type": "string", "default": ""},
            {"name": "encoding", "type": "string", "default": ""}
          ]
        }}, "default": []}
      ]
    }}},
    {"name": "delta_logs", "type": {"type": "array", "items": {
      "type": "record", "name": "DeltaLog", "fields": [
        {"name": "path", "type": "string"},
        {"name": "type", "type": "int"},
        {"name": "num_entries", "type": "long"},
        {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}},
        {"name": "file_size", "type": "long", "default": 0},
        {"name": "memory_size", "type": "long", "default": 0}
      ]
    }}},
    {"name": "stats", "type": {"type": "map", "values": {
      "type": "record", "name": "Statistics", "fields": [
        {"name": "paths", "type": {"type": "array", "items": "string"}},
        {"name": "metadata", "type": {"type": "map", "values": "string"}, "default": {}},
        {"name": "file_size", "type": "long", "default": 0},
        {"name": "memory_size", "type": "long", "default": 0}
      ]
    }}, "default": {}},
    {"name": "indexes", "type": {"type": "array", "items": {
      "type": "record", "name": "Index", "fields": [
        {"name": "column_name", "type": "string"},
        {"name": "index_name", "type": "string", "default": ""},
        {"name": "index_type", "type": "string"},
        {"name": "path", "type": "string"},
        {"name": "field_id", "type": "long", "default": 0},
        {"name": "index_id", "type": "long", "default": 0},
        {"name": "build_id", "type": "long", "default": 0},
        {"name": "index_version", "type": "long", "default": 0},
        {"name": "num_rows", "type": "long", "default": 0},
        {"name": "serialized_size", "type": "long", "default": 0},
        {"name": "mem_size", "type": "long", "default": 0},
        {"name": "current_index_version", "type": "int", "default": 0},
        {"name": "current_scalar_index_version", "type": "int", "default": 0},
        {"name": "index_store_path_version", "type": "int", "default": 0},
        {"name": "index_file_keys", "type": {"type": "array", "items": "string"}, "default": []},
        {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}}
      ]
    }}, "default": []},
    {"name": "lob_files", "type": {"type": "array", "items": {
      "type": "record", "name": "LobFileInfo", "fields": [
        {"name": "path", "type": "string"},
        {"name": "field_id", "type": "long"},
        {"name": "total_rows", "type": "long"},
        {"name": "valid_rows", "type": "long"},
        {"name": "file_size_bytes", "type": "long"},
        {"name": "total_bytes", "type": "long", "default": 0},
        {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}}
      ]
    }}, "default": []},
    {"name": "voe_group", "type": {"type": "array", "items": {
      "type": "record", "name": "VoeGroup", "fields": [
        {"name": "group_id", "type": "long"},
        {"name": "fields", "type": {"type": "array", "items": "long"}},
        {"name": "files", "type": {"type": "array", "items": "string"}},
        {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}},
        {"name": "file_size", "type": "long", "default": 0}
      ]
    }}, "default": []},
    {"name": "summary", "type": {
      "type": "record", "name": "ManifestSummary", "fields": [
        {"name": "file_size", "type": "long"},
        {"name": "memory_size", "type": "long"},
        {"name": "file_size_missing_mask", "type": "int"},
        {"name": "memory_size_missing_mask", "type": "int"}
      ]
    }, "default": {"file_size": 0, "memory_size": 0, "file_size_missing_mask": 0, "memory_size_missing_mask": 0}}
  ]
})";

static const avro::ValidSchema& getManifestSchema() {
  static const avro::ValidSchema schema = avro::compileJsonSchemaFromString(MANIFEST_SCHEMA_JSON);
  return schema;
}

static inline std::string ToRelative(const std::string& path,
                                     const std::optional<std::string>& base_path,
                                     const std::string& dir_path) {
  if (!base_path.has_value()) {
    return path;
  }

  std::filesystem::path full_dir_path(base_path.value());
  full_dir_path /= dir_path;
  std::string dir_path_str = full_dir_path.lexically_normal().string();

  if (path.size() >= dir_path_str.size() && path.substr(0, dir_path_str.size()) == dir_path_str) {
    return path.substr(dir_path_str.size());
  }

  // external table keep the absolute path
  return path;
}

static inline std::string ToAbsolute(const std::string& path,
                                     const std::optional<std::string>& base_path,
                                     const std::string& dir_path) {
  if (!base_path.has_value()) {
    return path;
  }

  auto uri_result = milvus_storage::StorageUri::Parse(path);
  if (uri_result.ok() && !uri_result.ValueOrDie().scheme.empty()) {
    return path;
  }

  std::filesystem::path p(path);
  if (p.is_relative()) {
    std::filesystem::path full_dir_path(base_path.value());
    full_dir_path /= dir_path;
    full_dir_path /= path;
    return full_dir_path.lexically_normal().string();
  }

  return path;
}

Manifest::Manifest(ColumnGroups column_groups,
                   const std::vector<DeltaLog>& delta_logs,
                   const std::map<std::string, Statistics>& stats,
                   const std::vector<Index>& indexes,
                   const std::vector<LobFileInfo>& lob_files,
                   uint32_t version)
    : version_(version),
      column_groups_(std::move(column_groups)),
      delta_logs_(delta_logs),
      stats_(stats),
      indexes_(indexes),
      lob_files_(lob_files) {}

Manifest::Manifest(const Manifest& other)
    : version_(other.version_),
      column_groups_(copy_column_groups(other.column_groups_)),
      delta_logs_(other.delta_logs_),
      stats_(other.stats_),
      indexes_(other.indexes_),
      lob_files_(other.lob_files_),
      voe_groups_(other.voe_groups_),
      summary_(other.summary_) {}

Manifest& Manifest::operator=(const Manifest& other) {
  if (this != &other) {
    *this = Manifest(other);
  }
  return *this;
}

arrow::Status DeltaLog::ValidateSizes() const {
  if (file_size < 0 || memory_size < 0) {
    return arrow::Status::Invalid("Delta log sizes must be nonnegative for ", path, ", file_size=", file_size,
                                  ", memory_size=", memory_size);
  }
  return arrow::Status::OK();
}

arrow::Status Statistics::ValidateSizes(std::string_view key) const {
  if (file_size < 0 || memory_size < 0) {
    return arrow::Status::Invalid("Stat sizes must be nonnegative for ", key, ", file_size=", file_size,
                                  ", memory_size=", memory_size);
  }
  return arrow::Status::OK();
}

arrow::Result<ManifestSummary> Manifest::ComputeSummary() const {
  // Physical files are deduplicated by exact path. When reusing
  // files across transactions, pass the full paths returned by ReadFrom().
  // WriteTo() converts paths to relative form only after we compute the summary.
  ManifestSummary total;
  ARROW_RETURN_NOT_OK(AccumulateColumnGroups(total));
  ARROW_RETURN_NOT_OK(AccumulateDeltaLogs(total));
  ARROW_RETURN_NOT_OK(AccumulateStatistics(total));
  ARROW_RETURN_NOT_OK(AccumulateIndexes(total));
  ARROW_RETURN_NOT_OK(AccumulateLobFiles(total));
  ARROW_RETURN_NOT_OK(AccumulateVoeGroups(total));
  return total;
}

// Typed sizes use zero for unknown. Column properties track presence separately.
static arrow::Status AddSizes(ManifestSummary& total,
                              int64_t file_size,
                              int64_t memory_size,
                              uint32_t missing_on_zero = 0) {
  if (file_size < 0 || memory_size < 0) {
    return arrow::Status::Invalid("Negative size in manifest: file_size=", file_size, ", memory_size=", memory_size);
  }
  constexpr auto max = std::numeric_limits<int64_t>::max();
  if (file_size > max - total.file_size || memory_size > max - total.memory_size) {
    return arrow::Status::Invalid("Manifest summary size overflow");
  }
  total.file_size += file_size;
  total.memory_size += memory_size;
  if (file_size == 0) {
    total.file_size_missing_mask |= missing_on_zero;
  }
  if (memory_size == 0) {
    total.memory_size_missing_mask |= missing_on_zero;
  }
  return arrow::Status::OK();
}

static arrow::Status MergeSize(int64_t& known, int64_t size, std::string_view path, const char* metric) {
  if (size < 0) {
    return arrow::Status::Invalid("Negative ", metric, " for ", path, ": ", size);
  }
  if (size != 0) {
    if (known != 0 && known != size) {
      return arrow::Status::Invalid("Conflicting ", metric, " for ", path, ": ", known, " and ", size);
    }
    known = size;
  }
  return arrow::Status::OK();
}

struct ColumnReference {
  const ColumnGroup& group;
  const ColumnGroupFile& file;
};

static arrow::Status AddColumnSizes(ManifestSummary& total, const std::vector<ColumnReference>& refs) {
  bool has_active_columns = false;
  bool has_column_sizes = false;
  std::unordered_map<std::string_view, std::optional<int64_t>> columns;
  for (const auto& ref : refs) {
    const auto& file = ref.file;
    has_active_columns |= !ref.group.columns.empty();
    const auto it = file.properties.find(kPropertyColumnUncompressedSizes);
    if (it == file.properties.end()) {
      continue;
    }
    const auto sizes = nlohmann::json::parse(it->second, nullptr, false);
    if (!sizes.is_object()) {
      return arrow::Status::Invalid("Invalid column_uncompressed_sizes for ", file.path);
    }
    // Only build the active column set when some reference supplies sizes for this file.
    if (!has_column_sizes) {
      for (const auto& source : refs) {
        for (const auto& column : source.group.columns) {
          columns.try_emplace(column);
        }
      }
      has_column_sizes = true;
    }
    // A file's metadata can describe columns owned by other groups, or already dropped.
    for (const auto& [column, size] : sizes.items()) {
      const auto active = columns.find(column);
      if (active == columns.end()) {
        continue;
      }
      if (!size.is_number_unsigned() || size.get<uint64_t>() > std::numeric_limits<int64_t>::max()) {
        return arrow::Status::Invalid("Invalid uncompressed size for column ", column, " in ", file.path);
      }
      const auto bytes = size.get<int64_t>();
      if (active->second && *active->second != bytes) {
        return arrow::Status::Invalid("Conflicting uncompressed sizes for column ", column, " in ", file.path);
      }
      active->second = bytes;
    }
  }
  if (!has_column_sizes && has_active_columns) {
    total.memory_size_missing_mask |= COLUMN_GROUP;
  }
  for (const auto& [column, size] : columns) {
    if (!size) {
      total.memory_size_missing_mask |= COLUMN_GROUP;
    } else {
      ARROW_RETURN_NOT_OK(AddSizes(total, 0, *size));
    }
  }
  return arrow::Status::OK();
}

arrow::Status Manifest::AccumulateColumnGroups(ManifestSummary& total) const {
  // Group references first so only one file's active column sizes are held at a time.
  struct DataFile {
    int64_t file_size = 0;
    std::vector<ColumnReference> refs;
  };
  // Own decoded paths and any unescaped payloads that cannot borrow manifest storage.
  std::unordered_set<std::string> split_strings;
  std::unordered_map<std::string_view, DataFile> data_files;

  // Paimon DataSplits share the table path. Key by that path and the exact
  // metadata bytes so repeated row ranges can reuse a single decode.
  using SplitKey = std::pair<std::string_view, std::string_view>;
  std::unordered_map<SplitKey, std::vector<ColumnReference>, boost::hash<SplitKey>> splits;

  // Return true for both new and previously seen splits so the caller never
  // counts the table path itself as a data file.
  const auto try_merge_split = [&](const ColumnGroup& group, const ColumnGroupFile& file) -> arrow::Result<bool> {
    if (group.format != LOON_FORMAT_PAIMON_TABLE) {
      return false;
    }
    const auto metadata = file.properties.find(kPropertyMetadata);
    if (metadata == file.properties.end()) {
      return false;
    }
    const SplitKey key{file.path, metadata->second};
    if (auto it = splits.find(key); it != splits.end()) {
      it->second.push_back({group, file});
      return true;
    }
    ARROW_ASSIGN_OR_RAISE(auto files, paimon::SplitFileSizes(file.path, metadata->second));
    if (files.empty()) {
      return false;  // Direct file.
    }
    splits[key].push_back({group, file});
    // Different snapshots and direct reads can reference the same physical
    // file. Merge by path here and count its bytes once in the final pass.
    for (auto& [path, size] : files) {
      const auto& physical_path = *split_strings.emplace(std::move(path)).first;
      ARROW_RETURN_NOT_OK(MergeSize(data_files[physical_path].file_size, size, physical_path, kPropertyFileSize));
    }
    return true;
  };

  bool has_split_column_sizes = false;
  for (const auto& group : column_groups_) {
    if (!group) {
      continue;
    }
    for (const auto& file : group->files) {
      int64_t size = 0;
      if (const auto it = file.properties.find(kPropertyFileSize); it != file.properties.end()) {
        const auto [ok, bytes] = convert::convertFunc<int64_t>(it->second);
        if (!ok || bytes < 0) {
          return arrow::Status::Invalid("Invalid file_size for ", file.path, ": ", it->second);
        }
        size = bytes;
      }
      ARROW_ASSIGN_OR_RAISE(const bool is_split, try_merge_split(*group, file));
      if (is_split) {
        // Validate every reference, but only the descriptor supplies physical bytes.
        has_split_column_sizes |= file.properties.contains(kPropertyColumnUncompressedSizes);
        continue;
      }
      auto& data_file = data_files[file.path];
      ARROW_RETURN_NOT_OK(MergeSize(data_file.file_size, size, file.path, kPropertyFileSize));
      data_file.refs.push_back({*group, file});
    }
  }

  for (const auto& [path, data_file] : data_files) {
    if (data_file.file_size == 0) {
      total.file_size_missing_mask |= COLUMN_GROUP;
    }
    ARROW_RETURN_NOT_OK(AddSizes(total, data_file.file_size, 0));
    ARROW_RETURN_NOT_OK(AddColumnSizes(total, data_file.refs));
  }

  // Column sizes describe a logical split, not each of its physical files.
  // Only normalize JSON envelopes if the caller supplied column sizes.
  if (has_split_column_sizes && splits.size() > 1) {
    decltype(splits) split_columns;
    for (auto& [key, refs] : splits) {
      auto metadata = nlohmann::json::parse(key.second, nullptr, false);
      const auto payload = metadata.find("payload");
      if (payload == metadata.end() || !payload->is_string()) {
        return arrow::Status::Invalid("Invalid Paimon split payload for ", key.first);
      }
      // The base64 payload normally occurs verbatim in the original descriptor.
      auto& encoded = payload->get_ref<std::string&>();
      const auto pos = key.second.find(encoded);
      const std::string_view id = pos != std::string_view::npos ? key.second.substr(pos, encoded.size())
                                                                : *split_strings.emplace(std::move(encoded)).first;
      const auto [it, inserted] = split_columns.try_emplace(SplitKey{key.first, id}, std::move(refs));
      if (!inserted) {
        for (const auto& ref : refs) {
          it->second.push_back(ref);
        }
      }
    }
    splits.swap(split_columns);
  }
  for (const auto& [key, refs] : splits) {
    ARROW_RETURN_NOT_OK(AddColumnSizes(total, refs));
  }
  return arrow::Status::OK();
}

arrow::Status Manifest::AccumulateDeltaLogs(ManifestSummary& total) const {
  for (const auto& delta : delta_logs_) {
    ARROW_RETURN_NOT_OK(delta.ValidateSizes());
    if (delta.num_entries == 0 && delta.file_size == 0 && delta.memory_size == 0) {
      continue;  // Zero-entry marker.
    }
    ARROW_RETURN_NOT_OK(AddSizes(total, delta.file_size, delta.memory_size, DELTA_LOG));
  }
  return arrow::Status::OK();
}

arrow::Status Manifest::AccumulateStatistics(ManifestSummary& total) const {
  for (const auto& [key, stat] : stats_) {
    ARROW_RETURN_NOT_OK(stat.ValidateSizes(key));
    ARROW_RETURN_NOT_OK(AddSizes(total, stat.file_size, stat.memory_size, stat.paths.empty() ? 0U : STATS));
  }
  return arrow::Status::OK();
}

arrow::Status Manifest::AccumulateIndexes(ManifestSummary& total) const {
  for (const auto& index : indexes_) {
    ARROW_RETURN_NOT_OK(AddSizes(total, index.serialized_size, index.mem_size, INDEX));
  }
  return arrow::Status::OK();
}

arrow::Status Manifest::AccumulateLobFiles(ManifestSummary& total) const {
  std::unordered_map<std::string_view, std::pair<int64_t, int64_t>> lob_sizes;
  for (const auto& lob : lob_files_) {
    auto& [file_size, memory_size] = lob_sizes[lob.path];
    ARROW_RETURN_NOT_OK(MergeSize(file_size, lob.file_size_bytes, lob.path, "LOB file_size_bytes"));
    ARROW_RETURN_NOT_OK(MergeSize(memory_size, lob.total_bytes, lob.path, "LOB total_bytes"));
  }
  for (const auto& [path, sizes] : lob_sizes) {
    ARROW_RETURN_NOT_OK(AddSizes(total, sizes.first, sizes.second, LOB));
  }
  return arrow::Status::OK();
}

arrow::Status Manifest::AccumulateVoeGroups(ManifestSummary& total) const {
  for (const auto& group : voe_groups_) {
    if (!group.fields.empty()) {
      // VOE groups contribute only to stored bytes and the file size mask.
      if (group.file_size == 0) {
        total.file_size_missing_mask |= VOE;
      }
      ARROW_RETURN_NOT_OK(AddSizes(total, group.file_size, 0));
    }
  }
  return arrow::Status::OK();
}

static arrow::Status CheckManifestMetadata(const Manifest& manifest) {
  // Reject negative sizes on both read and write, since backup and restore bypass the transaction API.
  // Zero means unknown and is the default for older manifests that omit these fields.
  for (const auto& delta : manifest.deltaLogs()) {
    ARROW_RETURN_NOT_OK(delta.ValidateSizes());
  }
  for (const auto& [key, stat] : manifest.stats()) {
    ARROW_RETURN_NOT_OK(stat.ValidateSizes(key));
  }
  const auto& summary = manifest.summary();
  if (summary.file_size < 0 || summary.memory_size < 0) {
    return arrow::Status::Invalid("Manifest summary sizes must be nonnegative");
  }
  // Avro stores the unsigned masks as nonnegative signed ints.
  constexpr uint32_t max_avro_int = std::numeric_limits<int32_t>::max();
  if (summary.file_size_missing_mask > max_avro_int || summary.memory_size_missing_mask > max_avro_int) {
    return arrow::Status::Invalid("Manifest summary masks must be nonnegative");
  }

  // The raw backup codec also reads and writes these names without path conversion.
  const auto& groups = manifest.voeGroups();
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto& group = groups[i];
    if (group.group_id != static_cast<int64_t>(i) || group.fields.empty() != group.files.empty()) {
      return arrow::Status::Invalid("Invalid VOE group directory");
    }
    if (group.file_size < 0 || (group.fields.empty() && group.file_size != 0)) {
      return arrow::Status::Invalid("Invalid file_size for VOE group ", group.group_id);
    }
    for (const auto& file : group.files) {
      if (file.empty() || file == "." || file == ".." || file.find_first_of("/:") != std::string::npos ||
          file.find('\\') != std::string::npos || file.find('\0') != std::string::npos) {
        return arrow::Status::Invalid("VOE file must be a filename within the segment's _voe directory");
      }
    }
  }
  return arrow::Status::OK();
}

arrow::Status Manifest::serialize(std::ostream& output_stream) const {
  try {
    ARROW_RETURN_NOT_OK(CheckManifestMetadata(*this));
    auto avro_output = avro::ostreamOutputStream(output_stream);
    avro::DataFileWriter<Manifest> writer(std::move(avro_output), getManifestSchema());
    writer.write(*this);
    writer.close();

    return arrow::Status::OK();
  } catch (const avro::Exception& e) {
    return arrow::Status::Invalid(fmt::format("Failed to serialize Manifest: {}", e.what()));  // NOLINT
  } catch (const std::exception& e) {
    return arrow::Status::Invalid(
        fmt::format("Failed to serialize Manifest (std::exception): {}", e.what()));  // NOLINT
  } catch (...) {
    return arrow::Status::Invalid("Failed to serialize Manifest: unknown error");
  }
}

arrow::Status Manifest::deserialize(std::istream& input_stream) {
  auto error = [this](const std::string& msg) {
    column_groups_.clear();
    delta_logs_.clear();
    stats_.clear();
    indexes_.clear();
    lob_files_.clear();
    voe_groups_.clear();
    summary_ = {};
    return arrow::Status::Invalid(msg);
  };

  try {
    // Peek first 4 bytes to detect format
    char header[4] = {};
    input_stream.read(header, 4);
    if (!input_stream || input_stream.gcount() < 4) {
      return error("Cannot deserialize Manifest: stream is empty or too short");
    }
    input_stream.clear();
    input_stream.seekg(0);

    bool has_summary = false;
    if (std::memcmp(header, "Obj\x01", 4) == 0) {
      // Standard Avro OCF format - schema resolution is automatic
      auto avro_input = avro::istreamInputStream(input_stream);
      avro::DataFileReader<Manifest> reader(std::move(avro_input), getManifestSchema());
      size_t summary_index;
      has_summary = reader.dataSchema().root()->nameIndex("summary", summary_index);
      if (!reader.read(*this)) {
        return error("Failed to deserialize Manifest: no record in Avro file");
      }
      const auto status = CheckManifestMetadata(*this);
      if (!status.ok()) {
        return error(status.message());
      }
      version_ = MANIFEST_VERSION;
    } else {
      voe_groups_.clear();
      deserializeLegacy(input_stream);
    }

    // Only manifests written before v10 need their summary derived from the entries.
    if (!has_summary) {
      const auto status = ComputeSummary().Value(&summary_);
      if (!status.ok()) {
        return error(status.message());
      }
    }
    return arrow::Status::OK();
  } catch (const avro::Exception& e) {
    return error(fmt::format("Failed to deserialize Manifest: {}", e.what()));  // NOLINT
  } catch (const std::exception& e) {
    return error(fmt::format("Failed to deserialize Manifest: {}", e.what()));  // NOLINT
  } catch (...) {
    return error("Failed to deserialize Manifest: unknown error (possibly invalid or empty stream)");
  }
}

void Manifest::deserializeLegacy(std::istream& input_stream) {
  auto avro_input = avro::istreamInputStream(input_stream);
  auto decoder = avro::binaryDecoder();
  decoder->init(*avro_input);

  int32_t magic = 0;
  avro::decode(*decoder, magic);
  if (magic != MANIFEST_MAGIC) {
    throw avro::Exception("Invalid MILV magic number");
  }

  int32_t version = 0;
  avro::decode(*decoder, version);
  version_ = version;

  // Manually decode column groups for legacy format.
  // Legacy ColumnGroupFile does not contain file_size/footer_size fields,
  // so we cannot use codec_traits<ColumnGroupFile> which expects those fields.
  column_groups_.clear();
  for (size_t n = decoder->arrayStart(); n != 0; n = decoder->arrayNext()) {
    for (size_t i = 0; i < n; ++i) {
      auto cg = std::make_shared<ColumnGroup>();
      avro::decode(*decoder, cg->columns);
      // Decode files from legacy format (had metadata bytes, no file_size/footer_size)
      cg->files.clear();
      for (size_t fn = decoder->arrayStart(); fn != 0; fn = decoder->arrayNext()) {
        for (size_t fi = 0; fi < fn; ++fi) {
          ColumnGroupFile file;
          avro::decode(*decoder, file.path);
          avro::decode(*decoder, file.start_index);
          avro::decode(*decoder, file.end_index);
          std::vector<uint8_t> unused_bytes;
          avro::decode(*decoder, unused_bytes);  // legacy metadata field, skipped
          cg->files.push_back(std::move(file));
        }
      }
      avro::decode(*decoder, cg->format);
      column_groups_.push_back(std::move(cg));
    }
  }
  // The raw MILV format predates delta file sizes and has no writer schema.
  delta_logs_.clear();
  for (size_t n = decoder->arrayStart(); n != 0; n = decoder->arrayNext()) {
    for (size_t i = 0; i < n; ++i) {
      avro::codec_traits<DeltaLog>::decodeLegacyFields(*decoder, delta_logs_.emplace_back());
    }
  }

  if (version >= 3) {
    // Raw MILV statistics contain paths and metadata but no size fields.
    stats_.clear();
    for (size_t n = decoder->mapStart(); n != 0; n = decoder->mapNext()) {
      for (size_t i = 0; i < n; ++i) {
        auto& stat = stats_[decoder->decodeString()];
        avro::decode(*decoder, stat.paths);
        avro::decode(*decoder, stat.metadata);
      }
    }
  } else {
    std::map<std::string, std::vector<std::string>> legacy_stats;
    avro::decode(*decoder, legacy_stats);
    stats_.clear();
    for (auto& [key, files] : legacy_stats) {
      Statistics stat;
      stat.paths = std::move(files);
      stats_[key] = std::move(stat);
    }
  }

  if (version >= 6) {
    // Index metadata was added to the raw MILV format in version 6. Earlier
    // versions did not publish or consume the index section.
    avro::decode(*decoder, indexes_);
  } else {
    indexes_.clear();
  }

  lob_files_.clear();
  if (version >= 5) {
    // Raw MILV files use the original five-field LOB record without a schema.
    for (size_t n = decoder->arrayStart(); n != 0; n = decoder->arrayNext()) {
      for (size_t i = 0; i < n; ++i) {
        avro::codec_traits<LobFileInfo>::decodeLegacy(*decoder, lob_files_.emplace_back());
      }
    }
  }
}

std::shared_ptr<ColumnGroup> Manifest::getColumnGroup(const std::string& column_name) const {
  for (const auto& cg : column_groups_) {
    for (const auto& col : cg->columns) {
      if (col == column_name) {
        return cg;
      }
    }
  }
  return nullptr;
}

const Index* Manifest::getIndex(const std::string& column_name, const std::string& index_type) const {
  for (const auto& idx : indexes_) {
    if (idx.column_name == column_name && idx.index_type == index_type) {
      return &idx;
    }
  }
  return nullptr;
}

static void normalize_footer_bundles(std::vector<FooterBundleInfo>& bundles,
                                     const std::string& base_path,
                                     decltype(ToAbsolute) convert) {
  std::erase_if(bundles, [](const auto& b) {
    return b.path.empty() || b.file_size <= 0 || b.min_path.empty() || b.max_path.empty() || b.min_path > b.max_path;
  });
  for (auto& bundle : bundles) {
    bundle.path = convert(bundle.path, base_path, kMetadataPath);
  }
  std::ranges::stable_sort(bundles, {}, &FooterBundleInfo::min_path);
}

Manifest Manifest::toRelativePaths(const std::string& base_path) const {
  Manifest copy_manifest(*this);

  for (auto& column_group : copy_manifest.column_groups_) {
    normalize_footer_bundles(column_group->footer_bundles, base_path, ToRelative);
    for (auto& file : column_group->files) {
      file.path = ToRelative(file.path, std::optional<std::string>(base_path), milvus_storage::kDataPath);
    }
  }

  // normalize delta log paths (convert absolute to relative)
  for (auto& delta_log : copy_manifest.delta_logs_) {
    delta_log.path = ToRelative(delta_log.path, std::optional<std::string>(base_path), milvus_storage::kDeltaPath);
  }

  // normalize stats paths (convert absolute to relative)
  for (auto& [key, stat] : copy_manifest.stats_) {
    for (auto& path : stat.paths) {
      path = ToRelative(path, std::optional<std::string>(base_path), milvus_storage::kStatsPath);
    }
  }

  // normalize index paths (convert absolute to relative)
  for (auto& idx : copy_manifest.indexes_) {
    idx.path = ToRelative(idx.path, std::optional<std::string>(base_path), milvus_storage::kIndexPath);
  }

  // normalize LOB file paths (convert absolute to relative)
  // LOB files live at partition level ({partition}/lobs/{field_id}/_data/), use kLobPath to resolve
  for (auto& lob_file : copy_manifest.lob_files_) {
    lob_file.path = ToRelative(lob_file.path, std::optional<std::string>(base_path), milvus_storage::kLobPath);
  }

  for (auto& group : copy_manifest.voe_groups_) {
    for (auto& path : group.files) {
      path = ToRelative(path, base_path, milvus_storage::kVoePath);
    }
  }
  return copy_manifest;
}

void Manifest::ToAbsolutePaths(const std::string& base_path) {
  for (auto& column_group : column_groups_) {
    normalize_footer_bundles(column_group->footer_bundles, base_path, ToAbsolute);
    for (auto& file : column_group->files) {
      file.path = ToAbsolute(file.path, std::optional<std::string>(base_path), milvus_storage::kDataPath);
    }
  }

  // denormalize delta log paths (convert relative to absolute)
  for (auto& delta_log : delta_logs_) {
    delta_log.path = ToAbsolute(delta_log.path, std::optional<std::string>(base_path), milvus_storage::kDeltaPath);
  }

  // denormalize stats paths (convert relative to absolute)
  for (auto& [key, stat] : stats_) {
    for (auto& path : stat.paths) {
      path = ToAbsolute(path, std::optional<std::string>(base_path), milvus_storage::kStatsPath);
    }
  }

  // denormalize index paths (convert relative to absolute)
  for (auto& idx : indexes_) {
    idx.path = ToAbsolute(idx.path, std::optional<std::string>(base_path), milvus_storage::kIndexPath);
  }

  // denormalize LOB file paths (convert relative to absolute)
  for (auto& lob_file : lob_files_) {
    lob_file.path = ToAbsolute(lob_file.path, std::optional<std::string>(base_path), milvus_storage::kLobPath);
  }
  for (auto& group : voe_groups_) {
    for (auto& path : group.files) {
      path = ToAbsolute(path, base_path, milvus_storage::kVoePath);
    }
  }
}

// Manifest files are small (~KB) and immutable once written, so caching
// up to 1024 entries keeps hot-path reads fast without significant memory.
static constexpr size_t kManifestCacheCapacity = 1024;

// Static cache accessor
LRUCache<std::string, std::shared_ptr<Manifest>>& Manifest::getCache() {
  static milvus_storage::LRUCache<std::string, std::shared_ptr<Manifest>> cache(kManifestCacheCapacity);
  return cache;
}

void Manifest::CleanCache() { getCache().clean(); }

// Build a globally unique cache key from the filesystem's root path and the file path.
// All our filesystems are SubTreeFileSystem (via FileSystemProxy), so base_path() gives
// the root (local absolute path, or S3 bucket name, etc.).
static std::string MakeCacheKey(const milvus_storage::ArrowFileSystemPtr& fs, const std::string& path) {
  auto* subtree = dynamic_cast<arrow::fs::SubTreeFileSystem*>(fs.get());
  if (subtree) {
    return subtree->base_path() + "/" + path;
  }
  // Fallback for non-SubTreeFileSystem (shouldn't happen in practice)
  return fs->type_name() + "://" + path;
}

arrow::Result<std::shared_ptr<Manifest>> Manifest::ReadFrom(const milvus_storage::ArrowFileSystemPtr& fs,
                                                            const std::string& path,
                                                            const int64_t manifest_size) {
  std::string cache_key = MakeCacheKey(fs, path);

  auto& cache = getCache();
  auto cached = cache.get(cache_key);
  if (cached.has_value()) {
    return std::move(cached.value());
  }

  // Read file into string (single allocation, avro needs std::istream)
  std::shared_ptr<arrow::io::RandomAccessFile> input_file;
  int64_t file_size = manifest_size;
  if (manifest_size > 0) {
    // Pass the known size through to the filesystem so opening an immutable manifest needs no HEAD.
    arrow::fs::FileInfo info(path, arrow::fs::FileType::File);
    info.set_size(manifest_size);
    ARROW_ASSIGN_OR_RAISE(input_file, fs->OpenInputFile(info));
  } else {
    // Fallback to filesystem query for size if not provided
    ARROW_ASSIGN_OR_RAISE(input_file, fs->OpenInputFile(path));
    ARROW_ASSIGN_OR_RAISE(file_size, input_file->GetSize());
  }
  std::string data(file_size, '\0');
  ARROW_ASSIGN_OR_RAISE(auto bytes_read, input_file->Read(file_size, data.data()));
  if (bytes_read != file_size) {
    return arrow::Status::IOError(
        fmt::format("Failed to read the complete file, expected size={}, actual size={}", file_size, bytes_read));
  }
  ARROW_RETURN_NOT_OK(input_file->Close());
  std::istringstream in(data);

  auto manifest = std::make_shared<Manifest>();
  ARROW_RETURN_NOT_OK(manifest->deserialize(in));

  std::string base_path = milvus_storage::base_path_for_manifest(path);
  manifest->ToAbsolutePaths(base_path);

  cache.put(cache_key, manifest);
  return manifest;
}

static bool IsConditionalWriteConflict(const arrow::Status& status) {
  if (!status.IsIOError()) {
    return false;
  }
  auto detail = milvus_storage::ExtendStatusDetail::UnwrapStatus(status);
  if (!detail) {
    return false;
  }
  return detail->code() == milvus_storage::ExtendStatusCode::AwsErrorPreConditionFailed ||
         detail->code() == milvus_storage::ExtendStatusCode::AwsErrorConflict;
}

arrow::Status Manifest::WriteTo(const milvus_storage::ArrowFileSystemPtr& fs,
                                const std::string& path,
                                const Manifest& manifest,
                                int64_t* out_manifest_size) {
  std::string base_path = milvus_storage::base_path_for_manifest(path);

  // Convert to relative paths and serialize
  Manifest relative_manifest = manifest.toRelativePaths(base_path);
  std::ostringstream oss;
  ARROW_RETURN_NOT_OK(relative_manifest.serialize(oss));
  std::string data = oss.str();

  // Local filesystem needs parent directory created upfront
  if (milvus_storage::IsLocalFileSystem(fs)) {
    auto [parent, _] = milvus_storage::GetAbstractPathParent(path);
    if (!parent.empty()) {
      ARROW_RETURN_NOT_OK(fs->CreateDir(parent));
    }
  }

  // Try conditional write first if filesystem supports it
  auto conditional_fs = std::dynamic_pointer_cast<milvus_storage::UploadConditional>(fs);
  if (conditional_fs) {
    auto res = conditional_fs->OpenConditionalOutputStream(path, nullptr);
    if (res.ok()) {
      auto output_stream = std::move(res).ValueUnsafe();
      ARROW_RETURN_NOT_OK(output_stream->Write(data.data(), data.size()));
      auto close_status = output_stream->Close();
      if (!close_status.ok()) {
        if (IsConditionalWriteConflict(close_status)) {
          return arrow::Status::AlreadyExists("File already exists: ", path);
        }
        return close_status;
      }
      if (out_manifest_size) {
        *out_manifest_size = static_cast<int64_t>(data.size());
      }
      return arrow::Status::OK();
    }
    if (IsConditionalWriteConflict(res.status())) {
      return arrow::Status::AlreadyExists("File already exists: ", path);
    }
    // NotImplemented means the underlying fs has no conditional write support;
    // fall through to the plain write path below.
    if (!res.status().IsNotImplemented()) {
      return res.status();
    }
  }

  // Fall back: check existence then write
  ARROW_ASSIGN_OR_RAISE(auto file_info, fs->GetFileInfo(path));
  if (file_info.type() != arrow::fs::FileType::NotFound) {
    return arrow::Status::AlreadyExists("File already exists: ", path);
  }

  ARROW_ASSIGN_OR_RAISE(auto output_stream, fs->OpenOutputStream(path));
  ARROW_RETURN_NOT_OK(output_stream->Write(data.data(), data.size()));
  ARROW_RETURN_NOT_OK(output_stream->Close());
  if (out_manifest_size) {
    *out_manifest_size = static_cast<int64_t>(data.size());
  }
  return arrow::Status::OK();
}

}  // namespace milvus_storage::api
