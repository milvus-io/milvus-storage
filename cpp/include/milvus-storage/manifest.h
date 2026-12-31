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
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <map>
#include <optional>
#include <unordered_map>

#include <arrow/status.h>
#include <istream>
#include <ostream>

#include "milvus-storage/column_groups.h"
#include "milvus-storage/common/lrucache.h"
#include "milvus-storage/filesystem/fs.h"

namespace milvus_storage::api {

// Manifest version history:
// - Version 1: Initial format with column_groups, delta_logs, stats
// - Version 2: Added indexes field for index metadata support
// - Version 3: Changed stats from map<string, vector<string>> to map<string, Statistics>
// - Version 4: Changed ColumnGroupFile fields (metadata) to properties map
// - Version 5: Added lob_files field for LOB (Large Object) file metadata
// - Version 6: Bumped to supplement Index metadata for transaction publication
// - Version 7: Added total_bytes and properties to Avro LOB file metadata
// - Version 8: Added optional VOE groups
// - Version 9: Added file_size, memory_size and properties to delta logs
// - Version 10: Added stats sizes, VOE group file sizes, manifest byte totals and missing size masks
// - Version 11: Added per-column-group footer bundle descriptors
constexpr int32_t MANIFEST_VERSION = 11;

// Persisted bit assignments shared with the LOON_MANIFEST_FILE_* constants in the C API.
enum ManifestFileType : uint32_t {
  COLUMN_GROUP = 1U << 0,
  DELTA_LOG = 1U << 1,
  STATS = 1U << 2,
  INDEX = 1U << 3,
  LOB = 1U << 4,
  VOE = 1U << 5,
};

// Totals include known sizes. A set bit means at least one size of that type is unknown.
struct ManifestSummary {
  int64_t file_size = 0;    ///< Total stored bytes across all file types
  int64_t memory_size = 0;  ///< Total estimated memory bytes excluding VOE groups
  uint32_t file_size_missing_mask = 0;
  uint32_t memory_size_missing_mask = 0;
};

/**
 * @brief Metadata for a single LOB (Large Object) file
 *
 * LOB files store large text/binary data separately from the main columnar storage.
 * This structure tracks the file location and row statistics for garbage collection
 * and query optimization.
 */
struct LobFileInfo {
  std::string path{};           ///< Relative path on disk, full path after ReadFrom()
  int64_t field_id = 0;         ///< Field ID this LOB file belongs to
  int64_t total_rows = 0;       ///< Total number of rows in the LOB file
  int64_t valid_rows = 0;       ///< Number of valid (non-deleted) rows
  int64_t file_size_bytes = 0;  ///< Size of the LOB file in bytes
  int64_t total_bytes = 0;      ///< Cumulative Arrow buffer bytes before encoding, or 0 if unavailable

  std::unordered_map<std::string, std::string> properties{};  ///< Optional file metadata for future extensions

  LobFileInfo() = default;
  LobFileInfo(std::string p, int64_t fid, int64_t total, int64_t valid, int64_t size, int64_t arrow_bytes)
      : path(std::move(p)),
        field_id(fid),
        total_rows(total),
        valid_rows(valid),
        file_size_bytes(size),
        total_bytes(arrow_bytes) {}

  bool operator==(const LobFileInfo& other) const {
    return path == other.path && field_id == other.field_id && total_rows == other.total_rows &&
           valid_rows == other.valid_rows && file_size_bytes == other.file_size_bytes &&
           total_bytes == other.total_bytes && properties == other.properties;
  }
};

/**
 * @brief Type of delta log entry
 */
enum class DeltaLogType {
  PRIMARY_KEY = 0,  // Primary key delete (default)
  POSITIONAL = 1,   // Positional delete
  EQUALITY = 2,     // Equality delete
};

/**
 * @brief Delta log entry structure
 */
struct DeltaLog {
  std::string path;                                           ///< Relative path to the delta log file
  DeltaLogType type = DeltaLogType::PRIMARY_KEY;              ///< Type of delta log
  int64_t num_entries = 0;                                    ///< Number of entries in the delta log
  int64_t file_size = 0;                                      ///< File bytes, or 0 if unknown
  int64_t memory_size = 0;                                    ///< Uncompressed bytes, or 0 if unknown
  std::unordered_map<std::string, std::string> properties{};  ///< Optional metadata

  DeltaLog() = default;
  DeltaLog(std::string p, DeltaLogType log_type, int64_t entries, int64_t file_bytes, int64_t memory_bytes)
      : path(std::move(p)), type(log_type), num_entries(entries), file_size(file_bytes), memory_size(memory_bytes) {}

  [[nodiscard]] arrow::Status ValidateSizes() const;
};

/**
 * @brief Index metadata for a column
 *
 * Fields through index_file_keys are the completed artifact's typed load
 * metadata.  Properties are reserved for index-type-specific parameters, such
 * as metric_type, M, and efConstruction.
 */
struct Index {
  std::string column_name;  ///< User-visible schema field name; not the physical data column name
  std::string index_name;   ///< User-visible index name carried in the QueryNode load request
  std::string index_type;   ///< Index type: "hnsw", "ivf-sq", "ivf-pq", "inverted", "bitmap", "ordered"
  std::string path;         ///< Artifact directory/prefix; combine with index_file_keys for full file paths
  int64_t field_id = 0;     ///< Field identity; decimal string matches Milvus internal data columns
  int64_t index_id = 0;
  int64_t build_id = 0;
  int64_t index_version = 0;
  int64_t num_rows = 0;
  int64_t serialized_size = 0;  ///< Total object-storage bytes
  int64_t mem_size = 0;         ///< Estimated loaded memory bytes
  int32_t current_index_version = 0;
  int32_t current_scalar_index_version = 0;
  int32_t index_store_path_version = 0;
  std::vector<std::string> index_file_keys;       ///< File names relative to path
  std::map<std::string, std::string> properties;  ///< Index-specific properties
};

/**
 * @brief Statistics entry for a named stat key
 *
 * Each stat key (e.g., "bloom_filter.100", "bm25.101") stores totals
 * across all its files and optional metadata.
 */
struct Statistics {
  std::vector<std::string> paths;               ///< File paths for this statistic
  int64_t file_size = 0;                        ///< Total file bytes, or 0 if unknown
  int64_t memory_size = 0;                      ///< Total uncompressed bytes, or 0 if unknown
  std::map<std::string, std::string> metadata;  ///< Arbitrary key-value metadata

  Statistics() = default;
  Statistics(std::vector<std::string> files,
             int64_t file_bytes,
             int64_t memory_bytes,
             std::map<std::string, std::string> meta = {})
      : paths(std::move(files)), file_size(file_bytes), memory_size(memory_bytes), metadata(std::move(meta)) {}

  [[nodiscard]] arrow::Status ValidateSizes(std::string_view key) const;
};

// One snapshot-local group of validity and offset files. Retired slots keep their ordinal.
struct VoeGroup {
  int64_t group_id = 0;                             ///< Zero-based position in the manifest
  std::vector<int64_t> fields;                      ///< Field IDs covered in this snapshot
  std::vector<std::string> files;                   ///< Names on disk, full paths after ReadFrom
  std::map<std::string, std::string> properties{};  ///< Reserved for future group metadata
  int64_t file_size = 0;                            ///< Total stored bytes for this group, or 0 if unknown
};

class Manifest;
using ManifestPtr = std::shared_ptr<Manifest>;

/**
 * @brief Manifest class containing column groups, delta logs, and stats
 *
 * The Manifest class wraps ColumnGroups and extends it with delta logs and stats.
 */
class Manifest final {
  public:
  explicit Manifest(ColumnGroups column_groups = {},
                    const std::vector<DeltaLog>& delta_logs = {},
                    const std::map<std::string, Statistics>& stats = {},
                    const std::vector<Index>& indexes = {},
                    const std::vector<LobFileInfo>& lob_files = {},
                    uint32_t version = MANIFEST_VERSION);

  Manifest(const Manifest&);
  Manifest& operator=(const Manifest&);
  Manifest(Manifest&&) = default;
  Manifest& operator=(Manifest&&) = default;

  ~Manifest() = default;

  /**
   * @brief Get all column groups
   */
  [[nodiscard]] ColumnGroups& columnGroups() { return column_groups_; }
  [[nodiscard]] const ColumnGroups& columnGroups() const { return column_groups_; }

  /**
   * @brief Find the column group that contains the specified column
   * @param column_name Name of the column to locate
   * @return Pointer to the column group containing the column, or nullptr if not found
   */
  [[nodiscard]] std::shared_ptr<ColumnGroup> getColumnGroup(const std::string& column_name) const;

  /**
   * @brief Get all delta log entries
   */
  [[nodiscard]] std::vector<DeltaLog>& deltaLogs() { return delta_logs_; }
  [[nodiscard]] const std::vector<DeltaLog>& deltaLogs() const { return delta_logs_; }

  /**
   * @brief Get all stats
   */
  [[nodiscard]] std::map<std::string, Statistics>& stats() { return stats_; }
  [[nodiscard]] const std::map<std::string, Statistics>& stats() const { return stats_; }

  /**
   * @brief Get all indexes
   */
  [[nodiscard]] std::vector<Index>& indexes() { return indexes_; }
  [[nodiscard]] const std::vector<Index>& indexes() const { return indexes_; }

  /**
   * @brief Find index by column name and type
   * @return Pointer to index if found, nullptr otherwise
   */
  [[nodiscard]] const Index* getIndex(const std::string& column_name, const std::string& index_type) const;

  /**
   * @brief Get all LOB file info entries
   */
  [[nodiscard]] std::vector<LobFileInfo>& lobFiles() { return lob_files_; }

  /**
   * @brief Get all LOB file info entries (const)
   */
  [[nodiscard]] const std::vector<LobFileInfo>& lobFiles() const { return lob_files_; }

  /**
   * @brief Get LOB files for a specific field ID
   */
  [[nodiscard]] std::vector<LobFileInfo> getLobFilesForField(int64_t field_id) const {
    std::vector<LobFileInfo> result;
    for (const auto& file : lob_files_) {
      if (file.field_id == field_id) {
        result.push_back(file);
      }
    }
    return result;
  }

  // As with columnGroups(), only modify a new manifest or a private copy.
  [[nodiscard]] std::vector<VoeGroup>& voeGroups() { return voe_groups_; }
  [[nodiscard]] const std::vector<VoeGroup>& voeGroups() const { return voe_groups_; }

  // Materialized on read and after applyUpdates. ComputeSummary also works on manually edited manifests.
  [[nodiscard]] const ManifestSummary& summary() const { return summary_; }
  [[nodiscard]] ManifestSummary& summary() { return summary_; }
  [[nodiscard]] arrow::Result<ManifestSummary> ComputeSummary() const;

  /**
   * @brief Get the manifest format version
   * After deserialization, this is the reader schema version for Avro OCF
   * or the stored format version for raw MILV.
   */
  [[nodiscard]] int32_t version() const { return version_; }

  /**
   * @brief Read a manifest from filesystem, using cache for immutable manifests.
   * @param fs Arrow filesystem (must be FileSystemProxy wrapping SubTreeFileSystem)
   * @param path Path to the manifest file (relative to fs root)
   * @param manifest_size Exact file size in bytes, or a non-positive value if unknown.
   *        A known size avoids the filesystem metadata request (HEAD on S3).
   * @return Shared pointer to the deserialized manifest
   */
  static arrow::Result<std::shared_ptr<Manifest>> ReadFrom(const milvus_storage::ArrowFileSystemPtr& fs,
                                                           const std::string& path,
                                                           int64_t manifest_size = -1);

  /**
   * @brief Write a manifest to filesystem. Always uses conditional write (fails if file exists).
   * @param fs Arrow filesystem (must be FileSystemProxy wrapping SubTreeFileSystem)
   * @param path Path to write the manifest file
   * @param manifest Finalized snapshot with its summary already computed by applyUpdates
   * @param out_manifest_size Optional output size in bytes, written only on success
   * @return Status (AlreadyExists if file already exists)
   */
  static arrow::Status WriteTo(const milvus_storage::ArrowFileSystemPtr& fs,
                               const std::string& path,
                               const Manifest& manifest,
                               int64_t* out_manifest_size = nullptr);

  /**
   * @brief Clean the manifest cache
   */
  static void CleanCache();

  // Raw stream codecs used by the backup/restore FFI. Serialization preserves the supplied summary.
  // They do not normalize paths or provide transaction-safe reads and commits.
  [[nodiscard]] arrow::Status serialize(std::ostream& output_stream) const;
  arrow::Status deserialize(std::istream& input_stream);

  private:
  [[nodiscard]] arrow::Status AccumulateColumnGroups(ManifestSummary& total) const;
  [[nodiscard]] arrow::Status AccumulateDeltaLogs(ManifestSummary& total) const;
  [[nodiscard]] arrow::Status AccumulateStatistics(ManifestSummary& total) const;
  [[nodiscard]] arrow::Status AccumulateIndexes(ManifestSummary& total) const;
  [[nodiscard]] arrow::Status AccumulateLobFiles(ManifestSummary& total) const;
  [[nodiscard]] arrow::Status AccumulateVoeGroups(ManifestSummary& total) const;

  void deserializeLegacy(std::istream& input_stream);

  [[nodiscard]] Manifest toRelativePaths(const std::string& base_path) const;
  void ToAbsolutePaths(const std::string& base_path);

  private:
  int32_t version_;                          ///< Manifest format version
  ColumnGroups column_groups_;               ///< Column groups in the dataset
  std::vector<DeltaLog> delta_logs_;         ///< Delta log entries
  std::map<std::string, Statistics> stats_;  ///< Stats entries keyed by stat name
  std::vector<Index> indexes_;               ///< Index entries for columns
  std::vector<LobFileInfo> lob_files_;       ///< LOB file metadata for TEXT/BLOB columns
  std::vector<VoeGroup> voe_groups_;         ///< Validity and offset file groups
  ManifestSummary summary_;

  static milvus_storage::LRUCache<std::string, std::shared_ptr<Manifest>>& getCache();
};

}  // namespace milvus_storage::api
