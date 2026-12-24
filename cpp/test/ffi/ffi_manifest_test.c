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

#include "milvus-storage/ffi_c.h"
#include "milvus-storage/ffi_fiu_c.h"
#include "test_runner.h"
#include "ffi_test_env.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>
#include <dirent.h>
#include <pthread.h>

#define TEST_ROOT_PATH FFI_TEST_ROOT_PATH
#define TEST_BASE_PATH "manifest-test-dir"

void create_writer_test_file(
    char* write_path, LoonColumnGroups** out_manifest, int16_t loop_times, int64_t str_max_len, bool with_flush);
void field_schema_release(struct ArrowSchema* schema);
void struct_schema_release(struct ArrowSchema* schema);
struct ArrowSchema* create_test_field_schema(const char* format, const char* name, int nullable);
struct ArrowSchema* create_test_struct_schema();

void create_test_pp(LoonProperties* pp) {
  const char* keys[500];
  const char* vals[500];
  size_t count = init_test_props(keys, vals, 0, 500, TEST_ROOT_PATH);

  LoonFFIResult rc = loon_properties_create((const char* const*)keys, (const char* const*)vals, count, pp);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
}

static FileSystemHandle get_fs(LoonProperties* pp) {
  FileSystemHandle fs = 0;
  LoonFFIResult rc = loon_filesystem_get(pp, TEST_ROOT_PATH, strlen(TEST_ROOT_PATH), &fs);
  assert(loon_ffi_is_success(&rc));
  return fs;
}

static void recreate_dir(FileSystemHandle fs, const char* path) {
  clean_test_dir(fs, path);
  LoonFFIResult rc = loon_filesystem_create_dir(fs, path, (uint32_t)strlen(path), true);
  ck_assert_msg(loon_ffi_is_success(&rc), "create_dir %s: %s", path, loon_ffi_get_errmsg(&rc));
}

static void test_empty_manifests(void) {
  LoonProperties pp;
  LoonFFIResult rc;
  LoonTransactionHandle transaction = 0;
  LoonManifest* cmanifest = NULL;

  struct ArrowSchema* schema;
  LoonReaderHandle reader_handle;
  struct ArrowArrayStream arraystream;
  struct ArrowArray arrowarray;

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  // Open transaction to get latest manifest
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Get read version
  int64_t read_version = -1;
  rc = loon_transaction_get_read_version(transaction, &read_version);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  // read_version should be 0 for empty manifests
  ck_assert_int_eq(read_version, 0);

  // Get manifest
  rc = loon_transaction_get_manifest(transaction, &cmanifest);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  schema = create_test_struct_schema();

  // read the empty column group - use cmanifest.column_groups directly
  rc = loon_reader_new(&cmanifest->column_groups, schema, NULL, 0, &pp, &reader_handle);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // get record batch reader
  rc = loon_get_record_batch_reader(reader_handle, NULL /*predicate*/, &arraystream);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // read nothing
  int arrow_rc = arraystream.get_next(&arraystream, &arrowarray);
  ck_assert(arrowarray.release == NULL);

  // Clean up resources in proper order
  if (arraystream.release) {
    arraystream.release(&arraystream);
  }
  loon_reader_destroy(reader_handle);

  // Clean up LoonManifest (must be after reader_destroy since reader uses manifest's column_groups)
  loon_manifest_destroy(cmanifest);
  loon_transaction_destroy(transaction);

  if (schema->release) {
    schema->release(schema);
  }
  free(schema);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

static void test_manifests_write_read(void) {
  LoonTransactionHandle tranhandle;
  LoonTransactionHandle read_transaction = 0;
  LoonProperties pp;
  LoonFFIResult rc;
  LoonManifest* cmanifest = NULL;

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  LoonColumnGroups* out_cgs = NULL;
  int64_t committed_version = 0;
  int64_t manifest_size = -1;

  create_writer_test_file(TEST_BASE_PATH, &out_cgs, 1, 20, false);

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &tranhandle);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(tranhandle != 0);

  rc = loon_transaction_append_files(tranhandle, out_cgs);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_commit(tranhandle, &committed_version, &manifest_size);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(committed_version > 0);
  ck_assert(manifest_size > 0);

  loon_transaction_destroy(tranhandle);

  // Open a new transaction to read the committed manifest
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, committed_version, manifest_size, LOON_TRANSACTION_RESOLVE_FAIL, 1,
                             &read_transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  int64_t read_version = -1;
  rc = loon_transaction_get_read_version(read_transaction, &read_version);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert_msg(read_version == 1, "read_version should be 1 after write manifest 1 time");

  rc = loon_transaction_get_manifest(read_transaction, &cmanifest);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(cmanifest->column_groups.num_of_column_groups > 0 || read_version == 0);

  // Clean up
  loon_transaction_destroy(read_transaction);
  loon_column_groups_destroy(out_cgs);
  loon_manifest_destroy(cmanifest);

  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

static void test_abort(void) {
  LoonTransactionHandle tranhandle;
  LoonTransactionHandle read_transaction1 = 0, read_transaction2 = 0;
  LoonManifest *cmanifest1 = NULL, *cmanifest2 = NULL;
  LoonProperties pp;
  LoonFFIResult rc;

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  // Open first transaction to read initial state
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &read_transaction1);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  int64_t read_version = -1;
  rc = loon_transaction_get_read_version(read_transaction1, &read_version);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert_msg(read_version == 0, "read_version should be 0 for empty manifests");

  rc = loon_transaction_get_manifest(read_transaction1, &cmanifest1);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* read_version */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &tranhandle);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(tranhandle != 0);

  loon_transaction_destroy(tranhandle);

  // Open second transaction to read state after abort
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &read_transaction2);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_get_read_version(read_transaction2, &read_version);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert_msg(read_version == 0, "read_version should be 0 after abort");

  rc = loon_transaction_get_manifest(read_transaction2, &cmanifest2);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  // Cannot compare handles like strings
  // ck_assert_str_eq(last_manifest1, last_manifest2);

  // Clean up
  loon_manifest_destroy(cmanifest1);
  loon_manifest_destroy(cmanifest2);
  loon_transaction_destroy(read_transaction1);
  loon_transaction_destroy(read_transaction2);

  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

// Test loon_transaction_add_column_group
static void test_add_column_group(void) {
  LoonTransactionHandle tranhandle;
  LoonTransactionHandle read_transaction = 0;
  LoonProperties pp;
  LoonFFIResult rc;
  LoonManifest* cmanifest = NULL;
  int64_t committed_version = 0;

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  // First create some files using writer
  LoonColumnGroups* out_cgs = NULL;
  create_writer_test_file(TEST_BASE_PATH, &out_cgs, 1, 20, false);
  ck_assert(out_cgs != NULL);
  ck_assert(out_cgs->num_of_column_groups > 0);

  // Open transaction
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &tranhandle);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Add column group (use the first one from writer output)
  rc = loon_transaction_add_column_group(tranhandle, &out_cgs->column_group_array[0]);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Commit
  rc = loon_transaction_commit(tranhandle, &committed_version, NULL);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(committed_version > 0);

  loon_transaction_destroy(tranhandle);

  // Verify by reading the manifest
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &read_transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_get_manifest(read_transaction, &cmanifest);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(cmanifest->column_groups.num_of_column_groups > 0);

  // Clean up
  loon_manifest_destroy(cmanifest);
  loon_transaction_destroy(read_transaction);
  loon_column_groups_destroy(out_cgs);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

static void test_add_index_info_and_commit(void) {
  LoonProperties pp;
  LoonFFIResult rc;
  LoonTransactionHandle transaction = 0;
  LoonTransactionHandle read_transaction = 0;
  LoonManifest* cmanifest = NULL;
  int64_t committed_version = 0;
  const char* index_file_keys[] = {"index.bin", "raw_data.bin"};
  const char* property_keys[] = {"metric_type", "M"};
  const char* property_values[] = {"COSINE", "16"};
  LoonIndexInfo index_info = {
      .column_name = "vector",
      .index_name = "vector_hnsw",
      .index_type = "HNSW",
      .path = "vector-hnsw",
      .field_id = 100,
      .index_id = 200,
      .build_id = 300,
      .index_version = 4,
      .num_rows = 1000,
      .serialized_size = 1024,
      .mem_size = 2048,
      .current_index_version = 15,
      .current_scalar_index_version = 7,
      .index_store_path_version = 1,
      .index_file_keys = index_file_keys,
      .num_index_file_keys = 2,
      .property_keys = property_keys,
      .property_values = property_values,
      .num_properties = 2,
  };

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_add_index_info(transaction, &index_info);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_commit(transaction, &committed_version, NULL);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert_int_eq(committed_version, 1);
  loon_transaction_destroy(transaction);

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &read_transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  rc = loon_transaction_get_manifest(read_transaction, &cmanifest);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert_int_eq(cmanifest->indexes.num_indexes, 1);
  ck_assert_str_eq(cmanifest->indexes.indexes[0].column_name, "vector");
  ck_assert_str_eq(cmanifest->indexes.indexes[0].index_name, "vector_hnsw");
  ck_assert_str_eq(cmanifest->indexes.indexes[0].index_type, "HNSW");
  ck_assert_str_eq(cmanifest->indexes.indexes[0].path, TEST_BASE_PATH "/_index/vector-hnsw");
  ck_assert_int_eq(cmanifest->indexes.indexes[0].field_id, 100);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].index_id, 200);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].build_id, 300);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].index_version, 4);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].num_rows, 1000);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].serialized_size, 1024);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].mem_size, 2048);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].current_index_version, 15);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].current_scalar_index_version, 7);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].index_store_path_version, 1);
  ck_assert_int_eq(cmanifest->indexes.indexes[0].num_index_file_keys, 2);
  ck_assert_str_eq(cmanifest->indexes.indexes[0].index_file_keys[0], "index.bin");
  ck_assert_str_eq(cmanifest->indexes.indexes[0].index_file_keys[1], "raw_data.bin");
  ck_assert_int_eq(cmanifest->indexes.indexes[0].num_properties, 2);

  loon_manifest_destroy(cmanifest);
  loon_transaction_destroy(read_transaction);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

static void test_drop_index_and_commit(void) {
  LoonProperties pp;
  LoonFFIResult rc;
  LoonTransactionHandle transaction = 0;
  LoonTransactionHandle read_transaction = 0;
  LoonManifest* cmanifest = NULL;
  int64_t committed_version = 0;
  LoonIndexInfo index_info = {
      .column_name = "vector",
      .index_name = "vector_hnsw",
      .index_type = "HNSW",
      .path = "vector-hnsw",
      .index_id = 200,
      .build_id = 300,
  };

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  rc = loon_transaction_add_index_info(transaction, &index_info);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  rc = loon_transaction_commit(transaction, &committed_version, NULL);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  loon_transaction_destroy(transaction);

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  rc = loon_transaction_drop_index(transaction, 200);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  rc = loon_transaction_commit(transaction, &committed_version, NULL);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  loon_transaction_destroy(transaction);

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &read_transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  rc = loon_transaction_get_manifest(read_transaction, &cmanifest);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert_int_eq(cmanifest->indexes.num_indexes, 0);

  loon_manifest_destroy(cmanifest);
  loon_transaction_destroy(read_transaction);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

// Test loon_transaction_add_delta_log
static void test_add_delta_log(void) {
  LoonTransactionHandle tranhandle;
  LoonTransactionHandle read_transaction = 0;
  LoonProperties pp;
  LoonFFIResult rc;
  LoonManifest* cmanifest = NULL;
  int64_t committed_version = 0;

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  // Open transaction
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &tranhandle);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Invalid sizes must not add entries to the transaction.
  rc = loon_transaction_add_delta_log(tranhandle, "bad-file.log", 1, -1, 0, NULL);
  ck_assert_int_eq(rc.err_code, LOON_INVALID_ARGS);
  loon_ffi_free_result(&rc);
  rc = loon_transaction_add_delta_log(tranhandle, "bad-memory.log", 1, 0, -1, NULL);
  ck_assert_int_eq(rc.err_code, LOON_INVALID_ARGS);
  loon_ffi_free_result(&rc);

  // Sizes are 64-bit byte counts, independent of optional metadata.
  LoonProperty metadata[] = {{"codec", "zstd"}};
  LoonProperties delta_properties = {metadata, 1};
  rc = loon_transaction_add_delta_log(tranhandle, "delta_log_path_1.log", 100, INT64_C(5000000000), INT64_C(6000000000),
                                      &delta_properties);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Add another delta log
  rc = loon_transaction_add_delta_log(tranhandle, "delta_log_path_2.log", 200, 0, 0, NULL);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Commit
  rc = loon_transaction_commit(tranhandle, &committed_version, NULL);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(committed_version > 0);

  loon_transaction_destroy(tranhandle);

  // Verify by reading the manifest
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &read_transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_get_manifest(read_transaction, &cmanifest);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Verify delta logs are in the manifest
  ck_assert_int_eq(cmanifest->delta_logs.num_delta_logs, 2);
  ck_assert(cmanifest->delta_logs.delta_log_paths != NULL);
  ck_assert(cmanifest->delta_logs.delta_log_num_entries != NULL);
  ck_assert_msg(strstr(cmanifest->delta_logs.delta_log_paths[0], "delta_log_path_1.log") != NULL,
                "Expected path %s to contain delta_log_path_1.log", cmanifest->delta_logs.delta_log_paths[0]);
  ck_assert_msg(strstr(cmanifest->delta_logs.delta_log_paths[1], "delta_log_path_2.log") != NULL,
                "Expected path %s to contain delta_log_path_2.log", cmanifest->delta_logs.delta_log_paths[1]);
  ck_assert_int_eq(cmanifest->delta_logs.delta_log_num_entries[0], 100);
  ck_assert_int_eq(cmanifest->delta_logs.delta_log_num_entries[1], 200);
  ck_assert(cmanifest->delta_logs.file_sizes != NULL);
  ck_assert(cmanifest->delta_logs.memory_sizes != NULL);
  ck_assert_int_eq(cmanifest->delta_logs.file_sizes[0], INT64_C(5000000000));
  ck_assert_int_eq(cmanifest->delta_logs.memory_sizes[0], INT64_C(6000000000));
  ck_assert_int_eq(cmanifest->delta_logs.file_sizes[1], 0);
  ck_assert_int_eq(cmanifest->delta_logs.memory_sizes[1], 0);
  ck_assert(cmanifest->delta_logs.properties != NULL);
  ck_assert_int_eq(cmanifest->delta_logs.properties[0].count, 1);
  ck_assert_str_eq(loon_properties_get(&cmanifest->delta_logs.properties[0], "codec"), "zstd");
  ck_assert_int_eq(cmanifest->delta_logs.properties[1].count, 0);

  // Clean up - this will also test the delta_logs cleanup path in loon_manifest_destroy
  loon_manifest_destroy(cmanifest);
  loon_transaction_destroy(read_transaction);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

// Test loon_transaction_update_stat
static void test_update_stat(void) {
  LoonTransactionHandle tranhandle;
  LoonTransactionHandle read_transaction = 0;
  LoonProperties pp;
  LoonFFIResult rc;
  LoonManifest* cmanifest = NULL;
  int64_t committed_version = 0;

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  // Open transaction
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &tranhandle);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Add stat with multiple files
  const char* stat_files1[] = {"file1.parquet", "file2.parquet", "file3.parquet"};
  rc = loon_transaction_update_stat(tranhandle, "bad-file", stat_files1, 3, -1, 0, NULL, NULL, 0);
  ck_assert_int_eq(rc.err_code, LOON_INVALID_ARGS);
  loon_ffi_free_result(&rc);
  rc = loon_transaction_update_stat(tranhandle, "bad-memory", stat_files1, 3, 0, -1, NULL, NULL, 0);
  ck_assert_int_eq(rc.err_code, LOON_INVALID_ARGS);
  loon_ffi_free_result(&rc);
  rc = loon_transaction_update_stat(tranhandle, "stat_key_1", stat_files1, 3, INT64_C(5000000000), INT64_C(6000000000),
                                    NULL, NULL, 0);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Add another stat
  const char* stat_files2[] = {"other_file1.parquet"};
  rc = loon_transaction_update_stat(tranhandle, "stat_key_2", stat_files2, 1, 0, 0, NULL, NULL, 0);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Commit
  rc = loon_transaction_commit(tranhandle, &committed_version, NULL);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(committed_version > 0);

  loon_transaction_destroy(tranhandle);

  // Verify by reading the manifest
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1 /* LATEST */, -1, LOON_TRANSACTION_RESOLVE_FAIL,
                             1 /* retry_limit */, &read_transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_get_manifest(read_transaction, &cmanifest);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Verify stats are in the manifest
  LoonManifestSummary summary = {0};
  rc = loon_transaction_get_manifest_summary(read_transaction, &summary);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert_int_eq(summary.file_size, INT64_C(5000000000));
  ck_assert_int_eq(summary.memory_size, INT64_C(6000000000));
  ck_assert_int_eq(summary.file_size_missing_mask, LOON_MANIFEST_FILE_STATS);
  ck_assert_int_eq(summary.memory_size_missing_mask, LOON_MANIFEST_FILE_STATS);
  ck_assert_int_eq(cmanifest->summary.file_size, summary.file_size);
  ck_assert_int_eq(cmanifest->summary.memory_size, summary.memory_size);
  ck_assert_int_eq(cmanifest->summary.file_size_missing_mask, summary.file_size_missing_mask);
  ck_assert_int_eq(cmanifest->summary.memory_size_missing_mask, summary.memory_size_missing_mask);
  ck_assert_int_eq(cmanifest->stats.num_stats, 2);
  ck_assert(cmanifest->stats.stat_keys != NULL);
  ck_assert(cmanifest->stats.stat_files != NULL);
  ck_assert(cmanifest->stats.stat_file_counts != NULL);
  ck_assert(cmanifest->stats.file_sizes != NULL);
  ck_assert(cmanifest->stats.memory_sizes != NULL);

  // Note: stats are stored in a map so order might vary
  // Find and verify each stat
  int found_stat1 = 0, found_stat2 = 0;
  for (uint32_t i = 0; i < cmanifest->stats.num_stats; i++) {
    if (strcmp(cmanifest->stats.stat_keys[i], "stat_key_1") == 0) {
      found_stat1 = 1;
      ck_assert_int_eq(cmanifest->stats.stat_file_counts[i], 3);
      ck_assert_int_eq(cmanifest->stats.file_sizes[i], INT64_C(5000000000));
      ck_assert_int_eq(cmanifest->stats.memory_sizes[i], INT64_C(6000000000));
      ck_assert_msg(strstr(cmanifest->stats.stat_files[i][0], "file1.parquet") != NULL,
                    "Expected path %s to contain file1.parquet", cmanifest->stats.stat_files[i][0]);
      ck_assert_msg(strstr(cmanifest->stats.stat_files[i][1], "file2.parquet") != NULL,
                    "Expected path %s to contain file2.parquet", cmanifest->stats.stat_files[i][1]);
      ck_assert_msg(strstr(cmanifest->stats.stat_files[i][2], "file3.parquet") != NULL,
                    "Expected path %s to contain file3.parquet", cmanifest->stats.stat_files[i][2]);
    } else if (strcmp(cmanifest->stats.stat_keys[i], "stat_key_2") == 0) {
      found_stat2 = 1;
      ck_assert_int_eq(cmanifest->stats.stat_file_counts[i], 1);
      ck_assert_int_eq(cmanifest->stats.file_sizes[i], 0);
      ck_assert_int_eq(cmanifest->stats.memory_sizes[i], 0);
      ck_assert_msg(strstr(cmanifest->stats.stat_files[i][0], "other_file1.parquet") != NULL,
                    "Expected path %s to contain other_file1.parquet", cmanifest->stats.stat_files[i][0]);
    }
  }
  ck_assert_msg(found_stat1, "stat_key_1 not found in manifest");
  ck_assert_msg(found_stat2, "stat_key_2 not found in manifest");

  // Clean up - this will also test the stats cleanup path in loon_manifest_destroy
  loon_manifest_destroy(cmanifest);
  loon_transaction_destroy(read_transaction);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

// Test loon_transaction_update_stat with metadata
static void test_update_stat_with_metadata(void) {
  LoonTransactionHandle tranhandle;
  LoonTransactionHandle read_transaction = 0;
  LoonProperties pp;
  LoonFFIResult rc;
  LoonManifest* cmanifest = NULL;
  int64_t committed_version = 0;

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &tranhandle);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Add stat with files and metadata
  const char* files[] = {"bloom1.parquet", "bloom2.parquet"};
  const char* meta_keys[] = {"version", "build_id", "memory_size"};
  const char* meta_vals[] = {"3", "42", "1048576"};
  rc = loon_transaction_update_stat(tranhandle, "bloom_filter.100", files, 2, 512, 1024, meta_keys, meta_vals, 3);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Add stat with files only (no metadata)
  const char* bm25_files[] = {"bm25_stats.bin"};
  rc = loon_transaction_update_stat(tranhandle, "bm25.101", bm25_files, 1, 0, 0, NULL, NULL, 0);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Commit and read back
  rc = loon_transaction_commit(tranhandle, &committed_version, NULL);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  loon_transaction_destroy(tranhandle);

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &read_transaction);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_get_manifest(read_transaction, &cmanifest);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  ck_assert_int_eq(cmanifest->stats.num_stats, 2);

  // Find and verify bloom_filter.100 stat
  for (uint32_t i = 0; i < cmanifest->stats.num_stats; i++) {
    if (strcmp(cmanifest->stats.stat_keys[i], "bloom_filter.100") == 0) {
      // Verify files
      ck_assert_int_eq(cmanifest->stats.stat_file_counts[i], 2);
      ck_assert_int_eq(cmanifest->stats.file_sizes[i], 512);
      ck_assert_int_eq(cmanifest->stats.memory_sizes[i], 1024);
      ck_assert_msg(strstr(cmanifest->stats.stat_files[i][0], "bloom1.parquet") != NULL,
                    "Expected bloom1.parquet in %s", cmanifest->stats.stat_files[i][0]);

      // Verify metadata
      ck_assert_int_eq(cmanifest->stats.stat_metadata_counts[i], 3);
      ck_assert(cmanifest->stats.stat_metadata_keys[i] != NULL);
      ck_assert(cmanifest->stats.stat_metadata_values[i] != NULL);

      // Check metadata key-value pairs exist (order may vary from map)
      int found_version = 0, found_build_id = 0, found_memory_size = 0;
      for (uint32_t j = 0; j < cmanifest->stats.stat_metadata_counts[i]; j++) {
        if (strcmp(cmanifest->stats.stat_metadata_keys[i][j], "version") == 0) {
          ck_assert_str_eq(cmanifest->stats.stat_metadata_values[i][j], "3");
          found_version = 1;
        } else if (strcmp(cmanifest->stats.stat_metadata_keys[i][j], "build_id") == 0) {
          ck_assert_str_eq(cmanifest->stats.stat_metadata_values[i][j], "42");
          found_build_id = 1;
        } else if (strcmp(cmanifest->stats.stat_metadata_keys[i][j], "memory_size") == 0) {
          ck_assert_str_eq(cmanifest->stats.stat_metadata_values[i][j], "1048576");
          found_memory_size = 1;
        }
      }
      ck_assert_msg(found_version, "version metadata not found");
      ck_assert_msg(found_build_id, "build_id metadata not found");
      ck_assert_msg(found_memory_size, "memory_size metadata not found");
    } else if (strcmp(cmanifest->stats.stat_keys[i], "bm25.101") == 0) {
      // Verify files-only stat has no metadata
      ck_assert_int_eq(cmanifest->stats.stat_file_counts[i], 1);
      ck_assert_int_eq(cmanifest->stats.stat_metadata_counts[i], 0);
    }
  }

  loon_manifest_destroy(cmanifest);
  loon_transaction_destroy(read_transaction);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

// Test error handling for transaction functions
static void test_transaction_error_handling(void) {
  LoonFFIResult rc;
  LoonTransactionHandle handle = 0;
  LoonManifest* manifest = NULL;
  int64_t version = 0;

  // Test null arguments for loon_transaction_open
  rc = loon_transaction_open(NULL, NULL, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &handle);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  // Test null arguments for loon_transaction_commit
  rc = loon_transaction_commit(0, &version, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  rc = loon_transaction_commit((LoonTransactionHandle)1, NULL, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  // Test null arguments for loon_transaction_get_manifest
  rc = loon_transaction_get_manifest(0, &manifest);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  rc = loon_transaction_get_manifest((LoonTransactionHandle)1, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  // Test null arguments for loon_transaction_get_read_version
  rc = loon_transaction_get_read_version(0, &version);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  rc = loon_transaction_get_read_version((LoonTransactionHandle)1, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  // Test null arguments for loon_transaction_add_column_group
  rc = loon_transaction_add_column_group(0, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  // Test null arguments for loon_transaction_append_files
  rc = loon_transaction_append_files(0, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  // Test null arguments for loon_transaction_add_delta_log
  rc = loon_transaction_add_delta_log(0, "path", 100, 0, 0, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  rc = loon_transaction_add_delta_log((LoonTransactionHandle)1, NULL, 100, 0, 0, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  // Test null arguments for loon_transaction_update_stat
  rc = loon_transaction_update_stat(0, "key", NULL, 0, 0, 0, NULL, NULL, 0);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  rc = loon_transaction_update_stat((LoonTransactionHandle)1, NULL, NULL, 0, 0, 0, NULL, NULL, 0);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  const char* files[] = {"file1"};
  rc = loon_transaction_update_stat((LoonTransactionHandle)1, "key", NULL, 1, 0, 0, NULL, NULL, 0);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);

  // Test loon_transaction_destroy with 0 (should not crash)
  loon_transaction_destroy(0);

  // Test loon_manifest_destroy with NULL (should not crash)
  loon_manifest_destroy(NULL);
}

// Helper payload for the A-committer thread in test_txn_exhausted_retry
typedef struct {
  LoonTransactionHandle txn;
  int64_t committed_version;
  LoonFFIResult rc;
} commit_thread_arg_t;

static void* commit_thread_fn(void* arg) {
  commit_thread_arg_t* ctx = (commit_thread_arg_t*)arg;
  // Give B a small head start so it enters write_manifest and hits the sleep FIU first
  usleep(500 * 1000);  // 500ms
  ctx->rc = loon_transaction_commit(ctx->txn, &ctx->committed_version, NULL);
  return NULL;
}

// Test loon_errcode_txn_exhausted_retry: real concurrent conflict constructed via FIU sleep.
//
// Timeline:
//   t=0    : B enters write_manifest(version=1), hits FIU sleep for 5s
//   t=500ms: A starts committing, reloads latest=0, writes version=1 successfully (FIU was one-time)
//   t=5s   : B wakes up, tries to write version=1 -> file exists -> AlreadyExists
//            -> retry_limit=0 -> loon_errcode_txn_exhausted_retry
static void test_txn_exhausted_retry(void) {
  LoonTransactionHandle txn_a = 0, txn_b = 0;
  LoonProperties pp;
  LoonFFIResult rc;
  int64_t committed_version = 0;

  // Skip if FIU is not compiled in — this test relies on injected sleep
  if (!loon_fiu_is_enabled()) {
    fprintf(stdout, "[  SKIPPED ] test_txn_exhausted_retry (FIU not enabled)\n");
    return;
  }

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  LoonColumnGroups* out_cgs = NULL;
  create_writer_test_file(TEST_BASE_PATH, &out_cgs, 1, 20, false);

  // Both transactions read version 0 (empty), use FailResolver
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 0 /* retry_limit=0 */, &txn_a);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  rc = loon_transaction_append_files(txn_a, out_cgs);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 0 /* retry_limit=0 */, &txn_b);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  rc = loon_transaction_append_files(txn_b, out_cgs);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Enable sleep FIU ONETIME: only B (the first to hit write_manifest) will sleep
  const char* sleep_key = loon_fiukey_sleep_before_commit_manifest;
  rc = loon_fiu_enable(sleep_key, (uint32_t)strlen(sleep_key), 1 /* one_time */);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Launch A in a background thread; it will wait 500ms then commit, beating B to version 1
  commit_thread_arg_t a_ctx = {.txn = txn_a, .committed_version = 0};
  pthread_t a_thread;
  int pt_rc = pthread_create(&a_thread, NULL, commit_thread_fn, &a_ctx);
  ck_assert_msg(pt_rc == 0, "pthread_create failed: %d", pt_rc);

  // B commits on the main thread and blocks 10s inside write_manifest due to FIU
  LoonFFIResult b_rc;
  int64_t b_version = 0;
  b_rc = loon_transaction_commit(txn_b, &b_version, NULL);

  pthread_join(a_thread, NULL);

  // Print both results up front so on failure we can see exactly what each commit returned
  fprintf(stdout, "[ INFO ] A commit result: success=%d, err_code=%d, committed_version=%lld, msg=%s\n",
          loon_ffi_is_success(&a_ctx.rc), a_ctx.rc.err_code, (long long)a_ctx.committed_version,
          loon_ffi_is_success(&a_ctx.rc) ? "(null)" : loon_ffi_get_errmsg(&a_ctx.rc));
  fprintf(stdout, "[ INFO ] B commit result: success=%d, err_code=%d, committed_version=%lld, msg=%s\n",
          loon_ffi_is_success(&b_rc), b_rc.err_code, (long long)b_version,
          loon_ffi_is_success(&b_rc) ? "(null)" : loon_ffi_get_errmsg(&b_rc));

  // A should have committed version 1 successfully
  ck_assert_msg(loon_ffi_is_success(&a_ctx.rc), "A commit failed: %s", loon_ffi_get_errmsg(&a_ctx.rc));
  ck_assert_int_eq(a_ctx.committed_version, 1);
  loon_ffi_free_result(&a_ctx.rc);

  // B should have failed with loon_errcode_txn_exhausted_retry
  ck_assert_msg(!loon_ffi_is_success(&b_rc), "B commit unexpectedly succeeded, committed_version=%lld",
                (long long)b_version);
  ck_assert_msg(b_rc.err_code == loon_errcode_txn_exhausted_retry,
                "expected loon_errcode_txn_exhausted_retry(%d), got %d: %s", loon_errcode_txn_exhausted_retry,
                b_rc.err_code, loon_ffi_get_errmsg(&b_rc));
  loon_ffi_free_result(&b_rc);

  loon_fiu_disable_all();
  loon_transaction_destroy(txn_a);
  loon_transaction_destroy(txn_b);
  loon_column_groups_destroy(out_cgs);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

// Test loon_errcode_txn_resolution_failed: FailResolver detects version drift
static void test_txn_resolution_failed(void) {
  LoonTransactionHandle txn_a = 0, txn_b = 0;
  LoonProperties pp;
  LoonFFIResult rc;
  int64_t committed_version = 0;

  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  recreate_dir(fs, TEST_BASE_PATH);

  LoonColumnGroups* out_cgs = NULL;
  create_writer_test_file(TEST_BASE_PATH, &out_cgs, 1, 20, false);

  // Transaction A: read version 0
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &txn_a);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_append_files(txn_a, out_cgs);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // Transaction B: also read version 0, uses FailResolver
  rc = loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &txn_b);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  rc = loon_transaction_append_files(txn_b, out_cgs);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));

  // A commits first → version 1
  LoonFFIResult a_rc;
  int64_t a_version = 0;
  a_rc = loon_transaction_commit(txn_a, &a_version, NULL);
  fprintf(stdout, "[ INFO ] A commit result: success=%d, err_code=%d, committed_version=%lld, msg=%s\n",
          loon_ffi_is_success(&a_rc), a_rc.err_code, (long long)a_version,
          loon_ffi_is_success(&a_rc) ? "(null)" : loon_ffi_get_errmsg(&a_rc));
  ck_assert_msg(loon_ffi_is_success(&a_rc), "%s", loon_ffi_get_errmsg(&a_rc));
  ck_assert_int_eq(a_version, 1);
  loon_ffi_free_result(&a_rc);

  // B tries to commit → FailResolver sees read_version(0) != latest_version(1) → resolution failed
  LoonFFIResult b_rc;
  int64_t b_version = 0;
  b_rc = loon_transaction_commit(txn_b, &b_version, NULL);
  fprintf(stdout, "[ INFO ] B commit result: success=%d, err_code=%d, committed_version=%lld, msg=%s\n",
          loon_ffi_is_success(&b_rc), b_rc.err_code, (long long)b_version,
          loon_ffi_is_success(&b_rc) ? "(null)" : loon_ffi_get_errmsg(&b_rc));
  ck_assert_msg(!loon_ffi_is_success(&b_rc), "B commit unexpectedly succeeded, committed_version=%lld",
                (long long)b_version);
  ck_assert_msg(b_rc.err_code == loon_errcode_txn_resolution_failed,
                "expected loon_errcode_txn_resolution_failed(%d), got %d: %s", loon_errcode_txn_resolution_failed,
                b_rc.err_code, loon_ffi_get_errmsg(&b_rc));
  loon_ffi_free_result(&b_rc);

  loon_transaction_destroy(txn_a);
  loon_transaction_destroy(txn_b);
  loon_column_groups_destroy(out_cgs);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

static void test_manifest_serialization_round_trip(void) {
  const char* columns[] = {"id", "vector"};
  const char* property_keys[] = {"storage_version"};
  const char* property_values[] = {"3"};
  LoonColumnGroupFile file = {.path = "source/_data/data.parquet",
                              .start_index = 10,
                              .end_index = 100,
                              .property_keys = property_keys,
                              .property_values = property_values,
                              .num_properties = 1};
  LoonColumnGroup group = {
      .columns = columns, .num_of_columns = 2, .format = "parquet", .files = &file, .num_of_files = 1};
  const char* delta_paths[] = {"_delta/delete.log"};
  uint32_t delta_entries[] = {42};
  int64_t delta_file_sizes[] = {8192};
  int64_t delta_memory_sizes[] = {16384};
  LoonProperty delta_entries_properties[] = {{"codec", "zstd"}};
  LoonProperties delta_properties[] = {{delta_entries_properties, 1}};
  const char* stat_keys[] = {"bloom_filter.100"};
  const char* stat_paths[] = {"source/_stats/bloom.bin"};
  const char** stat_files[] = {stat_paths};
  uint32_t stat_counts[] = {1};
  int64_t stat_file_sizes[] = {256};
  int64_t stat_memory_sizes[] = {1024};
  const char* metadata_keys[] = {"version"};
  const char* metadata_values[] = {"7"};
  const char** stat_metadata_keys[] = {metadata_keys};
  const char** stat_metadata_values[] = {metadata_values};
  const char* lob_property_keys[] = {"future_lob_stat"};
  const char* lob_property_values[] = {"42"};
  LoonLobFileInfo lob = {.path = "../lobs/100/_data/lob.vortex",
                         .field_id = 100,
                         .total_rows = 90,
                         .valid_rows = 80,
                         .file_size_bytes = 4096,
                         .total_bytes = 8192,
                         .property_keys = lob_property_keys,
                         .property_values = lob_property_values,
                         .num_properties = 1};
  const char* index_keys[] = {"index.bin", "raw.bin"};
  LoonIndexInfo index = {.column_name = "vector",
                         .index_name = "vector_idx",
                         .index_type = "HNSW",
                         .path = "s3://backup/index",
                         .field_id = 101,
                         .index_id = 200,
                         .build_id = 300,
                         .index_version = 4,
                         .num_rows = 90,
                         .serialized_size = 1024,
                         .mem_size = 2048,
                         .current_index_version = 15,
                         .current_scalar_index_version = 7,
                         .index_store_path_version = 1,
                         .index_file_keys = index_keys,
                         .num_index_file_keys = 2,
                         .property_keys = property_keys,
                         .property_values = property_values,
                         .num_properties = 1};
  const int64_t voe_fields[] = {100, 101};
  const char* voe_files[] = {"a", "b"};
  LoonProperty voe_props[] = {{"key", "value"}, {"extra", "kept"}};
  LoonVoeGroup voe[] = {{0}, {1, voe_fields, 2, voe_files, 2, 32, {voe_props, 2}}};
  const LoonManifest manifest = {
      .column_groups = {&group, 1},
      .delta_logs = {delta_paths, delta_entries, 1, delta_file_sizes, delta_memory_sizes, delta_properties},
      .stats = {stat_keys, stat_files, stat_counts, stat_metadata_keys, stat_metadata_values, stat_counts, 1,
                stat_file_sizes, stat_memory_sizes},
      .lob_files = {&lob, 1},
      .indexes = {&index, 1},
      .voe_groups = voe,
      .num_voe_groups = 2,
      // Use distinct values to verify that backup and restore preserve the supplied summary.
      .summary = {INT64_C(5000000001), INT64_C(6000000002), LOON_MANIFEST_FILE_VOE, LOON_MANIFEST_FILE_INDEX}};
  uint8_t* data = NULL;
  size_t size = 0;
  LoonFFIResult rc = loon_manifest_serialize(&manifest, &data, &size);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(data != NULL);
  ck_assert_int_gt(size, 4);
  ck_assert(memcmp(data, "Obj\x01", 4) == 0);

  LoonManifest* restored = NULL;
  rc = loon_manifest_deserialize(data, size, &restored);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  // The decoded manifest owns its data independently of the serialized buffer.
  loon_manifest_free_buffer(data);
  ck_assert(restored != NULL);
  ck_assert_int_eq(restored->column_groups.num_of_column_groups, 1);
  const LoonColumnGroup* restored_group = &restored->column_groups.column_group_array[0];
  ck_assert_int_eq(restored_group->num_of_columns, 2);
  ck_assert_str_eq(restored_group->columns[0], "id");
  ck_assert_str_eq(restored_group->columns[1], "vector");
  ck_assert_str_eq(restored_group->format, "parquet");
  ck_assert_int_eq(restored_group->num_of_files, 1);
  ck_assert_str_eq(restored_group->files[0].path, "source/_data/data.parquet");
  ck_assert_int_eq(restored_group->files[0].start_index, 10);
  ck_assert_int_eq(restored_group->files[0].end_index, 100);
  ck_assert_int_eq(restored_group->files[0].num_properties, 1);
  ck_assert_str_eq(restored_group->files[0].property_keys[0], "storage_version");
  ck_assert_str_eq(restored_group->files[0].property_values[0], "3");
  ck_assert_int_eq(restored->delta_logs.num_delta_logs, 1);
  ck_assert_str_eq(restored->delta_logs.delta_log_paths[0], "_delta/delete.log");
  ck_assert_int_eq(restored->delta_logs.delta_log_num_entries[0], 42);
  ck_assert_int_eq(restored->delta_logs.file_sizes[0], 8192);
  ck_assert_int_eq(restored->delta_logs.memory_sizes[0], 16384);
  ck_assert(restored->delta_logs.properties != NULL);
  ck_assert_int_eq(restored->delta_logs.properties[0].count, 1);
  ck_assert_str_eq(loon_properties_get(&restored->delta_logs.properties[0], "codec"), "zstd");
  ck_assert_int_eq(restored->stats.num_stats, 1);
  ck_assert_str_eq(restored->stats.stat_keys[0], "bloom_filter.100");
  ck_assert_int_eq(restored->stats.stat_file_counts[0], 1);
  ck_assert_str_eq(restored->stats.stat_files[0][0], "source/_stats/bloom.bin");
  ck_assert_int_eq(restored->stats.file_sizes[0], 256);
  ck_assert_int_eq(restored->stats.memory_sizes[0], 1024);
  ck_assert_int_eq(restored->stats.stat_metadata_counts[0], 1);
  ck_assert_str_eq(restored->stats.stat_metadata_keys[0][0], "version");
  ck_assert_str_eq(restored->stats.stat_metadata_values[0][0], "7");
  ck_assert_int_eq(restored->lob_files.num_files, 1);
  ck_assert_str_eq(restored->lob_files.files[0].path, "../lobs/100/_data/lob.vortex");
  ck_assert_int_eq(restored->lob_files.files[0].field_id, 100);
  ck_assert_int_eq(restored->lob_files.files[0].total_rows, 90);
  ck_assert_int_eq(restored->lob_files.files[0].valid_rows, 80);
  ck_assert_int_eq(restored->lob_files.files[0].file_size_bytes, 4096);
  ck_assert_int_eq(restored->lob_files.files[0].total_bytes, 8192);
  ck_assert_int_eq(restored->lob_files.files[0].num_properties, 1);
  ck_assert_str_eq(restored->lob_files.files[0].property_keys[0], "future_lob_stat");
  ck_assert_str_eq(restored->lob_files.files[0].property_values[0], "42");
  ck_assert_int_eq(restored->indexes.num_indexes, 1);
  ck_assert_int_eq(restored->num_voe_groups, 2);
  ck_assert_int_eq(restored->voe_groups[1].file_size, 32);
  ck_assert_int_eq(restored->summary.file_size, manifest.summary.file_size);
  ck_assert_int_eq(restored->summary.memory_size, manifest.summary.memory_size);
  ck_assert_int_eq(restored->summary.file_size_missing_mask, manifest.summary.file_size_missing_mask);
  ck_assert_int_eq(restored->summary.memory_size_missing_mask, manifest.summary.memory_size_missing_mask);
  ck_assert_int_eq(restored->voe_groups[0].group_id, 0);
  ck_assert_int_eq(restored->voe_groups[0].num_fields, 0);
  ck_assert_int_eq(restored->voe_groups[0].num_files, 0);
  ck_assert_int_eq(restored->voe_groups[0].file_size, 0);
  ck_assert(restored->voe_groups[0].fields == NULL);
  ck_assert(restored->voe_groups[0].files == NULL);
  ck_assert_int_eq(restored->voe_groups[1].group_id, 1);
  ck_assert_int_eq(restored->voe_groups[1].num_fields, 2);
  ck_assert_int_eq(restored->voe_groups[1].fields[1], 101);
  ck_assert_int_eq(restored->voe_groups[1].num_files, 2);
  ck_assert_str_eq(restored->voe_groups[1].files[1], "b");
  ck_assert_int_eq(restored->voe_groups[0].properties.count, 0);
  const LoonProperties* restored_props = &restored->voe_groups[1].properties;
  ck_assert_int_eq(restored_props->count, 2);
  ck_assert_str_eq(loon_properties_get(restored_props, "key"), "value");
  ck_assert_str_eq(loon_properties_get(restored_props, "extra"), "kept");
  const LoonIndexInfo* restored_index = &restored->indexes.indexes[0];
  ck_assert_str_eq(restored_index->column_name, "vector");
  ck_assert_str_eq(restored_index->index_name, "vector_idx");
  ck_assert_str_eq(restored_index->index_type, "HNSW");
  ck_assert_str_eq(restored_index->path, "s3://backup/index");
  ck_assert_int_eq(restored_index->field_id, 101);
  ck_assert_int_eq(restored_index->index_id, 200);
  ck_assert_int_eq(restored_index->build_id, 300);
  ck_assert_int_eq(restored_index->index_version, 4);
  ck_assert_int_eq(restored_index->num_rows, 90);
  ck_assert_int_eq(restored_index->serialized_size, 1024);
  ck_assert_int_eq(restored_index->mem_size, 2048);
  ck_assert_int_eq(restored_index->current_index_version, 15);
  ck_assert_int_eq(restored_index->current_scalar_index_version, 7);
  ck_assert_int_eq(restored_index->index_store_path_version, 1);
  ck_assert_int_eq(restored_index->num_index_file_keys, 2);
  ck_assert_str_eq(restored_index->index_file_keys[0], "index.bin");
  ck_assert_str_eq(restored_index->index_file_keys[1], "raw.bin");
  ck_assert_int_eq(restored_index->num_properties, 1);
  ck_assert_str_eq(restored_index->property_keys[0], "storage_version");
  ck_assert_str_eq(restored_index->property_values[0], "3");
  loon_manifest_destroy(restored);

  LoonManifest missing_sizes = manifest;
  missing_sizes.delta_logs.file_sizes = NULL;
  rc = loon_manifest_serialize(&missing_sizes, &data, &size);
  ck_assert(!loon_ffi_is_success(&rc));
  ck_assert(data == NULL);
  ck_assert_int_eq(size, 0);
  loon_ffi_free_result(&rc);

  missing_sizes = manifest;
  missing_sizes.stats.file_sizes = NULL;
  rc = loon_manifest_serialize(&missing_sizes, &data, &size);
  ck_assert(!loon_ffi_is_success(&rc));
  ck_assert(data == NULL && size == 0);
  loon_ffi_free_result(&rc);

  missing_sizes = manifest;
  missing_sizes.stats.memory_sizes = NULL;
  rc = loon_manifest_serialize(&missing_sizes, &data, &size);
  ck_assert(!loon_ffi_is_success(&rc));
  ck_assert(data == NULL && size == 0);
  loon_ffi_free_result(&rc);

  delta_entries_properties[0].value = NULL;
  rc = loon_manifest_serialize(&manifest, &data, &size);
  ck_assert(!loon_ffi_is_success(&rc));
  ck_assert(data == NULL);
  ck_assert_int_eq(size, 0);
  loon_ffi_free_result(&rc);
}

static void test_empty_manifest_serialization(void) {
  const LoonManifest manifest = {0};
  uint8_t* data = NULL;
  size_t size = 0;
  LoonFFIResult rc = loon_manifest_serialize(&manifest, &data, &size);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  LoonManifest* restored = NULL;
  rc = loon_manifest_deserialize(data, size, &restored);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  ck_assert(restored != NULL);
  ck_assert_int_eq(restored->column_groups.num_of_column_groups, 0);
  ck_assert_int_eq(restored->delta_logs.num_delta_logs, 0);
  ck_assert_int_eq(restored->stats.num_stats, 0);
  ck_assert_int_eq(restored->lob_files.num_files, 0);
  ck_assert_int_eq(restored->indexes.num_indexes, 0);
  loon_manifest_destroy(restored);
  loon_manifest_free_buffer(data);
  loon_manifest_free_buffer(NULL);
}

static void test_manifest_serialization_errors(void) {
  const LoonManifest manifest = {0};
  uint8_t* data = NULL;
  size_t size = 99;
  LoonManifest* restored = NULL;
  LoonFFIResult rc = loon_manifest_serialize(NULL, &data, &size);
  ck_assert_int_eq(rc.err_code, loon_errcode_invalid_args);
  ck_assert(data == NULL);
  ck_assert_int_eq(size, 0);
  loon_ffi_free_result(&rc);
  rc = loon_manifest_serialize(&manifest, NULL, &size);
  ck_assert_int_eq(rc.err_code, loon_errcode_invalid_args);
  loon_ffi_free_result(&rc);
  rc = loon_manifest_serialize(&manifest, &data, NULL);
  ck_assert_int_eq(rc.err_code, loon_errcode_invalid_args);
  loon_ffi_free_result(&rc);

  LoonManifest invalid_voe = {.num_voe_groups = 1};
  rc = loon_manifest_serialize(&invalid_voe, &data, &size);
  ck_assert(!loon_ffi_is_success(&rc));
  ck_assert(data == NULL && size == 0);
  loon_ffi_free_result(&rc);

  LoonVoeGroup retired = {0};
  invalid_voe.voe_groups = &retired;
  for (int64_t file_size = -1; file_size <= 1; file_size += 2) {
    retired.file_size = file_size;
    rc = loon_manifest_serialize(&invalid_voe, &data, &size);
    ck_assert_int_eq(rc.err_code, loon_errcode_arrow);
    ck_assert(data == NULL && size == 0);
    loon_ffi_free_result(&rc);
  }

  rc = loon_manifest_deserialize(NULL, 1, &restored);
  ck_assert_int_eq(rc.err_code, loon_errcode_invalid_args);
  loon_ffi_free_result(&rc);
  const uint8_t invalid[] = {'b', 'a', 'd', '!'};
  rc = loon_manifest_deserialize(invalid, sizeof(invalid), NULL);
  ck_assert_int_eq(rc.err_code, loon_errcode_invalid_args);
  loon_ffi_free_result(&rc);
  rc = loon_manifest_deserialize(invalid, 0, &restored);
  ck_assert_int_eq(rc.err_code, loon_errcode_invalid_args);
  loon_ffi_free_result(&rc);
  for (size_t length = 1; length <= sizeof(invalid); ++length) {
    rc = loon_manifest_deserialize(invalid, length, &restored);
    ck_assert(!loon_ffi_is_success(&rc));
    ck_assert(restored == NULL);
    ck_assert_msg(strstr(loon_ffi_get_errmsg(&rc), "deserialize Manifest") != NULL, "%s", loon_ffi_get_errmsg(&rc));
    loon_ffi_free_result(&rc);
  }
  rc = loon_manifest_serialize(&manifest, &data, &size);
  ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
  // A truncated Avro header must report the codec error without returning a manifest.
  rc = loon_manifest_deserialize(data, 4, &restored);
  ck_assert(!loon_ffi_is_success(&rc));
  ck_assert(restored == NULL);
  loon_ffi_free_result(&rc);
  loon_manifest_free_buffer(data);
}

static void test_index_invalidation_by_field_id(void) {
  LoonProperties pp;
  create_test_pp(&pp);
  FileSystemHandle fs = get_fs(&pp);
  for (int drop = 0; drop < 2; ++drop) {
    recreate_dir(fs, TEST_BASE_PATH);
    const char* columns[] = {"102", "103"};
    LoonColumnGroupFile file = {.path = "_data/first.parquet", .start_index = 0, .end_index = 10};
    LoonColumnGroup groups[] = {{columns, 1, "parquet", &file, 1}, {columns + 1, 1, "parquet", &file, 1}};
    LoonColumnGroups cgs = {groups, 2};
    LoonIndexInfo indexes[] = {
        {.column_name = "chunks[embedding]", .index_type = "HNSW", .path = "nested", .field_id = 102, .index_id = 201},
        {.column_name = "", .index_type = "HNSW", .path = "empty", .field_id = 102, .index_id = 202},
        {.column_name = "102", .index_type = "HNSW", .path = "other", .field_id = 103, .index_id = 203},
        {.column_name = "102", .index_type = "HNSW", .path = "legacy", .field_id = 0, .index_id = 204}};
    LoonTransactionHandle transaction = 0;
    LoonFFIResult rc =
        loon_transaction_open(TEST_BASE_PATH, &pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &transaction);
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    rc = loon_transaction_append_files(transaction, &cgs);
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    for (size_t i = 0; i < 4; ++i) {
      rc = loon_transaction_add_index_info(transaction, &indexes[i]);
      ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    }
    int64_t version = 0;
    rc = loon_transaction_commit(transaction, &version, NULL);
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    loon_transaction_destroy(transaction);
    rc = loon_transaction_open(TEST_BASE_PATH, &pp, version, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &transaction);
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    LoonManifest* before = NULL;
    rc = loon_transaction_get_manifest(transaction, &before);
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    ck_assert_int_eq(before->indexes.num_indexes, 4);
    if (drop) {
      rc = loon_transaction_drop_column(transaction, "102");
    } else {
      file.path = "_data/next.parquet";
      file.start_index = 10;
      file.end_index = 20;
      groups[1].num_of_files = 0;
      rc = loon_transaction_append_files(transaction, &cgs);
    }
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    rc = loon_transaction_commit(transaction, &version, NULL);
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    loon_transaction_destroy(transaction);
    rc = loon_transaction_open(TEST_BASE_PATH, &pp, version, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &transaction);
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    LoonManifest* after = NULL;
    rc = loon_transaction_get_manifest(transaction, &after);
    ck_assert_msg(loon_ffi_is_success(&rc), "%s", loon_ffi_get_errmsg(&rc));
    ck_assert_int_eq(after->indexes.num_indexes, 2);
    for (size_t i = 0; i < 2; ++i) {
      ck_assert_int_eq(after->indexes.indexes[i].index_id, before->indexes.indexes[i + 2].index_id);
      ck_assert_int_eq(after->indexes.indexes[i].field_id, before->indexes.indexes[i + 2].field_id);
      ck_assert_str_eq(after->indexes.indexes[i].column_name, before->indexes.indexes[i + 2].column_name);
      ck_assert_str_eq(after->indexes.indexes[i].path, before->indexes.indexes[i + 2].path);
    }
    ck_assert_int_eq(after->column_groups.num_of_column_groups, drop ? 1 : 2);
    ck_assert_int_eq(after->column_groups.column_group_array[0].num_of_files, drop ? 1 : 2);
    ck_assert_str_eq(after->column_groups.column_group_array[0].columns[0], drop ? "103" : "102");
    loon_manifest_destroy(before);
    loon_manifest_destroy(after);
    loon_transaction_destroy(transaction);
    clean_test_dir(fs, TEST_BASE_PATH);
    loon_reset_context();
  }
  loon_filesystem_destroy(fs);
  loon_properties_free(&pp);
}

// The test runner returns from the enclosing function on failure.
#define REQUIRE_PROPERTY_SUCCESS(call)                                                  \
  do {                                                                                  \
    LoonFFIResult property_result = (call);                                             \
    if (!loon_ffi_is_success(&property_result)) {                                       \
      fprintf(stderr, "%s failed: %s\n", #call, loon_ffi_get_errmsg(&property_result)); \
      loon_ffi_free_result(&property_result);                                           \
    }                                                                                   \
    ck_assert_int_eq(property_result.err_code, LOON_SUCCESS);                           \
  } while (0)

static void expect_invalid_properties(LoonTransactionHandle txn, const LoonColumnGroup* group) {
  LoonFFIResult rc = loon_transaction_update_file_properties(txn, group);
  ck_assert_int_eq(rc.err_code, LOON_INVALID_ARGS);
  loon_ffi_free_result(&rc);
}

static void test_update_file_properties(void) {
  LoonProperties props;
  create_test_pp(&props);
  FileSystemHandle fs = get_fs(&props);
  recreate_dir(fs, TEST_BASE_PATH);
  LoonTransactionHandle txn = 0;
  int64_t base = 0;
  const char* columns[] = {"100"};
  const char* keys[] = {"dataset_version", "removed"};
  const char* values[] = {"2", "old"};
  LoonColumnGroupFile file = {"frag", 0, 4, keys, values, 2};
  LoonColumnGroup group = {columns, 1, "lance-table", &file, 1};
  REQUIRE_PROPERTY_SUCCESS(
      loon_transaction_open(TEST_BASE_PATH, &props, 0, -1, LOON_TRANSACTION_RESOLVE_OVERWRITE, 1, &txn));
  REQUIRE_PROPERTY_SUCCESS(loon_transaction_add_column_group(txn, &group));
  REQUIRE_PROPERTY_SUCCESS(loon_transaction_commit(txn, &base, NULL));
  loon_transaction_destroy(txn);
  REQUIRE_PROPERTY_SUCCESS(
      loon_transaction_open(TEST_BASE_PATH, &props, base, -1, LOON_TRANSACTION_RESOLVE_OVERWRITE, 1, &txn));
  expect_invalid_properties(0, &group);
  expect_invalid_properties(txn, NULL);
  LoonColumnGroup invalid = group;
  invalid.num_of_columns = 0;
  expect_invalid_properties(txn, &invalid);
  invalid = group;
  invalid.columns = NULL;
  expect_invalid_properties(txn, &invalid);
  invalid = group;
  invalid.files = NULL;
  expect_invalid_properties(txn, &invalid);
  invalid = group;
  invalid.format = NULL;
  expect_invalid_properties(txn, &invalid);
  columns[0] = NULL;
  expect_invalid_properties(txn, &group);
  columns[0] = "100";
  file.path = NULL;
  expect_invalid_properties(txn, &group);
  file.path = "frag";
  file.property_keys = NULL;
  expect_invalid_properties(txn, &group);
  file.property_keys = keys;
  file.property_values = NULL;
  expect_invalid_properties(txn, &group);
  file.property_values = values;
  keys[1] = keys[0];
  expect_invalid_properties(txn, &group);
  keys[1] = "";
  expect_invalid_properties(txn, &group);
  keys[1] = NULL;
  expect_invalid_properties(txn, &group);
  keys[1] = "removed";
  values[1] = NULL;
  expect_invalid_properties(txn, &group);
  int64_t revision = -1;
  LoonFFIResult rc = loon_transaction_commit(txn, &revision, NULL);
  ck_assert(!loon_ffi_is_success(&rc));
  loon_ffi_free_result(&rc);
  loon_transaction_destroy(txn);

  // Exported paths include the manifest base. Release all inputs before commit.
  for (int invalid_batch = 1; invalid_batch >= 0; --invalid_batch) {
    REQUIRE_PROPERTY_SUCCESS(
        loon_transaction_open(TEST_BASE_PATH, &props, base, -1, LOON_TRANSACTION_RESOLVE_OVERWRITE, 1, &txn));
    LoonManifest* manifest = NULL;
    REQUIRE_PROPERTY_SUCCESS(loon_transaction_get_manifest(txn, &manifest));
    LoonColumnGroup update = manifest->column_groups.column_group_array[0];
    LoonColumnGroupFile replacement = update.files[0];
    update.files = &replacement;
    char version[] = "1";
    values[0] = version;
    replacement.property_keys = keys;
    replacement.property_values = values;
    replacement.num_properties = 1;
    REQUIRE_PROPERTY_SUCCESS(loon_transaction_update_file_properties(txn, &update));
    const char* stats[] = {"bloom.bin"};
    REQUIRE_PROPERTY_SUCCESS(loon_transaction_update_stat(txn, "bloom", stats, 1, 4, 5, NULL, NULL, 0));
    if (invalid_batch) {
      REQUIRE_PROPERTY_SUCCESS(loon_transaction_update_file_properties(txn, &update));
    }
    version[0] = '9';
    loon_manifest_destroy(manifest);
    rc = loon_transaction_commit(txn, &revision, NULL);
    if (invalid_batch) {
      ck_assert(!loon_ffi_is_success(&rc));
      ck_assert(revision == -1);
      loon_ffi_free_result(&rc);
    } else {
      REQUIRE_PROPERTY_SUCCESS(rc);
      ck_assert(revision == base + 1);
    }
    loon_transaction_destroy(txn);
  }
  loon_reset_context();
  REQUIRE_PROPERTY_SUCCESS(
      loon_transaction_open(TEST_BASE_PATH, &props, revision, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &txn));
  LoonManifest* result = NULL;
  REQUIRE_PROPERTY_SUCCESS(loon_transaction_get_manifest(txn, &result));
  const LoonColumnGroupFile* saved = result->column_groups.column_group_array[0].files;
  ck_assert(result->stats.num_stats == 1);
  ck_assert_str_eq(result->stats.stat_keys[0], "bloom");
  ck_assert(saved[0].num_properties == 1);
  ck_assert_str_eq(saved[0].property_keys[0], "dataset_version");
  ck_assert_str_eq(saved[0].property_values[0], "1");
  loon_manifest_destroy(result);
  loon_transaction_destroy(txn);
  clean_test_dir(fs, TEST_BASE_PATH);
  loon_filesystem_destroy(fs);
  loon_properties_free(&props);
}

#undef REQUIRE_PROPERTY_SUCCESS

void run_manifest_suite(void) {
  RUN_TEST(test_update_file_properties);
  loon_reset_context();
  RUN_TEST(test_index_invalidation_by_field_id);
  loon_reset_context();
  RUN_TEST(test_manifest_serialization_round_trip);
  RUN_TEST(test_empty_manifest_serialization);
  RUN_TEST(test_manifest_serialization_errors);
  RUN_TEST(test_empty_manifests);
  loon_reset_context();
  RUN_TEST(test_manifests_write_read);
  loon_reset_context();
  RUN_TEST(test_abort);
  loon_reset_context();
  RUN_TEST(test_add_column_group);
  loon_reset_context();
  RUN_TEST(test_add_index_info_and_commit);
  loon_reset_context();
  RUN_TEST(test_drop_index_and_commit);
  loon_reset_context();
  RUN_TEST(test_add_delta_log);
  loon_reset_context();
  RUN_TEST(test_update_stat);
  loon_reset_context();
  RUN_TEST(test_update_stat_with_metadata);
  loon_reset_context();
  RUN_TEST(test_transaction_error_handling);
  loon_reset_context();
  RUN_TEST(test_txn_exhausted_retry);
  loon_reset_context();
  RUN_TEST(test_txn_resolution_failed);
}
