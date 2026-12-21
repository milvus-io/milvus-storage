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

#include "internal.h"

#include <arrow/util/bitmap_ops.h>

namespace milvus_storage::api::logical {
namespace {

arrow::Result<List> Normalize(const Source& s, const Array& input, int64_t first_row) {
  if (s.encoding == Encoding::NativeList)
    return std::static_pointer_cast<arrow::ListArray>(input);
  return DecodeScalar(s, static_cast<const arrow::BinaryArray&>(*input), first_row);
}

arrow::Result<Array> ReadStandalone(const Column& c, const arrow::RecordBatch& batch, int64_t first_row) {
  const auto& source = c.sources.front();
  auto input = batch.column(source.index);
  if (source.encoding == Encoding::Pass) {
    // SegmentReader resolves TEXT into binary buffers under a UTF-8 schema.
    if (c.field->type()->id() == Type::STRING && input->type_id() == Type::BINARY)
      return input->View(arrow::utf8());
    return input;
  }
  ARROW_ASSIGN_OR_RAISE(auto list, Normalize(source, input, first_row));
  if (list->type()->Equals(c.field->type(), /*check_metadata=*/true))
    return list;
  // Preserve the logical item name and metadata while sharing sliced buffers.
  return std::make_shared<arrow::ListArray>(c.field->type(), list->length(), list->value_offsets(), list->values(),
                                            list->null_bitmap(), list->null_count(), list->offset());
}

arrow::Result<Array> BuildStructArray(const Column& c, const arrow::RecordBatch& batch, int64_t first_row) {
  auto n = batch.num_rows();
  std::vector<List> lists;
  for (const auto& source : c.sources) {
    ARROW_ASSIGN_OR_RAISE(auto list, Normalize(source, batch.column(source.index), first_row));
    lists.push_back(std::move(list));
  }
  arrow::Int32Builder offsets;
  const auto& first = lists.front();
  int64_t count = 0;
  ARROW_RETURN_NOT_OK(offsets.Reserve(n + 1));
  ARROW_RETURN_NOT_OK(offsets.Append(0));
  for (int64_t i = 0; i < n; ++i) {
    const bool valid = first->IsValid(i);
    const auto length = valid ? first->value_length(i) : 0;
    if (!valid && !c.field->nullable())
      return Status::Invalid("child ", c.sources.front().id, " row ", first_row + i, " invalid parent mask");
    for (size_t j = 1; j < lists.size(); ++j) {
      const auto& list = lists[j];
      if (list->IsValid(i) != valid || (valid && list->value_length(i) != length))
        return Status::Invalid("child ", c.sources[j].id, " row ", first_row + i, " inconsistent struct members");
    }
    count += length;
    if (count > INT32_MAX)
      return Status::CapacityError("row ", first_row + i, " list offset overflow");
    ARROW_RETURN_NOT_OK(offsets.Append(static_cast<int32_t>(count)));
  }
  arrow::ArrayVector children;
  for (auto& a : lists) {
    // Empty lists may have no offsets buffer.
    if (n == 0) {
      children.push_back(a->values()->Slice(0, 0));
    } else {
      ARROW_ASSIGN_OR_RAISE(auto values, a->Flatten());
      children.push_back(std::move(values));
    }
  }
  auto item = c.field->type()->field(0)->type();
  auto values = std::make_shared<arrow::StructArray>(item, count, children);
  ARROW_ASSIGN_OR_RAISE(auto off, offsets.Finish());
  // All siblings have the same validity. Only sliced bitmaps need realignment.
  const auto nulls = first->null_count();
  auto mask = nulls ? first->null_bitmap() : nullptr;
  if (mask && first->offset()) {
    ARROW_ASSIGN_OR_RAISE(mask,
                          arrow::internal::CopyBitmap(arrow::default_memory_pool(), mask->data(), first->offset(), n));
  }
  return std::make_shared<arrow::ListArray>(c.field->type(), n, off->data()->buffers[1], values, mask, nulls);
}

}  // namespace

arrow::Result<std::shared_ptr<arrow::RecordBatch>> Assemble(const Plan& plan,
                                                            const arrow::RecordBatch& batch,
                                                            int64_t first_row) {
  if (first_row < 0 || batch.num_rows() < 0 || batch.num_rows() > INT64_MAX - first_row ||
      batch.num_rows() == INT64_MAX)
    return Status::Invalid("physical position overflow");
  arrow::ArrayVector arrays;
  for (auto& c : plan.columns) {
    auto result = c.IsStructArray() ? BuildStructArray(c, batch, first_row) : ReadStandalone(c, batch, first_row);
    if (!result.ok())
      return result.status().WithMessage("parent ", c.field->name(), " ", result.status().message());
    arrays.push_back(*result);
  }
  return arrow::RecordBatch::Make(plan.output, batch.num_rows(), arrays);
}

}  // namespace milvus_storage::api::logical
