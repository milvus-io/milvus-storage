// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <filesystem>
#include <iostream>

#include <arrow/buffer.h>
#include <arrow/io/interfaces.h>
#include <milvus-storage/filesystem/fs.h>
#include <milvus-storage/tracing.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/batch_span_processor.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>

namespace sdk = opentelemetry::sdk::trace;
namespace ot = opentelemetry::trace;
namespace nostd = opentelemetry::nostd;
namespace tracing = milvus_storage::tracing;

class ReadSampler final : public sdk::Sampler {
  public:
  sdk::SamplingResult ShouldSample(const ot::SpanContext& parent,
                                   ot::TraceId,
                                   nostd::string_view name,
                                   ot::SpanKind,
                                   const opentelemetry::common::KeyValueIterable&,
                                   const ot::SpanContextKeyValueIterable&) noexcept override {
    auto decision =
        parent.IsValid() && name == "storage.fs.read" ? sdk::Decision::RECORD_AND_SAMPLE : sdk::Decision::DROP;
    return {decision, nullptr, parent.trace_state()};
  }

  nostd::string_view GetDescription() const noexcept override { return "installed consumer read sampler"; }
};

int main(int, char** argv) {
  auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>();
  auto data = exporter->GetData();
  auto processor = std::make_unique<sdk::BatchSpanProcessor>(std::move(exporter), sdk::BatchSpanProcessorOptions{});
  tracing::ProviderPtr provider(new sdk::TracerProvider(
      std::move(processor), opentelemetry::sdk::resource::Resource::Create({}), std::make_unique<ReadSampler>()));
  if (tracing::SetTracerProvider(provider) != tracing::TraceConfigResult::kOk ||
      tracing::SetTraceOptions({.io_spans = true}) != tracing::TraceConfigResult::kOk)
    return 1;

  const auto executable = std::filesystem::absolute(argv[0]);
  milvus_storage::ArrowFileSystemConfig config;
  config.root_path = executable.parent_path().string();
  auto fs = milvus_storage::CreateArrowFileSystem(config);
  if (!fs.ok())
    return 2;
  auto file = (*fs)->OpenInputFile(executable.filename().string());
  if (!file.ok())
    return 2;

  tracing::TraceParent parent;
  parent.trace_id[0] = 1;
  parent.span_id[0] = 2;
  parent.trace_flags = 1;
  {
    auto attachment = tracing::AttachParent(parent);
    auto bytes = (*file)->ReadAt(0, 1);
    if (!bytes.ok() || (*bytes)->size() != 1)
      return 2;
  }

  if (!static_cast<sdk::TracerProvider*>(provider.get())->ForceFlush(std::chrono::seconds(5)))
    return 3;
  const auto spans = data->GetSpans();
  const auto trace_id = ot::TraceId(nostd::span<const uint8_t, 16>(parent.trace_id.data(), parent.trace_id.size()));
  const auto span_id = ot::SpanId(nostd::span<const uint8_t, 8>(parent.span_id.data(), parent.span_id.size()));
  if (spans.size() != 1 || spans[0]->GetName() != "storage.fs.read" || spans[0]->GetTraceId() != trace_id ||
      spans[0]->GetParentSpanId() != span_id || spans[0]->GetStatus() != ot::StatusCode::kUnset)
    return 3;
  const auto& attributes = spans[0]->GetAttributes();
  if (nostd::get<std::string>(attributes.at("storage.backend")) != "local" ||
      nostd::get<int64_t>(attributes.at("storage.returned_bytes")) != 1)
    return 4;
  if (tracing::SetTracerProvider(nullptr) != tracing::TraceConfigResult::kOk)
    return 5;
  std::cout << "Installed Storage consumer sampled and exported a filesystem read (OTel STL ABI "
            << OPENTELEMETRY_STL_VERSION << ")\n";
}
