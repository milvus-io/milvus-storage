// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <iostream>

#include <milvus-storage/reader.h>
#include <milvus-storage/tracing.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/batch_span_processor.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>

namespace sdk = opentelemetry::sdk::trace;
namespace ot = opentelemetry::trace;
namespace nostd = opentelemetry::nostd;
namespace tracing = milvus_storage::tracing;

class ReaderSampler final : public sdk::Sampler {
  public:
  sdk::SamplingResult ShouldSample(const ot::SpanContext& parent,
                                   ot::TraceId,
                                   nostd::string_view name,
                                   ot::SpanKind,
                                   const opentelemetry::common::KeyValueIterable& attributes,
                                   const ot::SpanContextKeyValueIterable&) noexcept override {
    bool sampled = false;
    attributes.ForEachKeyValue([&](nostd::string_view key, opentelemetry::common::AttributeValue value) {
      if (key == "storage.operation") {
        const auto* operation = nostd::get_if<const char*>(&value);
        sampled = operation && nostd::string_view(*operation) == "get_chunk_reader";
      }
      return true;
    });
    sampled = sampled && name == "storage.open" && parent.IsValid();
    return {sampled ? sdk::Decision::RECORD_AND_SAMPLE : sdk::Decision::DROP, nullptr, parent.trace_state()};
  }
  nostd::string_view GetDescription() const noexcept override { return "installed consumer reader sampler"; }
};

int main() {
  auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>();
  auto data = exporter->GetData();
  auto processor = std::make_unique<sdk::BatchSpanProcessor>(std::move(exporter), sdk::BatchSpanProcessorOptions{});
  tracing::ProviderPtr provider(new sdk::TracerProvider(
      std::move(processor), opentelemetry::sdk::resource::Resource::Create({}), std::make_unique<ReaderSampler>()));
  if (tracing::SetTracerProvider(provider) != tracing::TraceConfigResult::kOk)
    return 1;

  tracing::TraceParent parent;
  parent.trace_id[0] = 1;
  parent.span_id[0] = 2;
  parent.trace_flags = 1;
  {
    auto attachment = tracing::AttachParent(parent);
    using namespace milvus_storage::api;
    auto reader = Reader::create(std::make_shared<ColumnGroups>(), nullptr, nullptr, std::make_shared<Properties>());
    if (!reader->get_chunk_reader(0).status().IsInvalid())
      return 2;
  }

  if (!static_cast<sdk::TracerProvider*>(provider.get())->ForceFlush(std::chrono::seconds(5)))
    return 3;
  const auto spans = data->GetSpans();
  if (spans.size() != 1 || spans[0]->GetName() != "storage.open" ||
      spans[0]->GetTraceId() != ot::TraceId(parent.trace_id) ||
      spans[0]->GetParentSpanId() != ot::SpanId(parent.span_id) || spans[0]->GetStatus() != ot::StatusCode::kError)
    return 3;
  const auto& attributes = spans[0]->GetAttributes();
  if (nostd::get<std::string>(attributes.at("storage.operation")) != "get_chunk_reader" ||
      nostd::get<std::string>(attributes.at("error.type")) != "Invalid")
    return 4;
  if (tracing::SetTracerProvider(nullptr) != tracing::TraceConfigResult::kOk)
    return 5;
  std::cout << "Installed Storage consumer sampled and exported a Reader span (OTel STL ABI "
            << OPENTELEMETRY_STL_VERSION << ")\n";
}
