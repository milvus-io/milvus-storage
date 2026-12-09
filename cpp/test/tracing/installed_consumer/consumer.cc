// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <iostream>
#include <vector>

#include <milvus-storage/tracing.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/simple_processor.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>

namespace sdk = opentelemetry::sdk::trace;
namespace ot = opentelemetry::trace;
namespace nostd = opentelemetry::nostd;
namespace tracing = milvus_storage::tracing;

class ArraySampler final : public sdk::Sampler {
  public:
  sdk::SamplingResult ShouldSample(const ot::SpanContext& parent,
                                   ot::TraceId,
                                   nostd::string_view,
                                   ot::SpanKind,
                                   const opentelemetry::common::KeyValueIterable& attributes,
                                   const ot::SpanContextKeyValueIterable&) noexcept override {
    bool sampled = false;
    attributes.ForEachKeyValue([&](nostd::string_view key, opentelemetry::common::AttributeValue value) {
      if (key == "initial") {
        const auto* array = nostd::get_if<nostd::span<const int64_t>>(&value);
        sampled = array && array->size() == 3 && (*array)[0] == 2 && (*array)[1] == 3 && (*array)[2] == 5;
      }
      return true;
    });
    return {sampled ? sdk::Decision::RECORD_AND_SAMPLE : sdk::Decision::DROP, nullptr, parent.trace_state()};
  }
  nostd::string_view GetDescription() const noexcept override { return "installed consumer array sampler"; }
};

int main() {
  auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>();
  auto data = exporter->GetData();
  auto processor = std::make_unique<sdk::SimpleSpanProcessor>(std::move(exporter));
  if (!tracing::SetTracerProvider(tracing::ProviderPtr(new sdk::TracerProvider(
          std::move(processor), opentelemetry::sdk::resource::Resource::Create({}), std::make_unique<ArraySampler>())))
           .ok())
    return 1;

  tracing::TraceParent parent;
  parent.trace_id[0] = 1;
  parent.span_id[0] = 2;
  parent.trace_flags = 1;
  auto attachment = tracing::AttachParent(parent);
  std::array<int64_t, 3> initial{2, 3, 5};
  tracing::TraceScope span("installed-consumer",
                          {{"initial", nostd::span<const int64_t>(initial.data(), initial.size())}});
  std::array<int32_t, 2> late{7, 11};
  span.SetAttribute("late", nostd::span<const int32_t>(late.data(), late.size()));
  initial.fill(0);
  late.fill(0);
  span.Finish(arrow::Status::OK());

  const auto spans = data->GetSpans();
  if (spans.size() != 1 || spans[0]->GetName() != "installed-consumer")
    return 2;
  const auto& attributes = spans[0]->GetAttributes();
  if (nostd::get<std::vector<int64_t>>(attributes.at("initial")) != std::vector<int64_t>{2, 3, 5} ||
      nostd::get<std::vector<int32_t>>(attributes.at("late")) != std::vector<int32_t>{7, 11})
    return 3;
  std::cout << "Installed Storage consumer sampled and exported both array attributes (OTel STL ABI "
            << OPENTELEMETRY_STL_VERSION << ")\n";
}
