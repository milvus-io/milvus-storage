# Milvus Storage OpenTelemetry

本文统一说明 Storage 的 tracing 接入、上下文传播、实现边界及验证结果，路径均相对 milvus-storage 仓库。宿主负责 provider、采样与 exporter 生命周期；Milvus 侧接入方案由 Milvus 仓库维护，不属于本文的改动范围。

当前已实现 C++ 接入、Folly/Arrow/CRT 与 Rust 传播适配，并完成下述容器内筛选回归。**相对引入 Telemetry 前版本的完整无性能回退验收仍未完成**，不能将功能测试或局部优化数据当作生产性能承诺。

- 引入前基线：`43b7793406136208928ad20dc1596b510c7b629a`。
- 接入与初期修复：`6966d49`；局部优化：`fb59cbf`。
- 合入上游 Lance dataset 复用：`8ecbf49`（上游 `e7f4477`）。
- 历史异常处理修复与筛选回归：`14dc509`。
- 当前补充：基于 `4b45ee7` 完成结果观测与异常解耦、通用 OTel 属性/links/parent 接口；不修改 Arrow 或 Conan recipe。

## 接入与公共契约

公共接口位于 [tracing.h](../cpp/include/milvus-storage/tracing.h)，实现位于 Storage 动态库中。接入不要求修改 Reader、ChunkReader、格式或文件系统的业务入口参数。

```cpp
#include "milvus-storage/tracing.h"

// provider 由宿主 SDK 创建，必须与 Storage 的 OTel C++ ABI、版本和编译选项一致。
ARROW_RETURN_NOT_OK(milvus_storage::tracing::SetTracerProvider(provider));
ARROW_RETURN_NOT_OK(milvus_storage::tracing::SetTraceOptions({.io_spans = true,
                                                           .max_spans_per_operation = 256}));
{
    auto scope = milvus_storage::tracing::AttachParent(parent);
    auto table = reader->take(rows);
}
// 由宿主持有，定期在宿主选择的线程/executor 上 drain。
auto completions = std::make_shared<milvus_storage::tracing::TraceCompletionQueue>();
auto future = [&] {
    auto scope = milvus_storage::tracing::AttachParent(parent, completions);
    return reader->take_async(rows);
}();
// parent、provider 和完成队列已固定；不依赖 future 是否被消费。
auto result = std::move(future).via(executor).get();
completions->Drain(); // 在当前宿主线程执行 Span::End / 同步 exporter。
```

`TraceParent` 拥有 trace ID、span ID、flags、tracestate 和 remote 标志，也可用 `TraceParent(upstream_span_context)` 从原生 OTel SpanContext 完整复制。该值构造会复制字符串，不承诺分配失败时不抛异常。`TraceOptions` 提供 I/O spans 开关及每操作 span 预算，默认分别为 `true` 和 `256`。

### 通用应用 scope

```cpp
namespace tracing = milvus_storage::tracing;
auto parent_scope = tracing::AttachParent(tracing::TraceParent(upstream));
tracing::TraceScope operation("application.read", {{"requested_rows", int64_t{3}}});
auto result = reader->take({0, 3, 7});
if (result.ok()) operation.SetAttribute("returned_rows", (*result)->num_rows());
operation.Finish(result.status());
return result;
```

`TraceScope(name, attributes, links, kind)` 支持原生 OTel 数值、布尔、字符串和数组属性，以及带属性的 links 与 SpanKind。初始属性在 StartSpan 时传给宿主 sampler；后续 `SetAttribute` 不会重新采样。名称、属性和 links 由操作状态持有，内部延迟执行也不借用调用栈数据。无 parent 的默认路径不复制属性。

正常析构结束 span，状态保持 Unset；异常展开时只记录异常分类；`Finish(status)` 显式记录结果并恢复上下文。所有内层 guard 必须先结束，不能将 scope 转交其他线程。应用 scope 只覆盖当前 C++ 作用域；围绕 Future 的构造创建 scope，不会自动覆盖 Future 的完整执行时间。Storage 原有异步 API 仍由内部完成回调记录完整操作。

公共接口不暴露 SpanPtr、EndSpan 或 ReleaseSpan；业务代码无需配对底层 span/context。内部 OperationTrace 继续直接持有 OTel Span，没有更换 Arrow recipe、开启 Arrow 内部 tracing。

### 故障隔离和兼容性

配置函数返回 Arrow Status，`std::bad_alloc` 直接传播，失败时保留原配置。替换 provider 在配置锁外释放旧快照，SDK 可以在关闭处理时重新进入 Storage。Scope 挂载失败时优先保留宿主 RequestData，只屏蔽 Storage key。宿主自行注册的 Folly continuation 只继承 Folly 的 RequestContext，详细边界见下文。

早期开发版曾使用 void 配置函数。引入 tracing 之前的基线没有公共 tracing API。C++ 宿主须使用与 Storage 链接的 SDK 相同的 OTel ABI 和编译选项。Conan 将所选 SDK 的 package ID 纳入 Storage 二进制标识，并通过 `find_package(storage)` 的 `storage::storage` target 传递 ABI 和 C++ 标准要求。pkg-config 使用 `libstorage` 获取 ABI 宏，并通过 `pkg-config --variable=cxx_standard libstorage` 查询编译标准。宿主须提供兼容的 Arrow 和 OTel SDK。Linux 的安装包可用 `cpp/scripts/test_installed_tracing.sh` 验证数组属性跨 SDK 调用。

### Provider

- Storage 保存注入的 provider，取得 instrumentation scope 为 `milvus-storage`、version 为自身构建版本的 Tracer；不调用宿主全局 `SetTracerProvider`，不自行启动 exporter。
- 未注入或传空时默认不记录/导出；调用方应用负责初始化 SDK。测试宿主可注入 in-memory exporter 对应 provider。
- 发布新 provider 快照须并发安全；每次操作固定自己的 provider/tracer，内部子操作使用同一配置快照。
- provider 更新不迁移已有 spans。宿主负责在相关在途工作完成后 flush/shutdown 旧 provider；Storage 不主动关闭共享实例。
- C++ provider 类型要求 OTel ABI/version/编译选项匹配；不作为稳定 C ABI，也不跨 Rust 传递。显式注入避免猜测不同动态库中的 global singleton 是否一致。

### Parent 作用域

`AttachParent` **不创建 span，不调用父 span End，也不绑定 Reader**。它为当前执行上下文设置 Storage parent，并在析构时恢复以前的上下文。

实现使用 Folly `RequestContext` 的 Storage 专属 key：保存当前上下文，建立浅拷贝，用不可变、拥有数据的 parent 覆盖该 key，退出时恢复。不得直接改写可能被多个任务继承的共享可变 RequestData。

嵌套作用域按栈顺序恢复；guard 不可复制、移动或转交其他执行流。Folly 管理的 fiber 挂起时 guard 可以留在 fiber 栈上，由运行时保存/恢复 RequestContext。对不支持该机制的线程/协程，必须显式传递快照。

无效/空 parent 建立“无父上下文”边界，遮蔽外层 parent，默认不自行创建根 span；不能悄悄沿用旧 TLS 或宿主残留 parent。未采样的有效 parent 仍须传播，不能因为 `IsRecording()==false` 就改成新根 trace；实际记录由 provider 采样策略决定。

本接口只更新 **Storage 当前上下文**，不把普通 OTel `WithActiveSpan` guard 留在 fiber 栈上。所有 Storage 埋点从该上下文读取 parent，显式设置 `StartSpanOptions.parent`。第三方仅依赖 OTel TLS `GetCurrentSpan()` 的埋点不自动覆盖。

入口必须在返回前捕获 parent，即使真正工作延迟到 future 消费时。不能根据消费线程重新选择 parent。惰性工作在实际开始执行时创建工作 span；如需统计调用到执行的延迟，另行记录 start delay。未消费且无工作发生的 future 不伪造 I/O span。

逐次读取/stream 的上下文属于读取操作，不属于共享 Reader 或文件；每次 `ReadNext` 使用调用时的 parent。请求专属 stream wrapper 可以由宿主保留 parent，在每次调用时重新激活；共享 Reader 永远不记住第一个调用者。

## 执行架构与上下文传播

Storage 复用已有 OTel C++ 构建依赖；详细异步执行语义见 [async-read-design.md](async-read-design.md)。

| 路径 | 当前执行形态 | tracing 处理的边界 |
|---|---|---|
| 同步 chunk/take/full scan | 部分路径使用 ThreadPoolHolder；full scan 保持同步组织 | 线程池提交、逐次读取 |
| async chunk/take | 规划任务、组合 SemiFuture、collectAll | 入口捕获、惰性执行、fan-out/fan-in |
| Parquet | FollyArrowExecutor 驱动 Arrow generator；部分 open 是延迟执行的阻塞操作 | Arrow 任务、完成回调、metadata I/O |
| Vortex | C++ Promise 桥接，共享 Tokio runtime 执行 open/scan/collect | C++/Rust、spawn、poll、blocking pool |
| CRT I/O | NonBlockingRandomAccessFile、ReadAtAsyncInto、回调完成 | 提交到完成的请求状态 |
| 其他格式 | 可能使用同步 ready-future fallback | 不能将返回 Future 等同于非阻塞 |

Storage 当前不选择调用方 Folly executor；tracing 不创建调度 executor，native 完成由宿主队列的 drain 执行。Vortex 内部新建任务、Arrow I/O pool 等不会因为外层存在一个 context 就自动继承。

内部 `OperationTrace` 保存不可变的上下文和配置快照、span 与完成状态。并行任务派生各自上下文，不共享可变的 current-span 槽位；`Finish(status)` 至多完成一次，不以业务阻塞等待 span 结束，也不持有整个 Reader 或数据缓冲区。native 完成节点在 drain 前保留自己的状态，drain 后释放。

### 埋点 helper 与完成责任

- `Run`：同步返回 Status/Result；调用线程负责完成，异常原样传播。
- `RunAsync`：Folly `SemiFuture`；Folly 原生捕获并恢复注册 continuation 时的 `RequestContext`，消费方 executor 上的 continuation 负责完成，未消费的惰性任务不创建工作 span。
- `RunNativeAsync`：原生 eager callback；回调调用 `Finish`，只把预分配的完成节点放入宿主队列。ready result 和提交异常也使用同一队列。
- `Observe`：观察源 Arrow Future，Future 被丢弃也会观察完成；传入的 trace 必须按 native completion 创建，回调只负责入队。
- `Bind`：用于 Arrow callback、Storage 线程池任务和 Rust FFI callback 等边界，在执行时恢复捕获的 context。

`AttachParent(parent, completions)` 的队列由宿主拥有；native 读取的完成线程可直接设置读取字节数等属性，然后入队。调用 `Drain()` 的线程设置完成状态并执行 `Span::End()` 与同步导出。队列不创建后台线程；native callback 的入队操作不调用 exporter，也不分配完成节点；完成时间在回调时记录，不包含 drain 延迟。正常完成、提交异常和 abandoned native span 都只入队一次。宿主必须定期 drain，并在所有生产者退出后做最终 drain，再关闭 provider。丢弃 Future 不等于取消已提交的 I/O；最终 drain 必须等待这些回调结束。积压节点会保留其 context/provider/queue，宿主不能把“不再 drain”当作关闭流程。

没有传入队列时，native async span 被抑制并累计 `MissingCompletionQueue`；业务结果和同步/Folly instrumentation 保持原语义。即使当前业务入口是同步调用，它内部也可能使用 native I/O；需要完整 I/O tracing 时同样应传入队列。

`GetTraceFailures()` 按 Create、Attach、Attributes、Complete、Metadata、RustCapture、RustAttach 和 MissingCompletionQueue 阶段返回单调累计计数。每个阶段同时保留 allocation_failures 和 standard_exceptions 分类计数。计数更新只执行原子加法，宿主可采集差值。Rust 中正常的空 parent 不计为失败。Attach 计数覆盖 ContextScope 和两个 TraceScope 构造入口。挂载失败时优先安装只移除 Storage key 的私有浅拷贝。浅拷贝无法分配时，Storage 在当前执行流的栈上屏蔽 parent。退出时恢复原上下文。若宿主的 onUnset 在交换前抛出一次，恢复会再次切换。业务状态保留原异常诊断，span 只记录脱敏分类。

跨异步边界的 Storage 工作在注册时捕获自己的快照，例如 `take_async` 的结果组装和元数据 follower 的 wait span。快照可以为空，执行时保留宿主的其他 RequestData。缓存加载使用栈作用域，进入和退出均保持 Folly carrier 不变。宿主自行注册的 Folly continuation 按 Folly carrier 传播，因此可能继承栈作用域之外的 parent。持续内存不足导致浅拷贝失败时，该 continuation 仍可能在内存恢复后继承原 parent。

### RequestContext 与 fiber

普通 TLS 在 Fiber A 挂起时不会自动清除；Fiber B 可能读到 A，A 恢复后又可能读到 B。Storage 的栈覆盖按 Folly 当前 fiber 匹配，包含使用自定义 fiber local 类型的宿主。

本地 Folly 源码的 `FiberManagerInternal-inl.h` 在运行 fiber 时恢复 `rcontext_`，在相应挂起/切换路径保存 RequestContext；`Request.h` 提供浅拷贝 scope。实现必须针对实际锁定版本验证该行为。

```text
Fiber A：AttachParent(A) → RequestContext A → 挂起
Fiber B：RequestContext B → Storage 读取 B
Fiber A：恢复 RequestContext A → Storage 读取 A
```

这只保证经过支持的调度路径；`runInMainContext`、自定义 awaiter、跨 runtime 和脱离请求的后台任务需逐个定义上下文边界。Folly coroutine `Task` 的传播能力也按锁定版本和实际 await/start 时机验证，不等同于所有 C++ coroutine 自动支持。

### 边界处理矩阵

| 边界 | 捕获位置 | 恢复位置与限制 |
|---|---|---|
| ThreadPoolHolder / 自定义 executor | 提交前捕获操作 context | 闭包执行内建立新 context scope |
| Folly `SemiFuture` | Folly 保存宿主 `RequestContext`，Storage-owned continuation 同时捕获 Storage 快照 | 执行时恢复各自的数据 |
| Folly fiber | 入口 AttachParent 创建隔离 RequestContext | runtime 挂起/恢复切换；嵌套不可共享修改 |
| Arrow executor | 操作专属 executor/任务适配器保存 context | SpawnReal 包装任务；不能只读取 CRT 提交线程 TLS |
| Arrow/CRT callback | 提交请求时保存 context 和完成状态 | 回调内恢复；成功、失败、同步完成都处理 |
| C++ → Rust | FFI 提交时捕获 owning context handle | Rust 操作状态持有，不能只存在 C++ 完成 callback 中 |
| Tokio future | 构造/派生任务时复制 context | 每次 poll 前 attach，poll 返回时 detach |
| Tokio spawn / spawn_blocking | 每次提交显式捕获 | 子 future/闭包中恢复；不是只包装最外层 task |
| Rust → C++ 文件系统 | 对应读取操作 context | FFI 调用前恢复；异步 C++ 请求再次捕获 |

用 RequestContext 作为载体不意味着自动同步 OTel TLS。第一版全部 Storage-owned 埋点显式使用 parent；不全局替换 OTel RuntimeContextStorage，不用 RequestData 回调维持跨线程共享的 OTel attach token。

### Rust 内部桥接

私有 CXX 桥接的 `capture_trace_context` 返回不可变快照。每次 Rust poll 或任务通过同步回调在 C++ 栈上进入该快照的作用域。

- handle 指向 C++ 拥有、不可变且可跨线程引用的上下文；Rust wrapper 的 Clone/Drop 对应 retain/release。
- Ready、Pending 和错误返回时释放同一个 C++ 栈作用域。Rust 捕获 panic，等作用域恢复后继续展开。
- Vortex 的 footer I/O 绑定 opener。共享文件和 coalescing view 的 segment driver 以空 Storage 上下文启动，scan/read 保留各自逻辑请求。锁定版 Vortex 的 segment 消息没有请求 token，共享数据读取可以合并多个订阅者的范围，因此该物理 I/O 不挂到任一请求。Talon 共享初始化的每个 read continuation 绑定自己的快照，origin fallback 继承该订阅者。
- C++ 反向 FFI 不能抛异常穿过边界；使用现有 `LoonFFIResult` 约定。内部桥接和公共符号导出范围要区分；需要公开的新符号按 binding 构建更新 exports map。

Talon SDK 随 Storage 一起构建，使用 `tracing-opentelemetry` 连接 Talon SDK 的 spans；其他 Rust 引擎仍只传播 Storage 上下文。

### Talon SDK：与 Storage 共用 provider

宿主只需调用既有的 `SetTracerProvider(provider)` 和 `AttachParent`。非空 provider 自动初始化 Talon SDK 的 recording 支持；不增加 Talon 初始化接口，不读取 `TALON_TELEMETRY_MODE` 来决定开关，也不创建 Rust exporter 或安装全局 subscriber。SDK 的 `talon.stat`、`talon.read`、`talon.rpc` 等 spans 通过内部桥接交给同一个 C++ provider，使用 `milvus-storage` instrumentation scope。

每次 stat、read、load 和 batch load 在提交到 Tokio 前捕获当前 Storage parent、provider、完成队列和 span 预算。SDK 通过显式 `RequestOptions` 获取 parent；请求的 tracing scope 和局部 subscriber 按 future poll 激活和恢复。span 创建时由 C++ provider 决定采样并产生实际 span ID，该 ID 用于后续 RPC 的父上下文。完成时转交 Talon 的标量属性、状态与起止时间，沿用宿主的 exporter 和 flush/shutdown 生命周期。SDK 不会单独重采样未采样 parent。

共享 Talon client/reader 不保存请求 parent。无有效 parent、未配置 provider、或新请求遇到 `SetTracerProvider(nullptr)` 时，该请求不会启用 SDK tracing，不创建根 trace，也不注入 v2 trace metadata。独立的 membership discovery 同样不创建或传播 trace。已提交请求持有旧 provider 快照直到完成；更换或关闭 provider 不改变它们的归属。SDK spans 与 Storage spans 共用 `max_spans_per_operation` 预算，超额 spans 被抑制，RPC 继续传播可用的上层 parent。

Metadata loader 的 hookless 执行期间同样禁用 Talon SDK spans，避免 SDK 回调在结果发布前重入。请求捕获宿主完成队列时，Talon SDK spans 由宿主 drain 结束和导出。没有完成队列时增加 `MissingCompletionQueue` 计数，SDK 只传播符合条件的 parent。

远端传播仍受协议兼容性约束：部署确认 Coordinator/Worker 支持 Talon v2 后，设置 `TALON_TELEMETRY_V2_ENDPOINTS` 为允许的端点列表，或在全部端点已升级时设为 `*`。无 namespace 或 Broker 协议要求时，未声明能力的端点继续使用 v1，本地 SDK spans 仍可记录；不会通过失败重试探测 v2，也不会因开启 Storage telemetry 自动改变远端服务的 tracing 策略。

`vendor/talon-telemetry` 在固定版本 `c275f27f` 上回移 Talon [#594](https://github.com/milvus-io/talon/pull/594) 的请求级禁用，并增加请求级启用模式。Cargo 的 Git-source patch 保证 SDK、transport 和 Storage 使用同一个 telemetry 实例，其他 Talon 包仍保持固定版本。固定版本支持这两种请求级控制后应移除本地补丁。其余初始化由 Storage 内部完成。配置初始化失败时 `SetTracerProvider` 返回错误并保留此前的 Storage 配置；宿主应检查已有 API 的返回值。

## 埋点、完成与错误

| 范围 | 实现 |
| --- | --- |
| Reader | `storage.open`、`storage.read`、`storage.read_task`；同步线程池闭包使用 `Bind`，Folly 链保存宿主 `RequestContext`，受控制的工作入口显式捕获 Storage 快照 |
| 结果组装 | `storage.assemble` 覆盖 take 的最终列投影、补空列和 Table 组装 |
| metadata | `storage.metadata.lookup` 的 hit/miss/in_flight，leader 的 `storage.metadata.load`，follower 的 `storage.metadata.wait` 和 leader link；长期条目仅存 metadata |
| 格式 | Parquet、Vortex、Iceberg、Paimon 的 `storage.format.read`；含 I/O 等待，不能当作 codec CPU 时间 |
| 逻辑文件读取 | FileSystemProxy 打开的文件覆盖两个 Read/ReadAt 重载、ReadAsync、ReadManyAsync、ReadAtAsyncInto；metadata/head 单列 |
| Arrow | 操作专属 FollyArrowExecutor 保存操作快照，即使后续 Spawn 来自 CRT 完成线程也恢复相同 parent |
| CRT | GetObjectAsync/HeadObjectAsync 提交至 source future 完成的 `storage.backend.request`；callback 恢复上下文；提交异常转换为 UnknownError 并完成 source future，由 observer 结束 span |
| Rust | CXX 私有 owning handle；共享 Tokio runtime 的 block_on/spawn/spawn_blocking；future 每 poll attach/detach；Vortex Executor 的 async、CPU、blocking I/O 子任务委托原执行器，保留其调度和 profiling labels |
| 反向 FFI | Rust 在 poll/闭包内调用 C++ 文件系统；异步完成 callback 重新激活提交时上下文 |

惰性 Future 在实际工作开始时创建 span。未消费且未开始工作的 Future 不导出虚假工作 span。Storage 控制的 native read 在发布 ready 之前记账和入队。父操作 I/O 聚合独立于可选的子 span 分配。借用调用方缓冲区前，native read 安装必要的完成通知，Talon 和 origin fallback 均遵循同一约定。提交报错时调用方可立即回收缓冲区。对通用 Arrow Future eager 注册观测并返回源 Future，消费者丢弃 Future 也可观察完成。观测注册失败或根 span 在回调之前结束时，`storage.io.incomplete=true` 表示聚合值不完整。Vortex 完成 callback 提交 Finish，宿主 drain 执行 End。已 ready 的 Folly 结果直接观察并返回原 Future，pending 操作在完成 continuation 观测最终结果；若消费者丢弃已开始的操作，最后一个工作上下文释放时结束尚未完成的 span，并设置 `storage.completion.unobserved=true`，不把它当作真实取消。

tracing 的 `Run`、`RunAsync`、`RunNativeAsync` 与文件装饰器只观测业务结果，不转换业务异常。同步调用或提交抛出的异常原样传播，Folly continuation 保留原始 Try/异常；已存在的业务边界（例如 CRT 提交、CXX/FFI）继续负责自己的错误转换。是否有 parent、是否配置 provider、是否采样都不改变该契约。异常 span 仅记录 `UnknownError` 分类，不导出异常原文。

同步结果（包括宏早返回）统一传给 `Finish(status)`；Folly 返回的失败 ready future 当场记录结果。已经开始的操作在异常展开时由只读异常观测 guard 结束 span；它不捕获业务异常。不要为了埋点在各个 Reader 返回分支复制完成逻辑，也不要让通用 scope 析构猜测 Status。

Metadata cache 在持锁期间选定 loader 或订阅者。加载期间 Storage 用栈作用域传播上下文，进入和退出均避免触发 Folly set-context watcher。singleflight 先发布结果并通知同步和异步订阅者，然后执行延迟的 SDK Start/End。时长使用工作边界的时间戳，follower link 只指向已创建的 load span。被 loader 调用的公共 eager span 在发布前只传播 loader 上下文，避免在 SDK 回调期间等待同一个 flight。同步 caller 遇到 async leader 时可独立加载，以避免等待自己的 executor。

CXX 将捕获快照时的异常转换为 Result。Talon 的可选 recording 依赖包含 Rust OTel 类型，provider、exporter 和完成队列仍由 C++ 宿主持有。没有新增公开 C 业务 ABI，FFI 导出表保持现有范围。

格式层使用 `storage.format.read` 表示包含 I/O 等待的操作 wall time。只有能隔离真实解码/物化边界时才适合命名 `decode_materialize`；当前未提供精确 codec CPU 时间。并行 spans 会重叠，不能将 duration 相加作为端到端延迟，也不能用总耗时减 I/O 时长推导解码 CPU。

## 缓存、采样与观测配置

metadata singleflight 中 leader 记录一次实际 load/I/O；每个 follower 在自己的 trace 记录 wait，并在可获得 leader SpanContext 时附加 link。不能把同一次物理 I/O 复制为多个请求的子操作。leader context 只保存在在途加载状态，不进入长期缓存条目。

成功缓存的 metadata、Reader、文件句柄不保存请求 parent。后台预热从宿主传入独立 parent，后续请求只记录自身命中/等待。

默认只为有效父上下文创建操作链；follow-parent 采样由宿主 provider 决定。未记录时避免构造昂贵属性和逐请求日志。tracing 禁用后的成本及未采样传播的必要成本分别测量，不承诺未经基准验证的零开销。

`io_spans=false` 抑制细粒度逻辑 I/O 和 backend spans，保留操作及汇总。`max_spans_per_operation` 包含操作本身，最小有效值为 1。达到预算后复用父上下文，保留 `storage.spans.dropped` 以及根操作的 `storage.io.reads`、`storage.io.requested_bytes`、`storage.io.returned_bytes`。预算由一次操作的所有并行任务共享。

字节仅在逻辑文件层计数，backend span 不再累计字节；不能把根汇总与子 span 的字节重复相加。批量读取记录一个逻辑 span，返回字节为实际完成结果之和。短读记录实际字节，不擅自把合法 EOF 变成错误；原有 FFI 对短读的错误判定保持不变。

固定属性包括 `storage.operation`、`storage.format`、`storage.backend`、cache 状态、offset、请求/返回字节和 range_count。错误仅导出分类及已有扩展状态的 retryable，不导出原错误消息、对象路径、凭证、签名 URL、查询或数据。

## 实现位置与局部优化

| 位置 | 职责 |
| --- | --- |
| `cpp/src/tracing/` | context、span 生命周期及文件 wrapper |
| `cpp/src/reader.cpp`、`cpp/src/format/column_group*reader.cpp` | 操作入口、任务传播及结果组装 |
| `cpp/src/format/format_reader_cache.cpp` | singleflight lookup/wait/load 与 link |
| `cpp/src/format/parquet/`、`cpp/src/format/vortex/` | Arrow executor、格式及原生异步完成 |
| `cpp/src/filesystem/s3/s3_filesystem.cpp` | CRT async head/get 请求完成 |
| `cpp/src/format/bridge/rust/`、`cpp/src/ffi/filesystem_c.cpp` | Tokio/CXX/反向 FFI 的上下文与生命周期 |
| `cpp/test/tracing/tracing_test.cpp`、`cpp/benchmark/` | 回归测试和基准入口 |

`6966d49` 已消除无上下文时多余的完成 continuation、属性设置与 Folly TLS 查询，将 Rust future 的内部 pin 从额外 heap allocation 改为 wrapper 内 pin。`fb59cbf` 的后续优化如下：

- 文件读取及 Run/RunAsync 使用 `HasContext()` 判断当前上下文，避免仅检查空值时构造 owning shared_ptr；文件同步/异步读取的 recording 部分单独放入不内联的函数，缩小关闭路径的栈帧。
- 子操作在分配 SpanState 前检查 null provider、I/O 开关和 span 预算；根操作仍捕获固定配置，保留后续注入 provider 时的行为。
- SpanState 首次启动完成后用 release/acquire 标志发布 span 指针或禁用决定，后续 Start 不再重复取 mutex。标志放在现有 bool 字段旁的 padding 中；仍保留首次启动和结束的互斥保护。
- metadata 无上下文时不分配 leader OperationTrace；无上下文 follower 直接等待已有结果。带 tracing 的 follower 可等待未带 tracing 的 leader，此时不创建无效 link。
- Rust capture 的 opaque handle 直接持有 immutable Context；attachment 的私有派生对象直接持有 ContextScope，删除两处独立 Impl 分配。CXX 函数签名及 Rust 侧调度行为保持原有约定。

上述历史优化未实施 scope 复用、跳过所有未采样子 span，以及 executor 重复装箱修复。其他 RequestContext key 的隔离、空上下文遮蔽和宿主 sampler 的决策继续由现有路径保障。

### 关闭路径后续修复

- null provider 的操作只保存带 parent 的不可变 disabled Context，不分配 SpanState、Budget 或 span mutex；后续注入 provider 不会改变该操作的关闭状态。
- disabled 文件读取不安装完成 observer、批量 Completion 或更新 I/O 汇总计数。启用请求仅关闭 I/O spans 或耗尽 span 预算时，仍保留根操作的 I/O 汇总。
- 未启用 tracing 时，`RunAsync` 直接返回原 Future。Folly 继续传播 RequestContext。
- Vortex Executor 直接向 Tokio 提交泛型 tracing wrapper，移除对已装箱 future/task 的第二次装箱；profiling labels、CPU/阻塞池选择和 AbortHandle 行为与锁定 Vortex 版本一致。使用现有依赖图中的 custom-labels，没有升级第三方版本。
- Vortex 文件读写调用端删除重复 `bind`，由 Executor 统一 capture/attach。空 snapshot 的遮蔽与恢复仍在每次 poll/task 内执行。

2026-09-10 容器验证：筛选 C++ 测试 341 通过、69 条件跳过，其中 tracing 33 通过；C FFI 83 通过；error-handling ratchet 通过，throw 计数保持 21。新增回归检查 disabled ready Future、同步/ready/deferred 异常、未完成 I/O 不持有 tracing callback context，以及被抑制 I/O span 的根汇总。

独立 Rust 探针直接编译当前 `storage_tracing.rs`，链接实际 C++/Folly tracing 桥接库，验证空/有效 parent 在 Pending、Ready 和 Rust unwind 后的遮蔽与恢复，CPU 与 blocking pool 的线程归属、profiling labels 继承、任务取消及后续任务正常执行。该探针通过；它复用 ASAN 功能构建，不作为计时结果。

另用相同 Release 工具链和依赖，独立编译 `80cccd0` 与修复后 runtime 源码进行 C++ new 计数。每操作包含一个根操作和四个同步子操作；带 parent 模式包括一次 `AttachParent`，tracestate 为空。异步根返回 ready SemiFuture。预热 100 次后计数 1,000 次：

| 模式 | C++ new 次数：修复前 → 后 | 请求字节：修复前 → 后 |
| --- | ---: | ---: |
| 无 parent/provider，同步根 | 0 → 0 | 0 → 0 |
| 无 parent/provider，异步根 | 1 → 1 | 160 → 160 |
| 有 parent、null provider，同步根 | 33 → 31 | 2,232 → 1,992 |
| 有 parent、null provider，异步根 | 48 → 32 | 5,408 → 2,152 |

该探针只衡量 C++ runtime 的分配，包含业务 Future 自身分配；不代表完整 Reader、Rust 分配、RSS 或延迟改善，也不是相对 tracing 引入前的性能验收。源码、构建脚本和原始结果保存在 `/tmp/storage-otel-fix-20260910/`；功能验证日志位于同一目录。

## 覆盖边界与待验收项

- 本次没有 Milvus checkout 改动，也没有更改 Milvus 锁定的 Storage 版本。跨仓库部署和对象存储故障联调仍待完成。
- backend request spans 当前覆盖 CRT async head/get；其他 provider、同步 SDK 的内部重试、Talon 远程服务内部仍只有逻辑层/外层 span，不能据此宣称网络请求全部可见。
- Lance 读取路径的专用 OpenTelemetry 埋点暂缓接入。
- Vortex 使用 Storage 提供的 runtime adapter 的子任务已接入。Iceberg/Paimon 等第三方自行 spawn 的任务、外部 Arrow executor 和引擎内部 codec spans 不自动继承；未替换全局 OTel TLS，也没有安装第三方引擎 hook。
- 已有 API 不提供完整取消桥接；丢弃 Future 不表示远程或 Tokio 工作已取消。
- Python 构建的现有 FFI-only 符号策略保持不变；本公共 provider 接口是常规 C++ 宿主接口，不是 Python/Rust 可直接传递的稳定 ABI。

跨仓库部署需在 Milvus 实际锁定的 Storage 依赖版本上验证；本地 checkout 的功能不代表已部署。后续联调仍需覆盖对象存储故障、网络 exporter、生产并发、真实取消及尾延迟，不能仅凭外层 span 成功就认定引擎内部追踪完整。

## 构建与功能验证

所有编译、格式化和测试均在 `storage-tracing-dev` 开发容器中执行，镜像为 `milvusdb/milvus-env:ubuntu22.04-20260714-c135601`。按要求将 `/data/yuruiz/milvus/.docker/amd64-ubuntu22.04-conan2` 挂到 `/root/.conan2`，另挂载当前构建使用的依赖缓存。功能构建开启 ASAN、coverage、FIU，默认关闭 CRT；性能测量另用独立 Release 构建。

以下命令在开发容器内执行。不同源码树共享 Cargo target 时的根 crate 清理要求见后文“性能验证方法”。

```sh
cmake --build cpp/build/Release --target milvus_test Test_FFI tracing_benchmark -j 6
cd cpp
. build/Release/generators/conanrun.sh
export ASAN_OPTIONS=detect_leaks=0
build/Release/test/milvus_test --gtest_filter='StorageTracingTest.*:FollyArrowExecutorTest.*:*APIWriterReaderTest*:*FormatReaderMetadataCacheParamTest*:*FormatReaderTest*:*LocalFileSystem*:*CloudFSMetrics*-*ParquetOpenAsyncIsLazyAndSupportsThreadedExecutor*'
build/Release/test/Test_FFI
```

各阶段测试范围不同，以下数量分别记录，不能相加或当作一次全量测试：

| 阶段 | C++ 通过 / 条件跳过 | tracing 通过 | C FFI 通过 |
| --- | ---: | ---: | ---: |
| 初次接入 | 325 / 69 | 17 | 83 |
| 初期修复、强制重编 Rust bridge 后 | 329 / 69 | 21 | 83 |
| 局部优化 `fb59cbf` | 334 / 69 | 26 | 83 |
| 上游合并 `8ecbf49`，增加 Lance 测试范围 | 397 / 76 | 26 | 83 |
| 异常修复 `14dc509`，上述命令的筛选范围 | 337 / 69 | 29 | 83 |

`14dc509` 新增同步异常、延迟执行异常和文件提交异常回归，检查失败结果、批量 Future 完成数量及 span 正常结束。error-handling ratchet 对比上游 baseline 通过，throw 数量为 21，未修改规则或 baseline。C++ clang-format 18、Rust rustfmt（涉及 Rust 改动时）和 `git diff --check` 已通过。

测试覆盖 parent 隔离/嵌套/fiber 恢复、provider 快照/未采样传播、惰性 Future、完成竞争、native Future 丢弃/同步完成、I/O 重载与开关、Arrow 跨线程提交、singleflight link、共享 Reader 的 Parquet/Vortex 并发，以及错误分类与敏感消息不导出。

初次接入时另有编译覆盖：Rust bridge 的 `s3-crt-async` feature 编译，以及 C++ CRT 源文件在 AWS SDK 1.11.842 头文件下的条件路径语法编译。后者不是完整 CRT 链接或真实 S3 请求测试。

当前环境的 `ParquetOpenAsyncIsLazyAndSupportsThreadedExecutor` 参数化用例被排除：组合运行会崩溃，不含任何 Storage tracing 代码的独立探针确认，头文件给出的 `sizeof(folly::ThreadedExecutor)` 为 256，而预编译构造函数写到对象起始位置之后的第 415 字节。预编译依赖使用 GCC 14，容器编译器是 GCC 12；已确认对象布局不一致，尚未确定造成布局差异的全部编译选项。需在依赖与编译环境一致后复验，不能将本次筛选回归等同于全量通过。

### 2026-09-15 结果观测与通用接口验证

基于 `4b45ee7` 的本地改动，在 `storage-tracing-dev` 容器内验证，继续使用既有 Conan 缓存和 Arrow/OTel 依赖。`milvus_test`、`Test_FFI`、`tracing_benchmark`、`telemetry_read_benchmark` 均完成编译。

- `StorageTracingTest.*`：40/40 通过。覆盖真实 Reader 同步/异步校验失败、异常原样传播、属性采样、延迟属性/links 所有权、parent 信息保留、scope 恢复、故障注入和 metadata flight 重试进展。
- 读取与缓存筛选回归：308 通过、69 条件跳过，377 项运行；filter 为 `FollyArrowExecutorTest.*:*APIWriterReaderTest*:*FormatReaderMetadataCacheParamTest*:*FormatReaderTest*:*LocalFileSystem*:*CloudFSMetrics*-*ParquetOpenAsyncIsLazyAndSupportsThreadedExecutor*`。仍排除前述已有 Folly ThreadedExecutor ABI 不一致用例，这不是全量测试通过。
- C FFI：83/83 通过。
- 改动 C++ 文件经 clang-format 18 检查；error-handling ratchet 通过，库中 throw 数量仍为 21；未提高 baseline。

运行测试前使用 `source cpp/build/Release/generators/conanrun.sh`，测试设置 `ASAN_OPTIONS=detect_leaks=0`，coverage 写入独立 `/tmp/storage-tracing-parts12-*-gcov` 路径。运行入口为 `cpp/build/Release/test/milvus_test --gtest_filter=...` 和 `cpp/build/Release/test/Test_FFI`。

原始日志：`/tmp/storage-tracing-parts12-build5.log`（四个 targets）、`/tmp/storage-tracing-parts12-build-final.log`（修正持续 FIU 测试后的测试重编译）、`/tmp/storage-tracing-parts12-tests-final.log`、`/tmp/storage-tracing-parts12-regression.log`、`/tmp/storage-tracing-parts12-ffi.log`。本轮没有重测性能矩阵，benchmark 编译通过不构成性能无回退结论。

### 2026-09-21 审阅修复验证

使用 `wt-build` 的 milvus-storage 开发镜像，在独立验证 worktree 中保留 `WITH_TALON=ON`、`USE_ASAN=False` 构建配置。源码、临时文件、缓存和输出均位于 `/data/yuruiz`。

- `StorageTracingTest.*` 覆盖新增的 native 完成与丢弃的线程归属、完成竞争、缺少完成队列、未知大小的 Parquet HEAD、诊断分类等回归。
- C FFI：83 项、0 失败，其中云端条件写用例在本地环境跳过；改动 C++ 源文件的 clang-tidy 14、clang-format 18、相关 Rust 文件的 rustfmt、error-handling ratchet 和 diff 检查通过。

这些结果是本地文件系统与受控回调验证，不包含真实 S3/CRT 请求、远端 CI 或性能回归验收。复现入口为 `milvus_test --gtest_filter=StorageTracingTest.*`及 `Test_FFI`。

### 功能验证证据

以下 `/tmp` 路径是当时验证机器上的原始记录，不是仓库分发文件：

- 初次接入：`/tmp/storage-tracing-build-confirm.log`、`/tmp/storage-tracing-regression-final.log`、`/tmp/storage-tracing-ffi-final.log`。Folly ABI 独立探针：`/tmp/storage-threaded-probe.cpp`、`/tmp/storage-threaded-probe.log`。
- 初期修复：`/tmp/storage-telemetry-perf-20260909/optimized-tests-verified.log`、`optimized-ffi.log`。
- 局部优化：`/tmp/storage-telemetry-opt-6966d49/` 下 `tests-build.log`、`tests.log`、`ffi.log`、`release-build.log`、`inputs.json`。
- 上游合并：同一优化目录下 `merge-build.log`、`merge-tests.log`、`merge-ffi.log`。构建期间容器曾以 137 退出，恢复后完成增量构建和测试。
- 异常修复：`/tmp/storage-ratchet-build-verified.log`、`/tmp/storage-ratchet-tests.log`、`/tmp/storage-ratchet-ffi.log`。

## 性能验证方法

### 验收口径

比较引入 Telemetry 之前的 Storage 与当前工作树，主要验收场景是未注入 parent/provider 的默认路径。另行测量有 parent 但无 provider、未采样、已采样三种模式，不能把它们混入默认关闭模式的结果。

“未发现回退”需要配对测量和足够窄的置信区间支持，单次更快或差异不显著都不能证明零开销。脚本中的 2% 是测量灵敏度边界，不是用户同意的回退额度。置信区间跨过该边界时结果为 `inconclusive`；区间下界大于 0 时标记 `detected_regression`。区间为各场景各自的 95% 区间，并非整个测试矩阵的同时置信区间。

### 测量对象

- 基线：`43b7793406136208928ad20dc1596b510c7b629a`，仅添加同一份 benchmark harness 和对应 CMake target。
- 被测版本：当时包含 Telemetry 及初期修复的工作树快照（提交前测量），不是本文最新 head；每次运行保存 executable 和实际构建目录下 shared library 的 SHA-256。后续局部优化另以 `6966d49` 为基线。
- 独立 Release 构建：`WITH_ASAN=OFF`、`WITH_UT=OFF`、`WITH_FIU=OFF`、`WITH_TALON=OFF`、`WITH_BENCHMARK=ON`，无 coverage flags。不使用已有 ASAN/coverage 构建的性能数据。
- 开发容器：`milvusdb/milvus-env:ubuntu22.04-20260714-c135601`，按验证约定挂载 Conan 缓存；两版本使用相同工具链与依赖。
- CPU：Xeon Gold 6338；固定亲和性 `8,9`，Storage/Tokio/benchmark executor 各配置两个 worker。系统使用 `ondemand` 调频，未修改宿主调频策略，仍存在共享机器噪声。
- 数据：同一批固定种子的 65,536 行，`int64 id`、`float64 value`、32 维 `float32` 向量；Parquet/Vortex 各一个 column group。基线生成一次，所有版本复用同一文件与 manifest，记录数据 SHA-256。
- 25 个场景：两种格式的同步/异步 take（64/1,024 行，metadata 冷/热）、完整扫描、同步/异步 chunk 读取，以及 64/4,096/65,536 字节本地 `ReadAt`。
- metadata 冷表示每次创建 Reader/cache；文件数据已在 OS page cache 中，不代表冷磁盘。测试检查 take 返回 ID/顺序及 chunk 行数一致。
- 主指标：每操作 wall time 和整个进程的 CPU time；配对比值取几何均值，并计算 log-ratio 的 Student t 区间。进程峰值 RSS 单独保存，不等于每操作分配量。
- 已采样模式使用容量为 1 的内存 exporter 与 `SimpleSpanProcessor`，包括本地 span 构造/处理成本，不包括网络导出。

这些历史模式不传 native completion queue，未测量 native span 和 drain 的开销。模式 0 的进程从未调用 `AttachParent`；不代表启用过 tracing 后再次关闭的所有历史状态。模式 1/2/3 在每次操作外建立 parent scope，其耗时计入操作，因此小块 `ReadAt` 也包含每次注入 parent 的成本。

### 可复现入口

源码为 `cpp/benchmark/benchmark_telemetry_read.cpp`，运行器为 `cpp/benchmark/run_telemetry_comparison.py`。所有构建、格式化和执行命令均须在开发容器内运行。

当前版构建 `telemetry_read_benchmark` target；基线也编译同一 harness，但将 target 的 `STORAGE_TELEMETRY_BENCHMARK` 定义替换为 `OPENTELEMETRY_STL_VERSION=2017`，不编译宿主 tracing 接入代码。将数据目录路径传给 `STORAGE_BENCH_DATA`，仅首次用基线可执行文件设置 `STORAGE_BENCH_PREPARE=1` 生成数据。

不要在不同源码树之间直接复用根 crate 的 Cargo 编译结果。本次隔离构建共享了 Rust 依赖缓存，切换源码前必须执行以下定向清理，再构建对应 CMake target，并检查日志中的 `Compiling rust-bridge` 源码路径。仅复用第三方依赖，保存各版本单独链接的库；两个构建不得同时运行。

```sh
cargo clean --manifest-path "$SOURCE/cpp/src/format/bridge/rust/Cargo.toml" \
  --target-dir "$CARGO_TARGET" --release \
  --target x86_64-unknown-linux-gnu -p rust-bridge
cmake --build "$BUILD" --target telemetry_read_benchmark -j8

. cpp/build/Release/generators/conanrun.sh
python3 cpp/benchmark/run_telemetry_comparison.py \
  --baseline "$BASELINE_BUILD/benchmark/telemetry_read_benchmark" \
  --current "$CURRENT_BUILD/benchmark/telemetry_read_benchmark" \
  --data "$DATA" --output "$NEW_OUTPUT" \
  --pairs 7 --seconds 0.35 --warmup 0.3 --casewise --cpus 8,9 --mode 0
```

`--output` 必须是新目录，避免覆盖历史证据。模式 `0/1/2/3` 分别为无 parent/provider、有 parent 无 provider、未采样、采样。每个场景紧邻执行七对 AB/BA，避免先跑完一个版本再跑另一个版本的长时间漂移。`inputs.json` 保存输入，逐次 `.json/.log/.resources.json` 保存原始记录，`pairs.json` 保存配对，`summary.json` 保存统计。

自动验收可加 `--require-no-regression`：任一场景的 wall/CPU 结果检测到回退，或置信区间仍不足以排除超出灵敏度边界的回退，保存结果后返回非零退出码。它不会把高噪声的“不显著”当作通过。

### 早期记录与排除项

原始构建、输入和运行记录保存在 `/tmp/storage-telemetry-perf-20260909`。早期 `initial-disabled-v1` 至 `v5` 均排除：前几次有 harness 错误，v5 虽运行完成但复用了错误的 Rust 桥接产物；原因记录在 `INVALID-EARLY-RUNS.md`，原始记录保留。

引入前后完整矩阵的无回退验收尚未完成。以下局部优化结果以已含 Telemetry 的 `6966d49` 为基线；不代表相对引入前基线 `43b7793` 的结果。本地读取不能外推到 S3/Talon、网络 exporter、生产并发或 p95/p99 尾延迟。

## 局部优化测量结果

本节比较 `6966d49` 与局部优化版本 `fb59cbf`，原始输入、源码指纹及数据位于 `/tmp/storage-telemetry-opt-6966d49`，后文相对证据路径均以该目录为根。

测量早于上游合并 `8ecbf49` 与异常修复 `14dc509`，未重新测量这些后续版本，不能用本节数据宣称最新 head 已通过性能验收。

### 分配与 jemalloc 实际占用

前后均为独立 Release `-O3` 构建，关闭 ASAN/coverage/FIU，使用同一 Conan 依赖和同一份 `libjemalloc_pic.a`。计时与 C++ new 计数使用分别编译的探针；表中请求字节不等于 RSS 或 jemalloc active/resident。

| 探针 | C++ new 次数：优化前 → 后 | 请求字节：优化前 → 后 |
| --- | ---: | ---: |
| 有 parent、null provider，根操作及 4 个子操作 | 27 → 23 | 2,576 → 1,776 |
| 未采样，根操作及 4 个子操作 | 51 → 51 | 3,656 → 3,656 |
| 采样，根操作及 4 个子操作 | 79 → 79 | 6,268 → 6,268 |
| 有 parent，Rust capture + attach | 8 → 6 | 384 → 352 |
| 无 parent 的文件读取 | 0 → 0 | 0 → 0 |

另用 jemalloc `stats.allocated/active/resident` 测量同时持有 50,000 个 Rust Context handle 的占用：vector 预先 reserve，读取统计前 flush 当前线程 tcache 并更新 epoch。5 轮中首轮各有 1,952 B 的惰性初始化；后 4 轮结果稳定：

| 统计增量 | 优化前 | 优化后 |
| --- | ---: | ---: |
| 持有期间 allocated | 3,200,000 B | 1,600,000 B |
| 持有期间 active | 3,186,688 B | 1,585,152 B |
| 释放后 allocated | 0 B | 0 B |

该固定 handle 场景的 allocated 减少 50%。resident 受 allocator 保留页影响，不能据此推导整个服务 RSS 或完整读取请求下降 50%。原始数据：`probes/before-heap.json`、`probes/after-heap.json`；源码 `probes/heap.cpp`。

### 时间对照

运行相同探针、同一数据，固定 CPU 8、每个进程预热 300 ms。5 对前后进程按 AB/BA 交替；每进程内部重复测量，使用进程内中位数计算配对 log-ratio 的 95% Student t 区间。系统仍是 ondemand 调频，因此保留全部原始数据和不确定结果。

| 场景 | 耗时配对变化 | 95% 区间 |
| --- | ---: | --- |
| 无 parent，根操作及 4 个子操作 | -25.3% | -38.3%～-9.6% |
| 有 parent、null provider，根操作及 4 个子操作 | -12.9% | -16.6%～-9.0% |
| 未采样，根操作及 4 个子操作 | -7.0% | -17.0%～+4.2% |
| 采样，根操作及 4 个子操作 | -2.6% | -6.2%～+1.1% |
| 已启动 span，再次 Start，null provider | -72.5% | -76.3%～-68.1% |
| 已启动 span，再次 Start，未采样 | -55.8% | -60.6%～-50.3% |
| 已启动 span，再次 Start，采样 | -57.8% | -67.0%～-46.2% |

未采样/采样根操作整体改善未达到统计显著；文件微基准也不能确认整体提速。上述小操作结果不能直接外推为 Reader 吞吐提升。汇总为 `probes/summary.json`，原始数据、探针和构建/运行脚本保存在 `probes/`。

### 端到端读取

同一批 Parquet/Vortex 文件，固定 CPU 8,9，7 对 AB/BA，每次最小测量 0.35 s、预热 0.25 s；模式为默认无 parent/provider。六个代表性场景的 wall time 如下，CPU 指标的判定一致：

| 场景 | 配对变化 | 95% 区间 | 结论 |
| --- | ---: | --- | --- |
| Parquet 同步 take 64，冷 metadata | -5.17% | -16.19%～+7.31% | 不确定 |
| Parquet 异步 take 1024，热 metadata | -2.69% | -10.44%～+5.74% | 不确定 |
| Vortex 同步 take 64，冷 metadata | -9.74% | -23.14%～+5.99% | 不确定 |
| Vortex 异步 take 64，热 metadata | -1.98% | -5.01%～+1.15% | 区间上界低于 2% 灵敏度边界 |
| 本地 ReadAt 64 B | +0.22% | -1.30%～+1.77% | 区间上界低于 2% 灵敏度边界 |
| 本地 ReadAt 4 KiB | -1.14% | -2.73%～+0.49% | 区间上界低于 2% 灵敏度边界 |

六项均未检出统计显著回退，但三项仍无法排除超过 2% 的回退，因此不能给出全面“无回退”结论。2% 是测量灵敏度边界，不是用户允许的回退额度。相对 Telemetry 引入前版本的零回退验收仍未完成；剩余问题需要固定频率、可 profiling 的环境，不能用多次噪声测量挑选有利结果。

复现入口仍为 `cpp/benchmark/run_telemetry_comparison.py`。本轮输入与所有原始记录见 `end-to-end/inputs.json`、`end-to-end/pairs.json`、`end-to-end/summary.json`。

## 历史 helper 微基准

`tracing_benchmark` 比较无 parent/provider、有效 parent + null provider、未采样和采样四种模式。它只测量作用域及四个子操作，不代表完整读取；默认关闭路径的快路径也不能替代性能验证。以下保留初次接入的历史记录，不能用于评价后续优化版本。

基准命令：`tracing_benchmark --benchmark_filter=BM_StorageTracing --benchmark_min_time=0.1s --benchmark_repetitions=3 --benchmark_out=/tmp/storage-tracing-benchmark.json --benchmark_out_format=json`。2026-09-09 三次测量的 wall time 中位数如下（每次包含 parent scope 及四个子操作）：

| 模式 | ns/operation |
| --- | ---: |
| 无 parent/provider | 1,584 |
| 有 parent、null provider | 19,826 |
| 未采样 parent | 34,884 |
| 采样 parent | 53,605 |

这些数值来自开启 ASAN/coverage 且启用 CPU scaling 的验证环境，仅用于本实现四种模式的成本对照，不能作为生产吞吐或尾延迟承诺。原始结果保存在 `/tmp/storage-tracing-benchmark.json`。

## 参考

- [当前异步读取设计](async-read-design.md)
- [OTel instrumentation scope](https://opentelemetry.io/docs/concepts/instrumentation-scope/)
- [OTel C++ instrumentation](https://opentelemetry.io/docs/languages/cpp/instrumentation/)
- [OTel tracing SDK](https://opentelemetry.io/docs/specs/otel/trace/sdk/)
- [Folly RequestContext](https://github.com/facebook/folly/blob/main/folly/io/async/Request.h)
- [Folly fiber 调度](https://github.com/facebook/folly/blob/main/folly/fibers/FiberManagerInternal-inl.h)
- [Rust tracing 的异步使用限制](https://docs.rs/tracing/latest/tracing/struct.Span.html)

参考上游 main/latest 仅解释机制，实现与验收以实际锁定依赖版本为准。
