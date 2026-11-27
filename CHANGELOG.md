# Changelog

本文件记录 `onnx-reduce` 的主要架构演进、性能优化、新增能力与缺陷修复。
格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [Unreleased] - dev

### Added
- **批量旁路与批量可选属性简化**（[src/onnx_reduce/passes/candidates.py](src/onnx_reduce/passes/candidates.py)、[src/onnx_reduce/passes/rewrite.py](src/onnx_reduce/passes/rewrite.py)）：
  - `BypassNodesPass` 在单点旁路前增加基于 `deletion_groups` 的粗到细批量旁路（`size >= 2`，按节点索引降序合并执行并附带 `CleanupGraph` 清理无用权重/输入）；批量选点自动跳过已知 dtype/shape 不匹配的算子并优先沿非权重数据流输入旁路。
  - `SimplifyAttributesPass` 增加粗到细批量删除可选属性（`size >= 2`），将大量无关可选属性的消除从 $O(k)$ 降至 $O(\log k)$ 次接受；两者均实现 `StagedPass`。
- **首尾区间提取、锚点锥体/因果切片与常量边界提升**（[src/onnx_reduce/passes/extract.py](src/onnx_reduce/passes/extract.py)、[src/onnx_reduce/model/operations/extraction.py](src/onnx_reduce/model/operations/extraction.py)、[src/onnx_reduce/model/operations/constant_shapes.py](src/onnx_reduce/model/operations/constant_shapes.py)）：
  - `ExtractNodesPass` 在首轮二分之后增加 $O(\log N)$ 首尾裁剪区间与有界稀有锚点依赖锥、稀有算子对及因果连接切片，可在 DCE 后端下快速隔离跨中点或多分支触发子图。
  - 扩展常量边界求值至 `Pad`、`Resize`、`Unsqueeze`、`Squeeze`、`Gather`、`Clip` 等算子的标量/一维整型参数；新增 `ExtractNodes(..., promote_constants=True)` 变体，可将小规模具体形状输入（≤64 元素）提升为零值常量 initializer，支持常量折叠类编译器故障隔离。
- **`DeleteNodesPass` 补集方向与 `CompactFragmentsPass` 同形状锚点放宽**（[src/onnx_reduce/passes/delete_nodes.py](src/onnx_reduce/passes/delete_nodes.py)、[src/onnx_reduce/passes/compact.py](src/onnx_reduce/passes/compact.py)）：
  - `DeleteNodesPass` 补充 Zeller ddmin 补集（仅保留块）方向。
  - `CompactFragmentsPass` 在全同形状的多输入/带属性图中回退至稀有算子锚点，避免空跑。
- **常驻 Worker 判定模式（`--persistent-worker` / `PersistentWorkerRunner`）**：
  - 新增 [src/onnx_reduce/failure_check/worker.py](src/onnx_reduce/failure_check/worker.py)，支持通过 stdin/stdout JSON-lines 协议（`{"model": path}` → `{"returncode": int, "stdout": str, "stderr": str}`）复用常驻后端进程，避免每次候选判定重复支付 Python / 编译器前端 / 动态库冷启动开销。
  - 每个并发判定线程独立持有带 POSIX 进程组隔离的常驻进程；遇到超时、取消、进程崩溃或畸形响应时自动终止进程组并在下次判定拉起新进程，完整保留日志截断与 `evaluations.jsonl` 证据。
  - 仅在启用 `persistent_worker=True` 时向 `task.json` 写入该字段，保持与历史运行目录（`--finalize-from`）的兼容。
- **拒绝候选文件自动清理开关（`--cleanup-rejected-candidates` / `ExecutionConfig.cleanup_rejected_candidates`）**：
  - 启用后在候选判定完成（未接受或被并行丢弃）时自动删除 `run-*/candidates/*/model.onnx` 及空目录，保留 `checkpoint/`、最终交付模型与所有 JSONL 日志证据，避免大模型长程缩减触发临时磁盘配额耗尽。
- **分阶段区域搜索支持活跃子图提取（`extract` 方向）**：
  - [StagedScheduler](src/onnx_reduce/search/staged.py) 的 `regions` 阶段在 `delete` 与 `keep` 之外增加基于 `ExtractNodes` 的 `extract` 候选（[src/onnx_reduce/search/regions.py](src/onnx_reduce/search/regions.py)），使模块标注与无分叉链区域在带死代码消除（DCE）的真实编译器后端下也能直接命中。
- **扩展常量 Shape 边界求值与局部张量缩维**：
  - [src/onnx_reduce/model/operations/constant_shapes.py](src/onnx_reduce/model/operations/constant_shapes.py) 将有界常量求值扩展至 `Div`、`Concat`、`Gather`、`Slice`、`Unsqueeze`、`Squeeze`、`Cast`、`Range` 与静态 `Shape`（保留元素数/深度/节点数上限与 `Range` 预检）；[src/onnx_reduce/model/operations/extraction.py](src/onnx_reduce/model/operations/extraction.py) 与 [src/onnx_reduce/passes/extract.py](src/onnx_reduce/passes/extract.py) 同步支持 `Tile`、`Slice`、`ConstantOfShape` 的 shape 边界物化。
  - [src/onnx_reduce/model/operations/local_tensors.py](src/onnx_reduce/model/operations/local_tensors.py) 支持 3D/4D batched `MatMul` 局部收缩轴协调缩维，不再局限于 2D `MatMul`。

### Performance
- **非重启轮转调度与扩展并行前瞻**（[src/onnx_reduce/search/legacy.py](src/onnx_reduce/search/legacy.py)、[src/onnx_reduce/search/stateful.py](src/onnx_reduce/search/stateful.py)、[src/onnx_reduce/search/staged.py](src/onnx_reduce/search/staged.py)）：
  - `LegacyScheduler` 接受候选后不再跳回首个 pass 重启，而是停留在当前 pass 原地继续并循环轮转直至完整扫描无进展，消除接受放大效应并保持固定点语义与并发确定性。
  - `StatefulScheduler` 全程启用 `allows_check_lookahead = True`（接受时通过游标状态和区域身份确定性回退）；`StagedScheduler` 在 `regions` 与 `finalization` 阶段启用并行前瞻。
- **纯 `onnx.ModelProto` 模型层与结构成本快筛**（[src/onnx_reduce/model/adapter.py](src/onnx_reduce/model/adapter.py)、[src/onnx_reduce/model/editing.py](src/onnx_reduce/model/editing.py)、[src/onnx_reduce/model/queries.py](src/onnx_reduce/model/queries.py)、[src/onnx_reduce/model/validation.py](src/onnx_reduce/model/validation.py)、[src/onnx_reduce/runtime/candidate.py](src/onnx_reduce/runtime/candidate.py)）：
  - 将 `DeleteNodes`、`DropOutputs`、`DropInputs`、`DropInitializers` 与全部图查询统一迁移至纯 `onnx.ModelProto`，彻底移除 `onnxscript` 运行时依赖与 IR/protobuf 双表示维护；单步 `DropInitializers` 仅复制保留权重；连续非提取编辑合并至单次 `ModelProto` 拷贝。
  - `custom_domains()` 改为 `@cached_property` 且关闭校验缓存时跳过 `canonical_hash()`，避免不必要的大模型序列化与 SHA-256；`CandidateExecutor` 在 `nodes`/`tensors` 目标下对主成本严格变差的候选进行结构快筛，跳过 `_payload` 序列化。
- **消除 Protobuf 编辑与提取的冗余 IR 往返**：
  - [src/onnx_reduce/model/editing.py](src/onnx_reduce/model/editing.py) 合并连续的 protobuf 编辑序列（`BypassNode`、`DropNodeAttribute`、`ShrinkDimension`、`ResizeOperator`、`DeleteSubgraphNodes`、`CleanupGraph`）到单次 `ModelProto` 拷贝上原地执行，跳过多余的 `model.copy()` 与逐步 `ir.to_proto` / `ir.from_proto`，并对 `_extract()` 与合并后的 protobuf 编辑采用 `OnnxModel._from_snapshot()` 惰性封装。
  - [src/onnx_reduce/model/inference.py](src/onnx_reduce/model/inference.py) 直接从 `onnx.shape_inference.infer_shapes` 输出的 `GraphProto` 构造类型摘要，去除整图 `ir.from_proto` / `serialize_value` 往返。
  - [src/onnx_reduce/model/adapter.py](src/onnx_reduce/model/adapter.py) 将 `OnnxModel.cost()` 纳入 `@cached_property` 缓存体系，避免对同一不可变模型重复遍历图和计算 `tensor_elements`，并自动参与 `invalidate_derived()` 失效。
  - [src/onnx_reduce/passes/candidates.py](src/onnx_reduce/passes/candidates.py) 与 [src/onnx_reduce/model/operations/rewrites.py](src/onnx_reduce/model/operations/rewrites.py) 复用模型级 opset/function 索引并消除子图候选生成时的 `ModelProto.CopyFrom(graph)` 拷贝。
- **并行判定升级为滑动窗口与即时取消机制**：
  - [src/onnx_reduce/runtime/engine.py](src/onnx_reduce/runtime/engine.py) 将 `--check-workers` 从批次排空栅栏改为滑动窗口，持续维持最多 `workers` 个在途判定，同时严格保持调度顺序提交。
  - [src/onnx_reduce/failure_check/runner.py](src/onnx_reduce/failure_check/runner.py) 与 [src/onnx_reduce/failure_check/evaluator.py](src/onnx_reduce/failure_check/evaluator.py) 增加协作式 `cancel_event`；接受新模型后立刻向所有过期在途子进程发送取消信号并终止其进程组，消除等待慢速过期判定自然结束的墙钟浪费。
- **基准验证摘要（本机合成负载）**：
  - 200 节点图复合 protobuf 编辑（2× `BypassNode` + `CleanupGraph` + `cost()` + `canonical_hash()`）平均 **1.34 ms/次**（零 IR 往返）。
  - Python + `onnx` 判定脚本 8 次连续检查：冷启动子进程 **2.088s** → `--persistent-worker` **0.265s**（**7.88×** 加速）。

### Removed
- **精简冗余实验开关与双表示代码**：
  - 移除已证实无稳定收益的实验性开关 `--model-edit-mode`、`--history-order`、`--direction-order`、`--no-checkpoint-reuse`（及对应的 `RejectionOrder`、`EditOptions`、`ConfigurableEditingModel` 与 `domains` 缓存）。
  - 删除冗余的 `src/onnx_reduce/model/protobuf.py` 与 `pyproject.toml` 中的 `onnxscript` 依赖；统一分区生成逻辑至 `passes/groups.py`。

### Changed
- **改进 `PassRotation` 停滞判定公平性**（[src/onnx_reduce/search/rotation.py](src/onnx_reduce/search/rotation.py)）：
  - 区分本地无效/缓存拒绝（`invalid`、`edit_failed`、`not_cheaper`、缓存命中）与实际有效判定拒绝，避免高无效率 pass 在未获得真实判定机会前就被误判 `plateau`，同时保留 `limit * 8` 总拒绝安全上限确保有限终止。
- **放宽 `CompactFragmentsPass` 过保守限制**（[src/onnx_reduce/passes/compact.py](src/onnx_reduce/passes/compact.py)）：
  - 不再因全图存在任意无关控制流节点而整图放弃，改为仅跳过控制流节点及触及子图的锚点。
  - 旁路回溯达到 `max_bypasses` 上限时改为在边界截断保留有效片段，不再直接丢弃深层链的候选。
- **文档同步**：更新 [docs/usage.md](docs/usage.md) 与 [docs/architecture.md](docs/architecture.md)，补充新增 CLI 选项并修正旧版 3-pass 与主图限定描述漂移。

### Fixed
- **修复惰性快照模型在中间 IR 编辑后残留旧 `_proto_snapshot` 的缺陷**（[src/onnx_reduce/model/snapshot.py](src/onnx_reduce/model/snapshot.py)）：`invalidate_derived()` 在 `_ir_model` 存在时清空 `_proto_snapshot`，确保复合编辑中“protobuf 编辑后接 IR 编辑”始终导出最新图。
- **修复惰性快照模型对嵌套控制流子图的查询与 domain 扫描缺失**：
  - [src/onnx_reduce/model/validation.py](src/onnx_reduce/model/validation.py) 在 `_ir_model is None` 时通过 `walk_graphs()` 递归收集属性子图的自定义 domain，与 IR 路径完全一致。
  - [src/onnx_reduce/model/protobuf.py](src/onnx_reduce/model/protobuf.py) 为 `_proto_links`、`_proto_dead`、`_proto_unused` 与 `_proto_region_graph` 补齐按词法作用域处理嵌套子图外层捕获的能力。
- **清理冗余状态**：移除 [src/onnx_reduce/search/staged.py](src/onnx_reduce/search/staged.py) 中只写未读的残留字段 `_coarse_start`。

---

## [0.1.0] - Baseline

- 初始版本发布：支持基于故障判定退出码契约（`0` 通过、非零复现、`125` 无法判定）与可选正则签名的 ONNX 模型缩减器。
- 内置 11 个确定性缩减 pass：活跃子图压缩与快速探测（`compact_fragments`、`probe_fragments`）、输出与无用资源批量清理（`drop_outputs`、`remove_unused`）、局部/全局张量缩维（`shrink_tensors`）、ddmin 节点删除（`delete_nodes`）、旁路与可选属性简化（`bypass_nodes`、`simplify_attributes`）、递归控制流子图缩减（`reduce_subgraphs`）、有界平衡组合搜索（`combinations`）及完整活跃子图提取（`extract_nodes`，含接口保持与常量 shape 物化）。
- 提供 `legacy`、`stateful`、`staged` 三种调度器、`nodes|bytes|tensors` 三种字典序目标、运行内有界元数据缓存、并行只读扫描（`--check-workers`）、原子 checkpoint、交付产物读回校验及独立最终复检。
