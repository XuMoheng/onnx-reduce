# Changelog — `basecase_search`

本文件记录蓝区 ONNX 缩减劣质样本主动发现与评测框架（`dev/basecase_search/`）的架构设计、能力演进、评估指标变更与缺陷修复。
格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

> **维护约定（面向 Gemini Neon 及后续开发者）**：
> - 每完成 `DESIGN.md` 中的一个交付阶段（Phase 1 / Phase 2 / Phase 3）或调整缺陷仿真规则、评分阈值与 CLI 契约，必须同步在本文件 `[Unreleased]` 或对应版本章节记录新增模块、验证命令及对当前 `onnx-reduce` 测出的基线分布摘要。
> - `basecase_search` 与 `src/onnx_reduce/` 严格保持黑盒解耦，禁止直接导入 `onnx_reduce` 内部私有搜索或模型编辑模块。

---

## [Unreleased]

---

## [0.1.0] - 2026-11-30

### Added
- **Phase 1 — Foundation Contracts, 5-Stage Compiler Oracle & Dual-Mode Proxy**:
  - `src/basecase_search/contracts.py` & `utils/onnx_tools.py`: immutable `GatePolicy`, `OracleSpec`, `SearchCase`, `EvaluationMetrics`, `ReducerSUT` protocol, and pure `ModelProto` counting/hashing utilities.
  - `src/basecase_search/oracles/` (`spec.py`, `pipeline.py`, `sanity.py`): 5-stage `CompilerEmulatorOracle` (Stage 0 `FrontendGate`, Stage 1 recursive `DCEAndConstFold`, Stage 2 `FusionAndEscape`, Stage 3 `D1`–`D7` backend predicates, Stage 4 `D8` deterministic `ReferenceEvaluator` numeric mismatch) and 3-check `verify_search_case`.
  - `src/basecase_search/runner/` (`proxy.py`, `sut_onnx_reduce.py`, `sut_ref_chop.py`): dual-mode SQLite WAL proxy (CLI + `--worker` JSON-lines with `--hard-max-calls`), `OnnxReduceSUT` (`onnx-reduce-default`, `onnx-reduce-staged`, `onnx-reduce-staged-fast`, `onnx-reduce-cursor`), `IdealBinaryChopRefSUT`, and `ExternalCommandSUT`.
  - `src/basecase_search/eval/` (`metrics.py`, `grader.py`, `report.py`): $B(V_0, V^*)$, $K_{\le 5}$, $\text{CIF}_{\text{hit}}$, $\text{CIF}_{\text{tail}}$, $\text{AURC}_{4B}$, `MicroStepRatio`, `SignatureDriftRatio`, `DuplicateCandidateRatio`, `P0`/`P1`/`P2`/`GOOD` grading, `PainScore`, and JSON/Markdown comparison reporters.
- **Phase 2 — Industrial Hosts, Stress Topologies, Homogeneous Grafting & Obfuscators**:
  - `src/basecase_search/corpus/` (`defects.py`, `stress_topos.py`, `hosts.py`, `obfuscators.py`, `grafting.py`): all 8 verified minimal defect cores (`D1`–`D8`, $1 \le V^* \le 5$), 8 scalable stress topologies (`T1`–`T8`), 5 industrial host architectures (`Host_ResNetFPN_Det`, `Host_ViT_DynamicMask`, `Host_LLM_RoPE_GQA`, `Host_ConvNeXt_QDQ`, `Host_Conformer_ControlFlow`), 7 bug-preserving obfuscators, Homogeneous Grafting Rule ($\ge 20\times$ per defect op), and `quick`/`core`/`stress` preset suites.
- **Phase 3 — Evolutionary Hunter, 4-Probe Causal Ablation, Shell Distiller & Unified CLI**:
  - `src/basecase_search/hunter/` (`ablation.py`, `distiller.py`, `evolutionary.py`): 4-probe causal ablation (`MISSING_VALUE_INFO`, `FRONTEND_IO_MASKING`, `CONST_FOLD_SWALLOW`, `FUSION_BOUNDARY_ESCAPE`, plus structural fallbacks), host scale binary-search shell distiller, self-contained `vault/<case_id>/` exporter (with executable `repro.sh`), and `PainScore`-guided tournament evolutionary hunter.
  - `src/basecase_search/cli.py`, `__main__.py`, and `README.md`: unified CLI supporting `suite`, `bench`, `hunt`, `ablate`, and `inspect`.

### Verified
- Full unit & integration test suite: **80 passed** (`tests/test_oracle_pipeline.py`: 16, `tests/test_corpus_and_graft.py`: 44, `tests/test_proxy_modes.py` + `tests/test_metrics_and_grader.py`: 13, `tests/test_hunter_and_cli.py`: 7).
- Static checks: `ruff check basecase_search/src basecase_search/tests` and `ruff format --check basecase_search/src basecase_search/tests` — **0 warnings, 33/33 files formatted**.
- Verified zero modifications under `dev/src/onnx_reduce/` and `dev/tests/`.

### Empirical Baseline on `onnx-reduce` (`dev`, `core_suite`, 36 Cases, `max_calls=300`)
- **`onnx-reduce-default`**: 7 `P0` (`P0-STUCK-LARGE`, stuck at 33–290 nodes on ViT / `T2_SHAPE_SPAGHETTI` / `T4_ZERO_VALUE_INFO`), 8 `P1` (5 `P1-LINEAR-DEGRADATION` with `MicroStepRatio` 72%–91%), 12 `P2`, 9 `GOOD`; 80.6% `<=5` rate, 5,499 total calls (7.6× ref), Mean Pain `292.2`.
- **`onnx-reduce-staged`**: 2 `P0` (`core_04_D1_T2_SHAPE` stuck at 38 nodes, `core_09_D4_T4_ZERO` stuck at 10 nodes), 11 `P1`, 4 `P2`, 19 `GOOD`; 94.4% `<=5` rate, 4,201 total calls (5.8× ref), Mean Pain `39.0`.
- **`ref-binary-chop`**: 1 `P0`, 1 `P1`, 0 `P2`, 34 `GOOD`; 97.2% `<=5` rate, Median `CIF_hit = 0.87`, Mean `AURC_4B = 0.099`, 722 total calls.
- **Causal Ablation & Evolutionary Hunt**: Confirmed `[CAUSE: FRONTEND_IO_MASKING]` (Pain drop up to +2664.7 on ViT, +1898.8 on `T2_SHAPE_SPAGHETTI`, +661.9 on `staged` `core_04`), `[CAUSE: MISSING_VALUE_INFO]` (+366.0 on `staged` `core_09`, +321.4 on ConvNeXt), `[CAUSE: DYNAMIC_SHAPE_WEB_LOCK]` (66.7% shape ops in distilled `P0_D4_T4_003`), and `[CAUSE: COARSE_CHOP_FAILURE_LINEAR_FALLBACK]` (`MicroStepRatio = 90.8%` on `core_10_D5_T5_MULTI`). Exported 6 distilled bad-case bundles with verified `repro.sh` into `output/basecase_search/vault/` and full findings into `output/basecase_search/FINDINGS_REPORT.md`.

---

## [0.1.0-design] - 2026-11-30

### Added
- **确立纯蓝区零依赖黑盒评测架构**（[DESIGN.md](DESIGN.md)）：
  - 在 `dev/basecase_search/` 下建立独立评测子系统设计规范，完全运行于蓝区（不调用 `Typhoon` 编译器、不依赖任何黄区 ONNX 样本、零网络与额外第三方包依赖，直接基于仓库 `.venv` 中的 Python >= 3.11、`onnx >= 1.23.2` 与 `numpy` 构建）。
  - 确立围绕跨网闸极简复现需求的双重评测核心：最终模型规模硬门禁（$V_{\text{final}} \le 5$）与对数级最少尝试次数（最小化外部判定调用）。
- **提出“反稀有算子捷径”与内生真值构造规范**：
  - 制定同质高频背景嫁接准则（故障核 $1 \le V^* \le 5$ 内的所有算子在宿主图中出现频次强制 $\ge 20$ 次），消除低频稀有算子探测带来的虚假高分，逼迫被测工具展现真实的跨异构阶段对数定位能力。
  - 设计 5 类工业导出风格宿主图、8 类参数化结构压力拓扑（`T1`～`T8`）及 7 种保真脏化混淆算子（覆盖 `value_info` 剥离、动态 Shape 寄生链、多分支纠缠、共享初始器高扇出、前端 IO 遮蔽雷区、控制流隐式捕获与近失诱饵块）。
- **设计五阶段硬件编译器流水线仿真判定器（`CompilerEmulatorOracle`）**：
  - 定义 `Stage 0: 前端芯片接口门禁` $\rightarrow$ `Stage 1: 递归 DCE 与有界编译期常量折叠` $\rightarrow$ `Stage 2: 模式融合与边界逃逸抑制` $\rightarrow$ `Stage 3: 后端 Layout / Tiling / 槽位谓词` $\rightarrow$ `Stage 4: 基于 ReferenceEvaluator 的确定性端到端数值越界验证` 完整流水线，并规范内置 8 类已知真值（$1 \le V^* \le 5$）标准缺陷库（`D1`～`D8`）。
- **设计双模透明拦截代理（`Oracle Proxy`）与信息论评分体系**：
  - 规定 `proxy.py` 同时支持普通子进程 CLI 模式与 `onnx-reduce --persistent-worker` JSON-lines 常驻协议，采用 SQLite WAL 保证多并发 `--check-workers` 下的调用序号与轨迹完整性。
  - 建立信息论对数基准步数 $B(V_0, V^*) = \lceil \log_2 V_0 \rceil + 2 V^*$，将达标步数膨胀率 $\text{CIF}_{\text{hit}}$ 与固定点收尾膨胀率 $\text{CIF}_{\text{tail}}$ 解耦计量，结合 $\text{AURC}_{4B}$、`MicroStepRatio`（$O(N)$ 线性退化检测）与 `SignatureDriftRatio` 定义 `P0 / P1 / P2 / GOOD` 四级自动定性矩阵。
- **设计进化对抗猎手与四探针自动因果消融机制**：
  - 定义 `PainScore` 适应度函数驱动混淆变异搜索，并设计针对 `P0/P1` 坏例的 4 项单因素自动消融重跑探针（自动确证 `MISSING_VALUE_INFO`、`FRONTEND_IO_MASKING`、`CONST_FOLD_SWALLOW`、`FUSION_BOUNDARY_ESCAPE` 等具体根因）及 `vault/` 最小外壳蒸馏复现包规范。
