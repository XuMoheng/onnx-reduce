# `basecase_search`

Blue-zone, zero-intrusion adversarial red-team & benchmark framework for evaluating ONNX model reducers (such as `onnx-reduce`) against realistic multi-stage hardware compiler failure semantics.

> **Boundary Guarantee**: `basecase_search` operates strictly as a black-box harness over `onnx-reduce`. It never imports internal `onnx_reduce` modules, never invokes external proprietary compilers, and requires only the existing `.venv` (`python >= 3.11`, `onnx >= 1.23.2`, `numpy`).

---

## Core Capabilities

1. **Synthetic Industrial Hosts & Stress Topologies (`corpus/`)**
   - **5 Industrial Host Architectures**: `Host_ResNetFPN_Det`, `Host_ViT_DynamicMask`, `Host_LLM_RoPE_GQA`, `Host_ConvNeXt_QDQ`, `Host_Conformer_ControlFlow`.
   - **8 Parameterized Stress Topologies (`T1`–`T8`)**: scalable from ~60 to 1,000+ nodes for isolating homogeneous stacks, dynamic shape webs, coupled branches, missing `value_info`, multi-slot splits, shared QDQ parameters, nested subgraphs, and decoy minefields.
   - **8 Verified Ground-Truth Defects (`D1`–`D8`)**: every case ships with a verified `ground_truth.onnx` ($1 \le V^* \le 5$ nodes) grafted under the **Homogeneous Grafting Rule** (every op type in the defect core appears $\ge 20\times$ in the host to eliminate rare-op shortcuts).
   - **7 Bug-Preserving Obfuscators**: `strip_vi`, `dynamicize_const`, `entangle_residual`, `fanout_initializer`, `inject_io_traps`, `wrap_if_branch`, `inflate_dims`.

2. **5-Stage Hardware Compiler Emulator Oracle (`oracles/`)**
   - **Stage 0 (`FrontendGate`)**: `onnx.checker` + chip IO dtype/rank/dynamic boundary gates.
   - **Stage 1 (`DCEAndConstFold`)**: recursive backward liveness across subgraphs + bounded compile-time constant folding.
   - **Stage 2 (`FusionAndEscape`)**: pattern fusion + intermediate/sink boundary-escape inhibition.
   - **Stage 3 (`BackendPredicate`)**: layout/tiling/broadcast/slot/capture predicates (`D1`–`D7`).
   - **Stage 4 (`NumericE2EVerifier`)**: deterministic `ReferenceEvaluator` numeric mismatch (`D8`).

3. **Dual-Mode SQLite WAL Transparent Proxy & Reference Baselines (`runner/`)**
   - Supports both standard per-call CLI mode and `--persistent-worker` JSON-lines mode with concurrent SQLite WAL logging.
   - Includes `OnnxReduceSUT` (`onnx-reduce-default`, `onnx-reduce-staged`, `onnx-reduce-staged-fast`, `onnx-reduce-cursor`), `IdealBinaryChopRefSUT`, and `ExternalCommandSUT`.

4. **Information-Theoretic Grading, Evolutionary Hunter & 4-Probe Causal Ablation (`eval/`, `hunter/`)**
   - Metrics: $B(V_0, V^*) = \lceil \log_2(\max(V_0, 2)) \rceil + 2 V^*$, $K_{\le 5}$, $\text{CIF}_{\text{hit}}$, $\text{CIF}_{\text{tail}}$, $\text{AURC}_{4B}$, `MicroStepRatio`, `SignatureDriftRatio`, and automatic `P0` / `P1` / `P2` / `GOOD` grading.
   - Evolutionary search maximizes `PainScore` across `(host_kind, defect_id, depth_ratio, obfuscations, scale_nodes, seed)`.
   - 4-Probe Causal Ablation (`ablation.py`) automatically confirms root causes (`MISSING_VALUE_INFO`, `FRONTEND_IO_MASKING`, `CONST_FOLD_SWALLOW`, `FUSION_BOUNDARY_ESCAPE`, or structural fallbacks).
   - Shell Distiller (`distiller.py`) binary-searches down host size and exports self-contained `vault/<case_id>/` reproducer bundles with `repro.sh`.

---

## Quick Start

All commands run from the `dev/` repository root with `PYTHONPATH="src:basecase_search/src"`.

### 1. Generate a Benchmark Suite

```bash
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search suite \
  --preset core \
  --out output/basecase_search/core_suite
```

Supported presets: `quick` (16 cases), `core` (36+ cases), `stress` (large 500–800 node graphs).

### 2. Run Benchmark & Compare Against Reference Binary Chop

```bash
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search bench \
  --suite output/basecase_search/core_suite \
  --sut onnx-reduce-default \
  --compare-ref \
  --max-calls 400 \
  --out output/basecase_search/bench_run
```

Multiple SUTs can be passed by repeating `--sut` (e.g., `--sut onnx-reduce-default --sut onnx-reduce-staged --compare-ref`).

### 3. Run Evolutionary Adversarial Hunt

```bash
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search hunt \
  --sut onnx-reduce-default \
  --generations 6 \
  --population 16 \
  --max-calls 250 \
  --vault output/basecase_search/vault
```

### 4. Run 4-Probe Causal Ablation (and Optional Shell Distillation)

```bash
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search ablate \
  --case output/basecase_search/vault/<CASE_ID> \
  --sut onnx-reduce-default \
  --max-calls 250
```

### 5. Inspect Vault Bundles

```bash
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search inspect \
  --vault output/basecase_search/vault
```

### 6. Run Self-Tests & Static Checks

```bash
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m pytest -q -p no:cacheprovider basecase_search/tests
.venv/bin/ruff check basecase_search/src basecase_search/tests
.venv/bin/ruff format --check basecase_search/src basecase_search/tests
```

---

## Initial Empirical Baseline (`core_suite`, 36 Cases, `max_calls=300`)

| SUT | P0 | P1 | P2 | GOOD | `<=5` Rate | Median `CIF_hit` | Mean `AURC_4B` | Mean Pain | Total Calls |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx-reduce-default` | 7 | 8 | 12 | 9 | 80.6% | 2.40 | 0.345 | 292.2 | 5,499 |
| `onnx-reduce-staged` | 2 | 11 | 4 | 19 | 94.4% | 4.04 | 0.361 | 39.0 | 4,201 |
| `ref-binary-chop` | 1 | 1 | 0 | 34 | 97.2% | 0.87 | 0.099 | 15.0 | 722 |

Full analysis, 4-probe causal ablation confirmations, and distilled reproducer bundles are written to `output/basecase_search/FINDINGS_REPORT.md` and `output/basecase_search/vault/`.

