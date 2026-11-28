# 离线 / 隔离环境最小复现与极简文本回传指南

当失败的 ONNX 模型位于无法直接导出的离线或隔离网络环境，而排查端只能通过**人工抄录少量文本**获取信息时，本文提供一套端到端流程：

1. 用 `onnx-reduce` 将原模型缩减到最小复现子图；
2. 验证大权重是否可替换为随机值，免去抄录权重数值；
3. 用自带的极简导出脚本将缩减模型压缩为 **5~15 行纯文本摘要**（自动缩短冗长张量名）；
4. 按失败阶段抄录最小信息包，排查端即可据此 1:1 重建等价 ONNX 并在本地复现。

本文假设已按 [README](../README.md) 完成安装，所有命令从仓库根目录执行。

---

## 一、缩减前：按报错去重，减少无效工作

批量测试出现多个失败模型时，先按「失败阶段 + 核心报错句」归类：

- 相同报错归为一类，**每类只挑节点最少或运行最快的 1 个模型**执行缩减；
- 若某批测命令对目录内第 $k$ 个模型派生随机种子（例如 `seed = base_seed + ordinal`），先从批测报告中记下该模型的实际 `seed`，单跑该模型验证复现时显式传入。

---

## 二、编写判定脚本并执行缩减

`onnx-reduce` 的 `--test` 退出码契约（详见 [使用指南](usage.md#参数与退出码契约)）：

- 退出码 `1`（或普通非零）：目标故障**仍在**（`interesting`）
- 退出码 `0`：测试通过，故障**消失**（`not_interesting`）
- 退出码 `125`：环境异常等**无法判定**（`inconclusive`）

### 1. 包装判定脚本模板（适配编译 / 运行 / 数值对比）

在仓库根目录或临时目录保存为 `check_repro.py`，将 `CMD_PREFIX` 和 `MATCH_SUBSTR` 替换为实际命令与稳定报错特征：

```python
import subprocess
import sys
import tempfile
from pathlib import Path

model_path = sys.argv[-1]

# 替换为实际后端命令，例如：
# CMD_PREFIX = ["./dev", "--profile", "release", "run", "typhoonc", "e2e"]
# EXTRA_ARGS = ["--chip", "path/to/chip.json", "--cost-model", "path/to/cost.so",
#               "--max-error", "1", "--model-timeout-seconds", "60", "--seed", "0"]
CMD_PREFIX = ["your-backend-cli"]
EXTRA_ARGS = ["--your-flags"]

# 替换为稳定错误特征（避免含路径、地址、时间戳）
# 例如 C++ 断言关键字、具体异常消息，或数值对比失败标记（如 "exceeded verification tolerances"）
MATCH_SUBSTR = "YOUR_TARGET_ERROR"

with tempfile.TemporaryDirectory(prefix="repro-") as tmpdir:
    # 若后端命令需要输出目录，可附加 ["--output-dir", tmpdir]
    cmd = [*CMD_PREFIX, model_path, *EXTRA_ARGS]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
    except OSError as exc:
        print(f"cannot execute backend: {exc}", file=sys.stderr)
        raise SystemExit(125) from exc

    out = proc.stdout
    print(out, end="")
    reproduced = proc.returncode != 0 and MATCH_SUBSTR in out
    if reproduced:
        print(f"onnx-reduce-target: {MATCH_SUBSTR}")
    raise SystemExit(1 if reproduced else 0)
```

> **提示**：
> - 先手动执行 `.venv/bin/python check_repro.py /path/to/failing.onnx && echo $?`，确认原模型输出 `onnx-reduce-target: ...` 且退出码为 `1`；再用一个正常模型确认返回 `0`。
> - 排查**数值误差**类问题时，务必在 `EXTRA_ARGS` 中固定 `--seed` 与输入采样模式，避免随机输入导致复现抖动。
> - 排查**挂起 / 超时**类问题时，对 `onnx-reduce` 附加 `--timeout <秒> --timeout-interesting`，并将 `check_repro.py` 改为直接执行后端命令（不再拦截超时）。

### 2. 执行缩减

优先缩减节点数（推荐 `staged` 分阶段搜索，大图中能快速收敛；后端支持并发时加 `--check-workers`）：

```bash
uv run --locked onnx-reduce /path/to/failing.onnx \
  --test '.venv/bin/python check_repro.py' \
  --signature-regex 'onnx-reduce-target: (.+)' \
  --scheduler staged \
  --goal complete \
  --objective nodes \
  --check-workers 4 \
  --cleanup-rejected-candidates \
  --timeout 60 \
  --time-budget-seconds 600 \
  -o results/reduced.onnx \
  --report results/report.json
```

如果缩减后节点已很少（例如 ≤ 5 个），但张量尺寸依然很大，可对 `results/reduced.onnx` 再补跑一轮张量元素缩减（有助于减小排查端复现耗时与内存）：

```bash
uv run --locked onnx-reduce results/reduced.onnx \
  --test '.venv/bin/python check_repro.py' \
  --signature-regex 'onnx-reduce-target: (.+)' \
  --objective tensors \
  --timeout 60 \
  --time-budget-seconds 180 \
  -o results/reduced_small.onnx \
  --report results/report_small.json
```

---

## 三、验证大浮点权重能否替换为随机值（免抄权重）

绝大多数编译器 / 运行时 / 精度问题不依赖真实权重数值。执行以下片段，把元素数 `> 16` 且非单一常数值的浮点权重替换为固定种子的随机张量，再验证故障是否仍在：

```bash
uv run --locked python - results/reduced.onnx results/reduced_rand.onnx <<'PY'
import sys
import numpy as np
import onnx
from onnx import numpy_helper

src, dst = sys.argv[1], sys.argv[2]
model = onnx.load(src)
rng = np.random.default_rng(0)
replaced = 0

def maybe_randomize(tensor):
    global replaced
    arr = numpy_helper.to_array(tensor)
    if arr.dtype.kind == "f" and arr.size > 16 and not np.all(arr == arr.flat[0]):
        rand_arr = rng.standard_normal(arr.shape).astype(arr.dtype)
        tensor.CopyFrom(numpy_helper.from_array(rand_arr, name=tensor.name))
        replaced += 1

for init in model.graph.initializer:
    maybe_randomize(init)
for node in model.graph.node:
    if node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value" and attr.HasField("t"):
                maybe_randomize(attr.t)

onnx.save(model, dst)
print(f"randomized {replaced} float tensor(s) -> {dst}")
PY

.venv/bin/python check_repro.py results/reduced_rand.onnx
echo "exit=$?"
```

- 若 `exit=1`（故障仍复现）：**完全无需抄录大权重数值**，在摘要中标注 `(rand)` 即可。
- 若 `exit=0`（故障消失）：说明故障依赖特定数值分布，在回传时注明原权重特征（如全 0、极小/极大值、含 `NaN`/`Inf`、稀疏等）。

---

## 四、一键导出「极简人工抄录摘要」

真实模型的张量名往往很长（如 `/model/layers.0/self_attn/q_proj/MatMul_output_0`），手打既费时又易错。下面脚本会自动：

- 将张量名重映射为 `x0..`（图输入）、`w0..`（常量）、`t0..`（中间值）、`y0..`（图输出），可选省略槽位保留为 `_`；
- 小常量（`numel <= 16` 或全等填充张量）输出精确值，大浮点权重压缩为 `(rand)`（仅在含 `NaN`/`Inf` 时附加告警）；
- 按拓扑序每行输出 1 个节点及其非空属性。

直接运行（可选传入 `--keep-names` 保留原始张量名，仅在怀疑问题与命名/重名相关时使用）：

```bash
uv run --locked python - results/reduced.onnx <<'PY'
import sys
import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, numpy_helper, shape_inference

args = sys.argv[1:]
keep_names = "--keep-names" in args
model_path = next(a for a in args if not a.startswith("--"))

model = onnx.load(model_path)
try:
    model = shape_inference.infer_shapes(model)
except Exception:
    pass

DTYPE_SHORT = {
    "float": "f32", "float32": "f32", "float16": "f16", "bfloat16": "bf16",
    "double": "f64", "float64": "f64", "float8e4m3fn": "fp8e4m3",
    "float8e5m2": "fp8e5m2", "int64": "i64", "int32": "i32", "int16": "i16",
    "int8": "i8", "uint64": "u64", "uint32": "u32", "uint16": "u16",
    "uint8": "u8", "bool": "bool",
}

def short_dtype(dt) -> str:
    return DTYPE_SHORT.get(str(dt).lower(), str(dt))

def vi_desc(vi) -> str:
    tt = vi.type.tensor_type
    dt = short_dtype(TensorProto.DataType.Name(tt.elem_type) if tt.elem_type else "?")
    if not tt.HasField("shape"):
        return f"{dt}[?]"
    dims = [
        str(d.dim_value) if d.HasField("dim_value")
        else (d.dim_param if d.HasField("dim_param") and d.dim_param else "?")
        for d in tt.shape.dim
    ]
    return f"{dt}[{','.join(dims)}]"

def fmt_tensor(t: TensorProto) -> str:
    arr = numpy_helper.to_array(t)
    dt = short_dtype(arr.dtype)
    shape = ",".join(str(d) for d in arr.shape)
    head = f"{dt}[{shape}]"
    if arr.size == 0:
        return f"{head}=[]"
    if arr.size <= 16 or (arr.dtype.kind in "iub" and arr.size <= 32):
        vals = arr.reshape(-1).tolist()
        if arr.dtype.kind == "f":
            body = ",".join(f"{v:g}" for v in vals)
        else:
            body = ",".join(str(v) for v in vals)
        return f"{head}=[{body}]"
    flags = []
    if arr.dtype.kind == "f":
        if np.isnan(arr).any():
            flags.append("!nan")
        if np.isinf(arr).any():
            flags.append("!inf")
    if not flags and np.all(arr == arr.flat[0]):
        v = arr.flat[0].item()
        val_s = f"{v:g}" if arr.dtype.kind == "f" else str(v)
        return f"{head}=fill({val_s})"
    suffix = f" ({','.join(['rand', *flags])})"
    return f"{head}{suffix}"

def fmt_attr(a: AttributeProto) -> str:
    t = a.type
    if t == AttributeProto.INT:
        return f"{a.name}={a.i}"
    if t == AttributeProto.INTS:
        return f"{a.name}=[{','.join(str(x) for x in a.ints)}]"
    if t == AttributeProto.FLOAT:
        return f"{a.name}={a.f:g}"
    if t == AttributeProto.FLOATS:
        return f"{a.name}=[{','.join(f'{x:g}' for x in a.floats)}]"
    if t == AttributeProto.STRING:
        return f"{a.name}={a.s.decode('utf-8', 'replace')!r}"
    if t == AttributeProto.STRINGS:
        vals = [s.decode("utf-8", "replace") for s in a.strings]
        return f"{a.name}={vals!r}"
    if t == AttributeProto.TENSOR:
        return f"{a.name}={fmt_tensor(a.t)}"
    if t == AttributeProto.GRAPH:
        return f"{a.name}=<subgraph:{len(a.g.node)}nodes>"
    if t == AttributeProto.GRAPHS:
        return f"{a.name}=<{len(a.graphs)}subgraphs>"
    return f"{a.name}=<type:{t}>"

g = model.graph
init_names = {t.name for t in g.initializer}
ext_inputs = [vi for vi in g.input if vi.name not in init_names]
out_names = [vi.name for vi in g.output]
out_set = set(out_names)

alias: dict[str, str] = {}
def reg(name: str, prefix: str, counter: list[int]) -> str:
    if not name:
        return "_"
    if keep_names:
        return name
    if name not in alias:
        alias[name] = f"{prefix}{counter[0]}"
        counter[0] += 1
    return alias[name]

c_x, c_w, c_t, c_y = [0], [0], [0], [0]
for vi in ext_inputs:
    reg(vi.name, "x", c_x)
for t in g.initializer:
    reg(t.name, "w", c_w)
for n in g.node:
    for o in n.output:
        if o:
            reg(o, "y" if o in out_set else "t", c_y if o in out_set else c_t)

opsets = ", ".join(
    f"{op.domain or 'ai.onnx'}:{op.version}" for op in model.opset_import
)
print(f"opset: {opsets}")
print("in: " + ", ".join(f"{reg(vi.name, 'x', c_x)}:{vi_desc(vi)}" for vi in ext_inputs))
if g.initializer:
    print("init:")
    for t in g.initializer:
        print(f"  {reg(t.name, 'w', c_w)}:{fmt_tensor(t)}")
print("nodes:")
for n in g.node:
    op = f"{n.domain}.{n.op_type}" if n.domain else n.op_type
    ins = ", ".join(alias.get(i, i) if i else "_" for i in n.input)
    outs = ", ".join(alias.get(o, o) if o else "_" for o in n.output)
    attrs = ", ".join(fmt_attr(a) for a in n.attribute)
    attr_part = f" [{attrs}]" if attrs else ""
    print(f"  {op}({ins}) -> {outs}{attr_part}")
print("out: " + ", ".join(f"{alias.get(vi.name, vi.name)}:{vi_desc(vi)}" for vi in g.output))
PY
```

---

## 五、人工回传最小信息清单

### 1. 公共环境（多用例共享，只需抄录一次）

- **代码版本**：与排查端是否同一 commit（不同则写前 7 位 hash）
- **非默认命令参数**：
  - 目标配置（如 `--chip` 文件名；若为私有配置，仅写与默认配置的差异项）
  - 成本模型 / 后端插件（默认还是自定义）
  - 其他显式开关（如 `--compile-mode`、`--cores`、`--program-format`、`--no-onnx-simplify`、`--no-auto-stream`、`--dtype`、`--verify-input-mode`、容差阈值等）

### 2. 每个失败用例（1~3 行现象 + 第四节脚本输出的图摘要）

按失败阶段只抄录对应字段，**第一轮不需要抄完整 traceback、dump 或编译产物 JSON**：

| 失败阶段 | 必抄字段（1~3 行） |
|---|---|
| 编译失败 (`compile`) | 异常类型 + 最内层核心报错句（如 C++ `Check failed: ...` 或关键 `ValueError/RuntimeError` 行） |
| 运行 / VM 失败 (`vm`) | 退出码 + 核心错误行（`stdout`/`stderr` 中最关键 1~2 行） |
| 数值对比失败 (`compare`) | 失败输出的 `dtype`、`shape`、`max_abs`、`failure_reason`、该用例实际 `seed`，及误差特征（轻微超差 / 全0 / NaN / 明显错位） |
| 超时 (`timeout`) | 停住前最后输出的阶段名或 `dumps/` 目录最后生成的 1 个文件名 |
| 崩溃 (`crash` / `worker`) | 退出信号（如 `SIGSEGV`/`SIGABRT`）+ 阶段名（如有调试栈则补栈顶 1~2 个函数名） |

### 3. 回传示例（整体约 10 行）

```text
env: commit 1a2b3c4, chip=内置 chip.json, default cost_model, --compile-mode fast --cores 1

case 1:
phase: compare (seed=3)
err: y0 f32[1,64,256] max_abs=2.3e+01 reason=max_abs_exceeded (明显错位，非NaN)
opset: ai.onnx:13
in: x0:f32[1,64,16,16]
init:
  w0:f32[64,64,3,3] (rand)
  w1:i64[3]=[1,64,256]
nodes:
  Conv(x0, w0) -> t0 [pads=[1,1,1,1], strides=[1,1]]
  Reshape(t0, w1) -> t1
  Softmax(t1) -> y0 [axis=-1]
out: y0:f32[1,64,256]
```

> **仅当排查端用上述信息无法复现时**（例如依赖私有芯片参数或特定权重数值），再由排查端定向指明需要查看的中间文件与具体字段，避免第一轮抄录大量无用日志。
