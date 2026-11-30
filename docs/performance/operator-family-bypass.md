# 按算子家族批量旁路：公开合成对照（2026-11-30）

本报告不使用内网 ONNX 或日志，不能据此断定用户所述 66→36 案例的根因，也不承诺任意模型的全局最小值。基线为 dev 的 `699f850c2c748c2741fdba0b5e9f7e9175920fbb`。

## 诊断与改动

分类 B：在公开 66 节点单链中，5 个分散的 Sigmoid 必须保持连通，其余为 Tanh。检查了模型结构、report 数据、candidates.jsonl、scheduler.jsonl、evaluations.jsonl。staged 的 60 次预算内没有一次候选被接受；主要是 not_interesting，而非 invalid。首轮连续分块会碰到必须保留的节点，已有稀有算子批处理只保留总数不超过 4、单家族频次不超过 2 的节点。这使有效的非连续批量旁路方向出现太晚。

在 `bypass_batch_candidates` 的前三个分块候选后添加最多 4 个高频算子家族候选。只复用已有兼容类型的旁路位置，家族至少覆盖四分之一位置且至少有 4 个节点；总旁路位置不足 16 时不新增，嵌套图不新增。使用 domain/op_type 分组，不依赖节点名、张量名、模型名或特定算子。最多常数次线性扫描，无新增推导、序列化、调度器、参数或配置。所有编辑仍由原执行器校验成本、合法性、故障及最终产物；原候选覆盖保留。

人工可能利用算子语义、错误日志和已知故障路径提出大跨度修改，工具主要依赖候选规则与判定反馈。更多尝试不能弥补方向选择差异。另外，找到 5 节点模型与完成固定点覆盖是两个时刻；工具的 pass_fixed_point 只表示配置规则下固定点，不表示全局最优。

## 验证

- 改前新增的四个集成用例全部失败；改后通过，包含两种调度器、Tanh/Softplus 填充与重命名。新增测试共 7 项，0.51 秒。
- 全量：`.venv/bin/python -m pytest -q -p no:cacheprovider`：708 passed，60.26 秒（包含原已存在的未跟踪多输出测试，未修改它）。
- `.venv/bin/ruff check src tests` 与 `.venv/bin/ruff format --check src tests` 通过；新增 benchmark 另行检查也通过。
- 28 组对照涵盖 1/16 次紧预算、60/500 次触发案例、锁定模型完整固定点，以及 chain/gated size=30、100 次预算。
- 无关场景最终成本均未回退。锁定模型完整固定点判定次数 legacy 958→959、staged 967→968，分别增加 0.104% 和 0.103%；其他无关场景次数不变。

合成案例首次到达 5 节点：legacy 的总判定计数 87→13，staged 181→13；计数包含 1 次初始基线，所以新版本实际用了 12 次候选判定。完成固定点及独立复检的总判定为 legacy 133→60、staged 234→68。staged 在 60 次候选预算下虽已得到 5 节点，但固定点尚未证完，报告仍为 budget_exhausted/unproven。

## 完整对照

每格为「改前 → 改后」。calls 为 failure_check_calls（含初始基线与最终独立复检），预算只限制候选判定。wall_seconds 为单次本机运行，可能有噪声；判定器仅检查结构，不代表真实后端开销。tensor_elements、byte_size 来自 final。FP= fixed_point / pass_fixed_point；BE= budget_exhausted / unproven。

| 场景 | 调度器 | 候选预算 | final.node_count | tensor_elements | byte_size | failure_check_calls | wall_seconds | stop_reason / minimality.status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| distributed | legacy | 1 | 66 → 66 | 1 → 1 | 2462 → 2462 | 3 → 3 | 0.0190 → 0.0228 | BE → BE |
| distributed | legacy | 16 | 66 → 5 | 1 → 1 | 2462 → 232 | 18 → 18 | 0.0592 → 0.0432 | BE → BE |
| distributed | legacy | 60 | 10 → 5 | 1 → 1 | 414 → 232 | 62 → 60 | 0.1352 → 0.0792 | BE → FP |
| distributed | legacy | 500 | 5 → 5 | 1 → 1 | 232 → 232 | 133 → 60 | 0.2037 → 0.0813 | FP → FP |
| locked | legacy | 1 | 66 → 66 | 1 → 1 | 2462 → 2462 | 3 → 3 | 0.0061 → 0.0063 | BE → BE |
| locked | legacy | 16 | 66 → 66 | 1 → 1 | 2462 → 2462 | 18 → 18 | 0.0575 → 0.0608 | BE → BE |
| locked | legacy | 100 | 66 → 66 | 1 → 1 | 2462 → 2462 | 102 → 102 | 0.1921 → 0.1965 | BE → BE |
| locked | legacy | 无限 | 66 → 66 | 1 → 1 | 2462 → 2462 | 958 → 959 | 1.3908 → 1.4898 | FP → FP |
| chain | legacy | 1 | 1 → 1 | 1 → 1 | 73 → 73 | 3 → 3 | 0.0061 → 0.0061 | BE → BE |
| chain | legacy | 16 | 1 → 1 | 1 → 1 | 73 → 73 | 5 → 5 | 0.0079 → 0.0078 | FP → FP |
| chain | legacy | 100 | 1 → 1 | 1 → 1 | 73 → 73 | 5 → 5 | 0.0082 → 0.0077 | FP → FP |
| gated | legacy | 1 | 30 → 30 | 1 → 1 | 1462 → 1462 | 3 → 3 | 0.0050 → 0.0054 | BE → BE |
| gated | legacy | 16 | 30 → 30 | 1 → 1 | 1462 → 1462 | 18 → 18 | 0.0296 → 0.0291 | BE → BE |
| gated | legacy | 100 | 10 → 10 | 1 → 1 | 572 → 572 | 102 → 102 | 0.1101 → 0.1098 | BE → BE |
| distributed | staged | 1 | 66 → 66 | 1 → 1 | 2462 → 2462 | 3 → 3 | 0.0072 → 0.0071 | BE → BE |
| distributed | staged | 16 | 66 → 5 | 1 → 1 | 2462 → 232 | 18 → 18 | 0.0562 → 0.0408 | BE → BE |
| distributed | staged | 60 | 66 → 5 | 1 → 1 | 2462 → 232 | 62 → 62 | 0.1374 → 0.0969 | BE → BE |
| distributed | staged | 500 | 5 → 5 | 1 → 1 | 232 → 232 | 234 → 68 | 0.3779 → 0.1163 | FP → FP |
| locked | staged | 1 | 66 → 66 | 1 → 1 | 2462 → 2462 | 3 → 3 | 0.0065 → 0.0063 | BE → BE |
| locked | staged | 16 | 66 → 66 | 1 → 1 | 2462 → 2462 | 18 → 18 | 0.0549 → 0.0586 | BE → BE |
| locked | staged | 100 | 66 → 66 | 1 → 1 | 2462 → 2462 | 102 → 102 | 0.1813 → 0.1885 | BE → BE |
| locked | staged | 无限 | 66 → 66 | 1 → 1 | 2462 → 2462 | 967 → 968 | 1.6888 → 1.8235 | FP → FP |
| chain | staged | 1 | 1 → 1 | 1 → 1 | 73 → 73 | 3 → 3 | 0.0073 → 0.0073 | BE → BE |
| chain | staged | 16 | 1 → 1 | 1 → 1 | 73 → 73 | 5 → 5 | 0.0127 → 0.0129 | FP → FP |
| chain | staged | 100 | 1 → 1 | 1 → 1 | 73 → 73 | 5 → 5 | 0.0127 → 0.0127 | FP → FP |
| gated | staged | 1 | 30 → 30 | 1 → 1 | 1462 → 1462 | 3 → 3 | 0.0051 → 0.0050 | BE → BE |
| gated | staged | 16 | 30 → 30 | 1 → 1 | 1462 → 1462 | 18 → 18 | 0.0291 → 0.0285 | BE → BE |
| gated | staged | 100 | 10 → 10 | 1 → 1 | 572 → 572 | 102 → 102 | 0.1226 → 0.1224 | BE → BE |

## 复现

在改前源码与改后源码分别运行（benchmark 文件在两份源码中相同）：

```bash
.venv/bin/python benchmarks/operator_families.py /tmp/onnx-family-comparison
```

`results.json` 保存完整报告与墙钟时间，子目录包含候选、调度和判定日志。本次原始产物位于 `/tmp/onnx-family-matrix-before`、`/tmp/onnx-family-matrix-after`；无限预算的锁定基线补充产物在 `/tmp/onnx-family-locked-before-legacy` 和 `/tmp/onnx-family-locked-before-staged`。

## 文件与净改动

- `src/onnx_reduce/passes/candidates.py`：+15 / -0（唯一源码改动）。
- `tests/integration/test_operator_family_bypass.py`：+63 / -0。
- `benchmarks/operator_families.py`：+110 / -0。
- `docs/performance/operator-family-bypass.md`：+75 / -0（本报告）。

本次源码净增加 15 行、1 个文件，符合 ≤3 个源码文件、≤150 行边界。全部文件净增加 263 行，无删除。
