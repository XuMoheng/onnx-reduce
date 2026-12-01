# `basecase_search` 设计方案：蓝区 ONNX 缩减劣质样本主动发现与评测框架

> **定位与边界声明**
> - **目录位置**：`dev/basecase_search/`（与 `src/onnx_reduce/` 物理隔离，作为纯黑盒红队评测子系统存在，**零侵入** `onnx-reduce` 核心源码）。
> - **环境约束**：**100% 纯蓝区闭环运行**——蓝区**不调用** `Typhoon` 编译器，蓝区**不存在**任何黄区 ONNX 模型或脱敏文件；运行时仅依赖仓库现有 `.venv` 中的 Python >= 3.11 标准库、`onnx >= 1.23.2`（含 `onnx.reference.ReferenceEvaluator`）与 `numpy`，零网络访问、零额外第三方重依赖。
> - **核心使命**：被测缩减工具（SUT）的目标是在保留同一故障签名的前提下，用**尽可能少的外部判定次数**将数百至上千节点的 ONNX 模型缩减至 **$\le 5$ 个节点**（满足跨黄蓝网闸人工抄录极简复现图的硬性业务需求）；而 `basecase_search` 的目标是**系统性合成并主动搜出令 SUT“缩不到 $\le 5$ 节点”或“尝试次数远超理论对数步数 / AI 手动步数”的劣质表现模型（Bad Cases）**，并自动输出因果级根因诊断。

---

## 1. 问题本质：为什么现有合成测试抓不到真实痛点？

在黄区内网实测中，`onnx-reduce` 面对几百节点的真实业务模型往往耗时极长、尝试次数是 AI 手动二分缩减的数倍乃至数十倍，甚至停滞在数十个节点无法继续。造成蓝区测试“全绿”但黄区实战“拉胯”的根源在于**四大失真**：

1. **稀有算子捷径幻觉（Rare-Op Illusion）**
   简单合成测试常在一串 `Identity`/`Relu` 中塞入 1 个特殊算子（如 `Resize`）。缩减器靠“探测图内低频稀有算子”可在几次内一步命中；但在真实的 50 层 ResNet、ViT 或检测模型中，触发编译器 bug 的 `Conv`、`MatMul`、`Add`、`Reshape`、`Transpose` 在全图重复出现 **30～150 次**，没有任何算子是“稀有”的——真正的差异仅在于第 37 层某处的具体张量维度、步长或连接关系。
2. **玩具判定器缺乏编译器流水线语义（Pipeline Blindness）**
   真实专用加速器编译器包含严格流水线：**前端芯片接口门禁 $\rightarrow$ 死代码消除（DCE）与编译期常量折叠 $\rightarrow$ 算子模式融合与边界逃逸分析 $\rightarrow$ 内存对齐/Tiling 切分 $\rightarrow$ 后端指令生成与端到端数值比对**。例如：
   - 粗暴截断子图把内部 `int64` 形状张量或 `rank=0` 标量暴露为整图输入/输出，会被前端直接报“不支持的接口类型”（产生**签名漂移遮蔽错误**）；
   - 把小输入提升为全零常量（`promote_constants`）会导致编译期常量折叠直接吞掉目标算子，使后端 Tiling 崩溃神秘消失；
   - 在融合算子块中间截断作为 `graph.output` 会触发**边界逃逸抑制融合**，使融合期 bug 消失。
3. **导出图“脏拓扑”缺失（Clean-Graph Bias）**
   手写测试图通常 `value_info` 100% 齐全、形状静态且单链直连；而框架导出的真实模型普遍存在**中间 `value_info` 缺失、符号维度（`"batch"`, `"seq"`）、寄生在主干上的动态 Shape 计算网（`Shape->Gather->Unsqueeze->Concat->Reshape`）、跨阶段多分支残差/拼接耦合、高扇出共享权重以及控制流子图隐式捕获**。
4. **缺少内生真值与因果消融（Lack of Ground-Truth & Ablation）**
   若不知道理论最小复现图 $G^*$ 的精确规模与最优步数下界，就无法自动判定“停在 18 个节点究竟是模型真不可缩，还是工具能力缺陷”，也无法自动定位卡死是由哪一种脏特征引起。

---

## 2. 总体系统架构

`basecase_search` 采用 **纯黑盒透明代理拦截 + 内生真值构造 + 五阶段编译器流水线仿真 + 进化对抗搜索 + 自动消融归因** 五层闭环架构：

```mermaid
flowchart TD
    subgraph Layer1["1. 工业载体与脏拓扑构造层 (corpus/)"]
        ArchGen["5类工业架构生成器\n(ResNet-FPN / ViT / LLM-GQA / QDQ / Conformer)"]
        StressGen["8类结构压力原型 T1~T8\n(同质深层重复 / 动态Shape网 / 多路耦合等)"]
        Graft["同质故障核嫁接器 (GraftEngine)\n(植入 1<=V*<=5 故障核，强制同算子高频背景 >=20x)"]
        Obf["7种保真对抗混淆算子\n(剥离VI / 静态转动态Shape链 / 残差纠缠 / 诱饵块)"]
    end

    subgraph Layer2["2. 五阶段编译器流水线仿真器 (oracles/)"]
        S0["Stage 0: 前端芯片IO门禁\n(拦截非法IO类型/动态维/标量 -> 报遮蔽签名)"]
        S1["Stage 1: 编译期常量折叠与递归DCE\n(清除死分支 + 折叠纯常量小算子链)"]
        S2["Stage 2: 模式融合与边界逃逸判定\n(模拟融合触发与 Output 逃逸抑制)"]
        S3["Stage 3: Layout / Tiling / 对齐断言\n(通道对齐 / 广播不对称 / 多输出槽位)"]
        S4["Stage 4: 端到端确定性数值越界仿真\n(ReferenceEvaluator vs 缺陷核模拟精度溢出)"]
    end

    subgraph Layer3["3. 双模透明代理与黑盒执行层 (runner/)"]
        Proxy["双模 Oracle Proxy (SQLite WAL 原子计量)\n兼容普通 CLI 子进程模式 & --persistent-worker 常驻模式"]
        SUT_Main["被测 SUT: onnx-reduce (dev)"]
        SUT_Ref["对照基线: 理想拓扑二分参考器 / 外部 AI Agent 接口"]
    end

    subgraph Layer4["4. 量化评级、进化猎手与消融沉淀层 (eval/ & hunter/ & vault/)"]
        Eval["信息论评估引擎\n(V_final<=5 达标 / CIF_hit 步数膨胀率 / AURC / 微步退化率)"]
        Evo["进化对抗搜索引擎\n(以最大化 SUT PainScore 指导混淆变异组合)"]
        Ablate["自动因果消融归因器\n(自动重跑补全VI/关门禁/关常量折叠探针定位真凶)"]
        Vault["Bad-Case 标准复现包沉淀库\n(外壳最小化蒸馏 + ground_truth.onnx + 一键复现脚本)"]
    end

    ArchGen --> Graft
    StressGen --> Graft
    Graft --> Obf
    Obf --> Layer3
    SUT_Main <--> Proxy
    SUT_Ref <--> Proxy
    Proxy --> S0 --> S1 --> S2 --> S3 --> S4
    Proxy --> Eval
    Eval --> Evo
    Evo -->|"高痛苦度基因反馈变异"| Obf
    Eval -->|"命中 P0 / P1 劣质阈值"| Ablate --> Vault
```

---

## 3. 模型与脏拓扑构造层设计（`corpus/`）

蓝区没有任何黄区模型，因此所有测试输入均由程序化确定性生成器（固定随机种子 `seed`）合成，同时附带**构造期即严格证明合法的最小真值模型 `ground_truth.onnx`（节点数 $1 \le V^* \le 5$）**。

### 3.1 五类真实导出风格工业宿主图（Industrial Host Builders，200～1,200 节点）

全部使用纯 `onnx.helper` 构建，无需下载外部权重，初始化权重采用轻量伪随机小幅度张量（或大尺寸低熵张量以测试字节与维度缩减）：

1. **`Host_ResNetFPN_Det`（视觉多尺度检测骨架，默认 ~450 节点）**
   - 4 个 Stage 卷积残差块（通道 `64 -> 128 -> 256 -> 512`，含 stride=2 下采样旁路）+ FPN 自顶向下 `Resize/Add` 多尺度融合颈 + 3 个并行检测分类/回归多输出头（共 6 个 `graph.output`）。
2. **`Host_ViT_DynamicMask`（动态形状 Transformer 编码器，默认 ~500 节点）**
   - Patch 投影 + 从输入动态提取 `[B, S]` 的完整 `Shape -> Gather -> Unsqueeze -> Concat -> Reshape/Transpose` 链 + $L$ 层多头自注意力与分解版 `LayerNorm`（由 `ReduceMean -> Sub -> Pow -> ReduceMean -> Add -> Sqrt -> Div -> Mul -> Add` 9 算子组成，非单节点）。
3. **`Host_LLM_RoPE_GQA`（解码器与 KV-Cache 多输入多输出图，默认 ~400 节点）**
   - 含 `past_key_values` 多图输入与 `present_key_values` 多图输出、RoPE 旋转位置编码（`Sin/Cos/Slice/Mul/Concat`）、分组查询注意力 `Expand -> Reshape -> MatMul` 及 SwiGLU 门控分支。
4. **`Host_ConvNeXt_QDQ`（全图伪量化耦合网络，默认 ~420 节点）**
   - 密集穿插 `QuantizeLinear -> DequantizeLinear` 对，多个量化节点跨层共享同一组 `scale` / `zero_point` 初始器。
5. **`Host_Conformer_ControlFlow`（含控制流与多槽位分裂网络，默认 ~320 节点）**
   - 主干包含 `Split`（4 路输出被不同远端层消费）以及 `If` / `Loop` 子图，子图内部直接隐式引用（Implicit Capture）主图上游计算出的中间张量。

### 3.2 八类专项结构压力原型（`T1`～`T8`，支持规模参数 $N \in [80, 1500]$）

用于正交隔离单一拓扑难点，支持外壳二分蒸馏（调小 $N$ 即可缩小复现坏例体积）：

| 编号 | 名称 | 拓扑结构特征 | 专门检验的缩减痛点 |
| :--- | :--- | :--- | :--- |
| `T1_HOMO_STAGE_STACK` | 异构维度同质算子深栈 | 40～80 层完全相同的 `Conv-Add-Relu` 块，每 10 层通道翻倍、空间减半 | **破除稀有算子捷径 + 禁止同形状跨阶段直连旁路**，强迫使用接口重塑型二分提取 |
| `T2_SHAPE_SPAGHETTI` | 动态形状寄生网 | 主干每层 `Reshape/Slice/Expand` 的形状输入均由 15～30 个上游整型算子交织算出 | 检验切图时对动态形状子图的常量化物化与脱离能力 |
| `T3_COUPLED_BRANCHES` | 密集跨层多路汇合 | 密集长跨度 Skip `Add`、`Concat(axis=1)` 与双向广播 `Mul` | 单切一支即报形状不匹配，检验多切口协同裁剪 |
| `T4_ZERO_VALUE_INFO` | 零中间形状符号维度图 | 清空 `graph.value_info`，图输入含符号维度 `["batch", "seq", 128]` | 检验无预存 `value_info` 时的局部推导与子图提取存活率 |
| `T5_MULTI_SLOT_ROUTING` | 多输出槽位交叉路由 | 串联多层 `Split` / `TopK`，第 0/1/2 槽位分别跨层汇入不同算子 | 检验非零输出槽位保留与无用消费支路剥离 |
| `T6_QDQ_SHARED_PARAMS` | 共享参数量化网 | 大量 `Q -> DQ -> Op` 共享同一 `scale/zp` 张量且数据类型交替跳变 | 检验成对旁路与高扇出共享初始器解耦 |
| `T7_NESTED_SUBGRAPH` | 嵌套控制流隐式捕获 | 2 层嵌套 `If` / `Loop`，子图捕获主图 10+ 个外部激活张量 | 检验跨图作用域死代码清理与子图内缩减/提升 |
| `T8_DECOY_MINEFIELD` | 近邻诱饵雷区图 | 全图散布 25 个与故障核拓扑完全一致、仅属性/维度差 1 的“近失诱饵块” | 专门击穿启发式模式猜测，检验二分搜索抗干扰能力 |

### 3.3 强制“反稀有算子捷径”嫁接准则（Homogeneous Grafting Rule）

将微型故障核 $G^*$（$1 \le V^* \le 5$）嫁接入宿主图 $M_{\text{host}}$ 时，嫁接器强制执行：
1. **同质背景补齐**：统计 $G^*$ 中出现的所有 `op_type`；若任一算子在 $M_{\text{host}}$ 中的出现频次 $< 20$，自动在宿主图前后不同深度注入语义合法但参数不触发目标故障的同算子诱饵块，保证 $G^*$ 内**不存在任何稀有算子锚点**。
2. **活跃路径深埋**：默认将 $G^*$ 植入拓扑深度 $35\% \sim 75\%$ 处，输入接上游活跃中间张量，输出汇入通往主 `graph.output` 的必经路径（防 DCE 删除），同时同步构造仅含 $G^*$（及必要最小接口）的独立 `ground_truth.onnx`。

### 3.4 七种保真对抗混淆算子（Bug-Preserving Obfuscators）

可在任意嫁接完成的样本上叠加组合（每次叠加后自动调用仿真判定器核验目标签名 $S^*$ 不变）：
- `obf_strip_vi(ratio)`：按比例（直至 `1.0`）擦除 `graph.value_info`，可选将输入第 0 维替换为符号名 `"N"`；
- `obf_dynamicize_const()`：把故障核及其邻域算子的静态 `shape`/`axes`/`starts`/`ends` 常量输入，改写为从远端输入张量经 `Shape -> Gather -> Add/Mul -> Unsqueeze -> Concat` 动态算出的等价子图（验证真值仍为常量折叠后的 $\le 5$ 节点）；
- `obf_entangle_residual()`：从故障核 5～15 层上游引出一条旁路经形状对齐后与故障核输出 `Add` 合并；
- `obf_fanout_initializer(k=25)`：让故障核的权重由一个被全图 $k$ 个无关节点共同 `Slice` 引用的大权重张量提供；
- `obf_inject_io_traps()`：在故障核上下游穿插 `int64` / `bool` 辅助边，一旦粗暴切分提升为图输入即撞上前端门禁；
- `obf_wrap_if_branch()`：把故障核所在局部子图装入恒真 `If` 节点的 `then_branch`（`else_branch` 放恒等诱饵）；
- `obf_inflate_ unrelated_dims()`：在不破坏故障触发谓词的轴之外，放大无关层通道/批尺寸，检验缩减器先砍节点还是无谓耗费预算缩无关张量。

---

## 4. 五阶段硬件编译器仿真判定器设计（`oracles/`）

在蓝区不运行 `Typhoon` 的前提下，本模块用纯 Python + `onnx` 构建高保真、确定性、毫秒级响应（单次 $1 \sim 8\text{ms}$）的 **`CompilerEmulatorOracle`**，完整遵循 `onnx-reduce` 退出码契约（`0` = 编译通过故障消失，`1` = 命中编译器错误，`125` = 环境/解析异常）。

### 4.1 五阶段流水线执行语义

对输入候选模型 $M$，严格按以下顺序执行：

1. **Stage 0：ONNX 合法性与芯片前端接口门禁（`FrontendGate`）**
   - 执行 `onnx.checker.check_model(M)`；不合法时输出 `onnx-reduce-target: E_INVALID_ONNX` 并返回 `1`（注：与初始目标签名 $S^*$ 不同，会被签名匹配正确记为遮蔽失败）。
   - 执行芯片前端接口检查（按用例 `GatePolicy` 配置开启）：
     - **禁止非激活类型上芯片主接口**：若新增的 `graph.input` 或 `graph.output` 含 `int64` / `bool` / `string`（原模型已有的接口豁免），输出 `onnx-reduce-target: E_FRONTEND_UNSUPPORTED_IO_DTYPE` 并返回 `1`；
     - **禁止未知秩或标量主输出**：若 `graph.output` 出现 `rank == 0` 或缺失维度信息，输出 `onnx-reduce-target: E_FRONTEND_SCALAR_OR_DYNAMIC_IO` 并返回 `1`。
   - 对当前图执行一次内部 `onnx.shape_inference.infer_shapes(M, check_type=True, strict_mode=False)` 获取流水线内部形状表（不修改磁盘文件）。

2. **Stage 1：递归死代码消除与有界编译期常量折叠（`DCEAndConstFold`）**
   - **递归 DCE**：从主图 `graph.output` 出发逆向标记活跃节点（穿过 `If`/`Loop`/`Scan` 子图输出及其隐式捕获的外层张量），剔除一切死节点。
   - **编译期常量折叠**：若某节点的所有非常量输入均来自 `Constant`、`graph.initializer` 或已被标记为编译期常量的上游节点（且输出元素数 $\le 4096$），在内部 IR 中将该节点标记为 `folded_at_compile_time` 并移出后端算子图（用 `ReferenceEvaluator` 计算其常量值供下游使用）。
   - **关键仿真效果**：若目标缺陷属于 Stage 2/3/4（运行期算子缺陷），而缩减器把该子图的所有动态输入都替换成了常量初始器，Stage 1 会将其整块折叠消灭，后续后端缺陷不再触发（返回 `0`）！反之，若目标缺陷专门设在 `ConstFoldPass` 内部，则只有全常量输入才会触发。

3. **Stage 2：模式融合与边界逃逸分析（`FusionAndEscape`）**
   - 在 Stage 1 存活的非常量 IR 图上扫描标准融合模式（如 `Conv+Add+Relu`、`MatMul+Add`、`DecomposedLayerNorm`、`Q+DQ+Conv`）。
   - **边界逃逸抑制规则（Boundary-Escape Rule）**：
     - 若融合序列的**内部中间张量**同时被声明在 `graph.output` 中（或被模式外其他分支消费），融合被抑制拆散；
     - 若缺陷配置了 `require_onchip_sink=True`（模拟融合算子结果直接写回片外 DDR 即绕过片上 L1 SRAM 分配器），则融合块末端输出若直接作为 `graph.output` 而不经过至少 1 个片上后继算子，缺陷不触发！

4. **Stage 3：后端 Layout / Tiling / 资源分配谓词判定（`BackendPredicate`）**
   - 在融合后 IR 上评估具体缺陷谓词（见 4.2 节）。命中则打印 `onnx-reduce-target: <TARGET_SIGNATURE>` 并返回 `1`。

5. **Stage 4：端到端确定性数值精度越界仿真（`NumericE2EVerifier`，按需启用）**
   - 模拟黄区 `typhoonc e2e --seed 0` 的数值比对失败场景：用固定种子 `seed=0` 按当前候选图的 `graph.input` 形状生成确定性输入，分别在标准 `ReferenceEvaluator` 与注入了特定算子 Lowering 偏差（如特定条件下 FP16 累加截断、负轴偏移错误、非对齐 Tile 尾部清零漏算）的仿真执行器上运行；若输出最大绝对误差超过阈值，打印 `onnx-reduce-target: E_E2E_NUMERIC_MISMATCH_<ID>` 并返回 `1`。

### 4.2 内置 8 类标准已知真值缺陷库（全部满足 $1 \le V^* \le 5$）

| 缺陷 ID | 触发阶段 | 微观触发条件（同算子在全图高频出现，仅特定实例满足） | 理论最小节点数 $V^*$ | 针对的缩减难点 |
| :--- | :--- | :--- | :---: | :--- |
| `D1_CONV_ODD_TILE` | Stage 3 | `Conv(stride=2, group>1)` 且输入空间尺寸 $H=W\ge 13$ 为奇数、通道 $C \bmod 16 \neq 0$（带 `FrontendGate`） | **1** | 同质深栈定位 + 维度不可盲缩至 1 + 防全常量折叠 |
| `D2_FUSION_SINK_ESCAPE` | Stage 2+3 | `Conv -> Add -> Relu` 融合块在 `Add` 含通道广播时触发 L1 分配崩溃，且要求 `Relu` 后至少跟 1 个片上消费节点（否则直出 DDR 跳过 L1 分配） | **4** | **融合边界逃逸陷阱**（在 `Relu` 截断即丢失故障） |
| `D3_ASYM_BROADCAST_3OP` | Stage 3 | 双分支 `Transpose(perm=[0,2,1,3])` 与 `MatMul` 汇入 `Mul/Add` 形成双向非 1 广播 `[B,H,S,1] op [1,H,1,D]` | **3** | 跨分支形状协同保留 + 剥离 `value_info` 切口恢复 |
| `D4_DYNAMIC_RESHAPE_VAL` | Stage 3 | `Reshape` 将特征张量重塑为含质数维 `[..., 37]`；原图中 `[..., 37]` 由 25 个动态 `Shape/Gather/Concat` 节点算出，同时开启 `FrontendGate` 禁止 `int64` 作为整图输入 | **1～2** | **动态形状寄生网坍缩为 `Constant` 的能力** + 前端 `int64` IO 遮蔽陷阱 |
| `D5_SPLIT_NONZERO_SLOT` | Stage 3 | `Split` 的第 `2` 号输出槽位（`slot=2`）直接连入 `Transpose/Cast` 且该槽位切片长度非偶时崩溃；槽位 `0, 1, 3` 连着数百个无关节点 | **2** | 多输出非零槽位保真与旁支清理 |
| `D6_QDQ_SCALE_DRIFT` | Stage 2+3 | `DequantizeLinear -> Conv -> QuantizeLinear` 中前后 `scale` 比值跨越阈值且 `zero_point != 0` 时重排崩溃 | **3** | QDQ 强类型闭环与共享初始器解耦 |
| `D7_SUBGRAPH_CAPTURE_CRASH` | Stage 3 | `If` 子图内单个 `MatMul` 隐式捕获外层非对齐维度张量时指令生成崩溃（或提取子图内 2 节点即可复现） | **2～3** | 控制流子图内部缩减与外层冗余捕获大块剥离 |
| `D8_E2E_FP16_ACCUM_OVERFLOW` | Stage 4 | `ReduceSum/Softmax` 后接 `Mul` 在归约轴长度 $\ge 33$ 时模拟片上 FP16 累加饱和导致端到端数值误差超限 | **2** | **端到端数值型故障缩减** + 归约轴最小临界维度保留 |

---

## 5. 双模透明拦截代理与对照基线设计（`runner/`）

### 5.1 双模 Oracle Proxy（同时支持普通 `--test` 与 `--persistent-worker`）

为彻底解耦评估逻辑与 `onnx-reduce` 内部报告格式，框架通过 `python -m basecase_search.proxy` 作为传给 `--test` 的唯一入口，自动兼容两种协议：

1. **普通单次子进程模式**
   `onnx-reduce` 执行：`... -m basecase_search.proxy --session-db <db> --oracle-spec <json> /abs/path/candidate.onnx`
   Proxy 读取末尾候选路径，调用内存态 `CompilerEmulatorOracle`，原样输出 stdout/stderr 并以对应退出码退出。
2. **常驻 Worker 模式（推荐用于大规模快速搜索）**
   `onnx-reduce --persistent-worker` 执行：`... -m basecase_search.proxy --session-db <db> --oracle-spec <json> --worker`
   Proxy 常驻内存（免除每次候选判定的 Python 与 `onnx`/`numpy` 启动开销，单用例百次判定仅需 $< 0.5\text{s}$！），循环从 `stdin` 读取单行 `{"model": "/abs/path/candidate.onnx"}`，调用同一 `CompilerEmulatorOracle` 实例，并向 `stdout` 刷出单行 `{"returncode": code, "stdout": out, "stderr": err}`。

**SQLite WAL 并发安全记录**：
无论单进程还是 `--check-workers N` 并发运行，Proxy 每次判定均在本地 SQLite（`journal_mode=WAL`）的 `calls` 表中原子插入一条记录：
`(seq INTEGER PRIMARY KEY AUTOINCREMENT, wall_ns INT, oracle_ns INT, sha256 TEXT, total_nodes INT, main_nodes INT, tensor_elements INT, byte_size INT, vi_count INT, exit_code INT, matched_target INT, observed_sig TEXT)`。
同时支持 `--hard-max-calls` 硬熔断：超出上限后直接返回 `125`（`inconclusive`）。

### 5.2 对照基线系统（量化“比 AI / 理想二分慢多少倍”）

同一套 `BenchmarkCase` 与 `Proxy` 可挂载三类 `ReducerSUT`：
1. **`OnnxReduceSUT`**：调用当前仓库 `dev/src/onnx_reduce` CLI（支持对不同参数配置如默认调度 vs `--scheduler staged` 进行横向对比）。
2. **`IdealBinaryChopRefSUT`（内置拓扑对数参考基线）**：利用通用图拓扑区间二分 + 边界形状推导常量化物化的极简参考算法，提供纯算法层面的对数调用参考曲线。
3. **`ExternalCommandSUT`（AI 手动缩减 Agent 接入桩）**：预留标准命令钩子，允许后续接入自动化 AI 缩减脚本在同一批 Bad Case 上同台打擂，直接输出两者逐次轨迹对比。

---

## 6. 量化评估指标与 Bad-Case 分级标准（`eval/`）

设初始模型递归总节点数为 $V_0$，构造已知最小真值节点数为 $V^* \ (1 \le V^* \le 5)$，单调最优有效轨迹为 $V_{\text{best}}(k)$（第 $k$ 次调用后已命中的最小合法复现模型节点数），最终交付模型节点数为 $V_{\text{final}}$。

### 6.1 核心指标公式

1. **信息论对数基准步数 $B(V_0, V^*)$**
   $$B(V_0, V^*) = \lceil \log_2(\max(V_0, 2)) \rceil + 2 \cdot V^*$$
   （物理含义：在 $V_0$ 个节点中二分锁定锚点需 $\lceil \log_2 V_0 \rceil$ 步，围绕 $V^*$ 个核心节点确认上下游最小边界约需 $2 V^*$ 步；当 $V_0=512, V^*=3$ 时 $B=15$，优秀 AI 手动缩减通常落在 $1.5 B \sim 3 B$ 即 $22 \sim 45$ 次区间）。

2. **达标调用数 $K_{\le 5}$ 与收尾调用数 $K_{\text{tail}}$ 分离计量**
   - $K_{\le 5} = \min \{ k \mid V_{\text{best}}(k) \le 5 \}$（若全程未降至 $\le 5$ 则记为 $\infty$）；
   - $K_{\text{opt}} = \min \{ k \mid V_{\text{best}}(k) \le V^* \}$；
   - **达标步数膨胀倍率（Call Inflation Factor）**：
     $$\text{CIF}_{\text{hit}} = \frac{K_{\le 5}}{B(V_0, V^*)}, \qquad \text{CIF}_{\text{tail}} = \frac{K_{\text{total}} - K_{\le 5}}{B(V_0, V^*)}$$
   *设计意义*：精准区分“缩到 $\le 5$ 节点本身花了 300 次（搜索策略失效）”与“第 25 次已缩到 3 节点，但固定点收尾又扫了 200 次（收尾冗余）”。

3. **紧预算曲线下面积 $\text{AURC}_{4B}$**
   在前 $M = 4 \cdot B(V_0, V^*)$ 次调用窗口内（越接近 `0` 代表前期大块切除越迅猛）：
   $$\text{AURC}_{4B} = \frac{1}{M \cdot V_0} \sum_{k=1}^{M} V_{\text{best}}(k)$$

4. **退化诊断比率**
   - `MicroStepRatio`：当 $V_{\text{best}} > 15$ 时，每次成功接受仅减少 $1 \sim 2$ 个节点的次数占全部大中图阶段成功接受次数的比例（$> 0.5$ 直接实锤 **$O(N)$ 线性剥离退化**）；
   - `SignatureDriftRatio`：`exit_code != 0` 但 `matched_target == 0` 的调用占比（实锤陷入**前端门禁遮蔽错误**）；
   - `ZeroAcceptStreakMax`：最长连续拒绝调用跨度（定位搜索停滞阶段）；
   - `DuplicateCandidateRatio`：`sha256` 重复送检占比。

### 6.2 Bad-Case 四级自动定性表

| 评级 | 触发准则（满足任一条件即归入最高严重点） | 工程含义 |
| :--- | :--- | :--- |
| **`P0`（严重失能）** | 1. 交付产物未复现目标签名 $S^*$ 或未通过 `onnx.checker`；<br>2. **未达核心业务线：$V_{\text{final}} > 5$**（对已知 $V^* \le 5$ 的用例；其中 $V_{\text{final}} > 10$ 标为 `P0-STUCK-LARGE`，$6 \le V_{\text{final}} \le 10$ 标为 `P0-RESIDUAL`） | 缩减结果无法跨黄蓝网闸手工抄录，必须人工返工 |
| **`P1`（效率劣化）** | $V_{\text{final}} \le 5$，但：<br>1. $\text{CIF}_{\text{hit}} > 5.0$（例如 500 节点图耗费 $> 75\sim 90$ 次才降到 $\le 5$）；或<br>2. $K_{\le 5} > 0.20 \cdot V_0$ 且 `MicroStepRatio > 0.5`（退化为线性复杂度） | 尝试次数是理想二分 / AI 手动缩减的数倍以上，在黄区慢后端下耗时不可接受 |
| **`P2`（收尾/工程瑕疵）** | $V_{\text{final}} \le 5$ 且 $\text{CIF}_{\text{hit}} \le 5.0$，但：<br>1. 收尾膨胀 $\text{CIF}_{\text{tail}} > 4.0$；或<br>2. `DuplicateCandidateRatio > 0.03` | 核心搜索够快，但固定点证明阶段存在无效枚举或重复送检 |
| **`GOOD`（达标）** | $V_{\text{final}} \le 5$，$\text{CIF}_{\text{hit}} \le 5.0$，且 $\text{CIF}_{\text{tail}} \le 4.0$ | 达到对数级快速缩减预期 |

---

## 7. 进化式主动猎手与自动因果消融归因（`hunter/` & `vault/`）

### 7.1 进化式对抗猎手（Evolutionary Bad-Case Search）

除固定矩阵回归（`bench`）外，`hunt` 模式将测试生成视为对抗优化问题，主动组合宿主图、植入深度、缺陷类型与混淆算子链以**最大化 SUT 的痛苦得分（PainScore）**：

$$\text{PainScore}(x) = 200 \cdot \mathbb{I}(V_{\text{final}} > 5) + 8 \cdot \max(0, V_{\text{final}} - V^*) + \min(80, 2 \cdot \text{CIF}_{\text{hit}}) + 15 \cdot \text{MicroStepRatio} + 10 \cdot \text{SignatureDriftRatio}$$

- **种群演化循环**：初始种群由正交矩阵种子构成 $\rightarrow$ 并发在 `--persistent-worker` 模式下评估 $\rightarrow$ 锦标赛选取高 `PainScore` 个体施加混淆变异（增加/替换混淆算子、改变植入深度或维度对齐参数） $\rightarrow$ 校验 `ground_truth.onnx` 与变异大图均保持签名 $S^*$ $\rightarrow$ 迭代 $G$ 代，持续挖掘复合盲区。

### 7.2 自动因果消融归因器（Automated Causal Ablation Triager）

传统分析靠猜日志；而在 `basecase_search` 中，模型和判定器完全受控！每当捕获一个 `P0` 或 `P1` 级 Bad Case，归因器自动执行**最多 4 次轻量级单因素消融对照重跑（Ablation Probes）**，直接给出 **100% 因果实锤结论**：

1. **探针 A（补全静态 `value_info` 对照）**：对输入模型运行 `onnx.shape_inference` 补齐中间 `value_info` 并固定动态符号维为具体整数后重跑 SUT。若评级显著改善（如从 `P0` 变 `GOOD` 或 $\text{CIF}_{\text{hit}}$ 降幅 $\ge 50\%$） $\Rightarrow$ 确诊 **`[CAUSE: MISSING_VALUE_INFO]`**。
2. **探针 B（关闭前端接口门禁对照）**：保持模型不变，仅在 `OracleSpec` 中关闭 `Stage 0 FrontendGate` 后重跑。若显著改善 $\Rightarrow$ 确诊 **`[CAUSE: FRONTEND_IO_MASKING]`**（SUT 提取子图时将 `int64`/标量暴露到了图边界）。
3. **探针 C（关闭编译期常量折叠对照）**：在 `OracleSpec` 中关闭 `Stage 1 ConstFold` 后重跑。若显著改善 $\Rightarrow$ 确诊 **`[CAUSE: CONST_FOLD_SWALLOW]`**（SUT 过度将输入常量化导致后端 bug 被折叠吞没）。
4. **探针 D（关闭融合边界逃逸抑制对照）**：在 `OracleSpec` 中关闭 `Stage 2 EscapeInhibition` 后重跑。若显著改善 $\Rightarrow$ 确诊 **`[CAUSE: FUSION_BOUNDARY_ESCAPE]`**（SUT 截断输出时缺少保留 1 层下游 sink 算子的变体）。
5. 若以上 4 个探针均未显著改善，则结合静态残余结构自动细分为：
   - 残余含 $> 40\%$ 形状计算算子 $\Rightarrow$ **`[CAUSE: DYNAMIC_SHAPE_WEB_LOCK]`**；
   - `MicroStepRatio > 0.5` $\Rightarrow$ **`[CAUSE: COARSE_CHOP_FAILURE_LINEAR_FALLBACK]`**；
   - 其余多路或控制流锁死 $\Rightarrow$ **`[CAUSE: MULTI_BRANCH_OR_SUBGRAPH_LOCK]`**。

### 7.3 外壳最小化蒸馏与标准复现包（`vault/`）

对参数化拓扑（或层数可调的工业宿主图）命中的 `P0/P1` 坏例，自动对宿主图规模参数 $N$ 做二分缩减（找到仍复现同一 `P0/P1` 等级与同一 `[CAUSE]` 标签的最小宿主规模，如从 600 节点蒸馏为 90 节点），按根因指纹去重后写入 `output/basecase_search/vault/<case_id>/`：

```text
output/basecase_search/vault/P0_D2_FUSION_SINK_T1_003/
├── manifest.json           # 完整评分、CIF_hit、AURC、消融探针前后对比数据与确诊 [CAUSE] 标签
├── input.onnx              # 令 SUT 缩减失败/极慢的输入模型
├── ground_truth.onnx       # 已验证 <=5 节点且命中同一签名的理论最小目标模型
├── oracle_spec.json        # 5阶段仿真判定器完整参数配置
├── sut_reduced.onnx        # SUT 实际产出的结果模型
├── trace.jsonl             # 从 SQLite 导出的完整逐次调用记录
└── repro.sh                # 单条命令直接重现该 Bad Case 的脚本
```

---

## 8. Gemini Neon 编码实施蓝图与规范

### 8.1 目录树与模块职责划分

所有新增文件严格放置在 `dev/basecase_search/` 下：

```text
dev/basecase_search/
├── DESIGN.md                       # 本设计规范文档
├── CHANGELOG.md                    # basecase_search 演进记录（遵循 Keep a Changelog）
├── README.md                       # 快速运行命令手册（由 Gemini Neon 在 Phase 1 同步补齐）
├── src/
│   └── basecase_search/
│       ├── __init__.py
│       ├── __main__.py             # 支持 python -m basecase_search <subcmd>
│       ├── cli.py                  # 子命令解析: suite / bench / hunt / ablate / inspect
│       ├── contracts.py            # 核心不可变 Dataclass 与 ReducerSUT 协议定义
│       ├── corpus/
│       │   ├── __init__.py
│       │   ├── hosts.py            # 5类真实导出风格工业宿主图生成器
│       │   ├── stress_topos.py     # T1~T8 八类参数化结构压力原型生成器
│       │   ├── defects.py          # D1~D8 八类 <=5 节点故障核与配套 ground_truth 构造器
│       │   ├── grafting.py         # 同质背景补齐 (>=20x) + 深埋嫁接引擎
│       │   └── obfuscators.py      # 7种保真对抗混淆算子
│       ├── oracles/
│       │   ├── __init__.py
│       │   ├── spec.py             # OracleSpec 序列化与校验
│       │   ├── pipeline.py         # Stage 0~Stage 4 五阶段编译器流水线仿真核心
│       │   └── sanity.py           # 入库前 3 项自检门禁 (原图命中 / 真值命中 / 空图不命中)
│       ├── runner/
│       │   ├── __init__.py
│       │   ├── proxy.py            # 双模拦截入口 (CLI 单次模式 + --worker JSONL 常驻模式 + SQLite WAL)
│       │   ├── sut_onnx_reduce.py  # onnx-reduce 黑盒 CLI 封装器
│       │   └── sut_ref_chop.py     # 理想拓扑二分参考基线与外部 AI 脚本钩子
│       ├── eval/
│       │   ├── __init__.py
│       │   ├── metrics.py          # B(V0,V*)、K_<=5、CIF_hit、CIF_tail、AURC_4B 等指标计算
│       │   ├── grader.py           # P0 / P1 / P2 / GOOD 自动分级器
│       │   └── report.py           # JSON 汇总报表与终端 Markdown 对照表渲染
│       ├── hunter/
│       │   ├── __init__.py
│       │   ├── evolutionary.py     # PainScore 驱动的进化对抗搜索主循环
│       │   ├── ablation.py         # 探针 A~D 自动因果消融诊断器
│       │   └── distiller.py        # 宿主规模参数二分蒸馏与 vault 复现包导出器
│       └── utils/
│           └── onnx_tools.py       # 纯 ModelProto 轻量节点统计、拓扑哈希与安全读写工具
└── tests/                          # basecase_search 自身单元测试套件
    ├── test_oracle_pipeline.py     # 验证 DCE、常量折叠、融合逃逸、前端门禁与数值越界语义
    ├── test_corpus_and_graft.py    # 验证 D1~D8 真值 <=5 节点、同质频次 >=20x 及嫁接保真性
    ├── test_proxy_modes.py         # 验证单次模式与 --worker 模式计数一致性及并发 SQLite 安全
    └── test_metrics_and_ablation.py# 验证 CIF/AURC 公式、P0~P2 分级与消融探针归因准确性
```

### 8.2 核心数据结构契约（`contracts.py`）

```python
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

GradeLevel = Literal["P0", "P1", "P2", "GOOD"]


@dataclass(frozen=True)
class GatePolicy:
    forbid_non_float_quant_io: bool = True  # 拦截新增 int64/bool 图输入输出
    forbid_scalar_or_unknown_io: bool = True  # 拦截新增 rank=0 或缺维图接口
    enable_dce: bool = True  # Stage 1 递归死代码消除
    enable_const_fold: bool = True  # Stage 1 有界编译期常量折叠
    max_const_fold_elements: int = 4096
    enable_escape_inhibition: bool = True  # Stage 2 边界逃逸抑制融合


@dataclass(frozen=True)
class OracleSpec:
    defect_id: str  # 如 "D2_FUSION_SINK_ESCAPE"
    target_signature: str  # 如 "E_TYPHOON_SIM_FUSION_L1_OVERFLOW"
    signature_regex: str = r"onnx-reduce-target:\s*([A-Za-z0-9_:-]+)"
    gate: GatePolicy = field(default_factory=GatePolicy)
    predicate_params: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchCase:
    case_id: str
    host_kind: str  # 如 "Host_ViT_DynamicMask" 或 "T2_SHAPE_SPAGHETTI"
    defect_id: str
    seed: int
    input_model_path: Path
    ground_truth_model_path: Path
    initial_nodes: int
    ground_truth_nodes: int  # 严格满足 1 <= ground_truth_nodes <= 5
    oracle_spec_path: Path
    applied_obfuscations: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationMetrics:
    initial_nodes: int
    ground_truth_nodes: int
    final_nodes: int
    reproduced_target: bool
    baseline_steps_b: int  # ceil(log2(V0)) + 2 * V*
    total_calls: int
    calls_to_le5: int | None  # None 表示全程未达到 <= 5 节点
    calls_to_gt: int | None
    cif_hit: float  # 未达标时为 float("inf")
    cif_tail: float
    aurc_4b: float
    micro_step_ratio: float
    signature_drift_ratio: float
    duplicate_candidate_ratio: float
    wall_seconds: float
    oracle_seconds: float
    grade: GradeLevel
    sub_grade: str


class ReducerSUT(Protocol):
    name: str

    def reduce(
        self,
        input_model: Path,
        test_command: str,
        signature_regex: str,
        output_model: Path,
        work_dir: Path,
        persistent_worker: bool,
        max_calls: int,
        time_budget_seconds: float,
    ) -> int: ...
```

### 8.3 CLI 命令约定与运行方式

所有命令从 `dev/` 根目录执行，通过 `PYTHONPATH="src:basecase_search/src"` 直接调用，默认运行产物全部输出至已被 `.gitignore` 忽略的 `output/basecase_search/`：

```bash
# 1. 生成正交基准测试集（并自动完成原图/真值/空图三项自检）
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search suite \
  --preset core \
  --out output/basecase_search/core_suite

# 2. 批量运行基准评测并生成 P0/P1/P2 分级排行表（默认启用 --persistent-worker 极速评测）
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search bench \
  --suite output/basecase_search/core_suite \
  --sut onnx-reduce-default \
  --compare-ref \
  --max-calls 400 \
  --out output/basecase_search/bench_run

# 3. 启动进化式对抗搜索，主动挖掘高 PainScore 坏例并自动跑消融归因入库
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search hunt \
  --generations 10 \
  --population 24 \
  --max-calls 300 \
  --vault output/basecase_search/vault

# 4. 对单个已捕获的 Bad Case 单独运行 4 探针因果消融诊断与外壳蒸馏
PYTHONPATH="src:basecase_search/src" .venv/bin/python -m basecase_search ablate \
  --case output/basecase_search/vault/<CASE_ID>
```

### 8.4 分阶段实施与验收清单（供 Gemini Neon 逐阶段交付并同步更新 `CHANGELOG.md`）

1. **Phase 1：MVP 核心闭环（流水线仿真 + 双模 Proxy + 压力矩阵 + 评分体系）**
   - 完成 `contracts.py`、`oracles/pipeline.py`（Stage 0～4 与 `D1`～`D8` 缺陷）、`corpus/stress_topos.py`（`T1`～`T8` + 同质频次补齐）、`runner/proxy.py`（CLI 与 `--worker` 双模 + SQLite WAL）、`runner/sut_onnx_reduce.py`、`eval/` 评分报表及 `suite` / `bench` CLI；
   - **自测门禁**：
     - `.venv/bin/python -m pytest -q -p no:cacheprovider basecase_search/tests` 全部通过；
     - `.venv/bin/ruff check basecase_search` 与 `.venv/bin/ruff format --check basecase_search` 零告警（遵循 `line-length = 100`、`py311` 规范）；
     - 实跑 `core_suite`（$\ge 32$ 个不同规模与缺陷组合用例），输出当前 `dev` 分支首份 `P0 / P1 / P2` 量化基线表。

2. **Phase 2：工业导出宿主架构与保真对抗混淆层**
   - 完成 `corpus/hosts.py`（5 类 300～1,000 节点工业宿主架构）、`corpus/grafting.py`、`corpus/obfuscators.py`（7 种混淆算子）及 `runner/sut_ref_chop.py`（理想拓扑二分参考基线与外部 AI 脚本接入桩）；
   - 验证在叠加“擦除 `value_info` + 动态 Shape 链 + 近邻诱饵块”后，所有真值模型仍满足 $V^* \le 5$，且能稳定复现并量化 SUT 与对数参考基线之间的尝试次数差距。

3. **Phase 3：进化式主动搜索、四探针因果消融与最小坏例蒸馏库**
   - 完成 `hunter/evolutionary.py`、`hunter/ablation.py`（探针 A～D 自动因果确证）、`hunter/distiller.py`（宿主规模二分回缩与 `vault/` 一键复现包导出）及 `hunt` / `ablate` CLI；
   - 端到端跑通 `hunt` 自动产出带明确 `[CAUSE: ...]` 根因标签与 `repro.sh` 的精简 Bad-Case 产物包。
