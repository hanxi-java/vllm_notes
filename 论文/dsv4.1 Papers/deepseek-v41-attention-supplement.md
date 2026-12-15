# DeepSeek V4.1 技术雷达 · 注意力优化论文专题增补

> **主题**：MLA · hybrid attention（SWA / CSA / HCA）· Indexer Top-K 稀疏 attention
> **检索截止** 2026-12-10 · **成文** 2026-12-11 · 新增 103 张卡（MLA 16 · hybrid attention 26 · Indexer 30 · 工程条目 31）与扩展召回池 168 行
> **与主雷达的关系**：`reports/deepseek-v41-radar.md` 的专题增补；检索开始时主雷达已有的 104 个 arXiv 条目均不重复，卡片编号前缀 HA / IX / ML / EN 与扩展池前缀 RP 不与主雷达及并行的"记忆与连接机制"增补冲突

## 0. 阅读指南

### 0.1 这份增补回答什么问题

主雷达对"注意力"的覆盖集中在跨层索引复用（B 节）与 Indexer 专题（L 节），MLA 与 hybrid attention 两个方向基本空白。本增补以优化论文为中心，针对三个主题重新做了一轮检索、筛选与精读，按原任务的输出格式整理，供两件事使用：给 vLLM 与 vLLM-Ascend 的注意力侧优化排期提供候选清单；为 DeepSeek 下一代注意力（CED、CSA、SWA 的走向）做预研。

| 主题 | 本增补覆盖的范围 | 与主雷达的关系 |
|---|---|---|
| MLA | 两种等价实现（非吸收的 MHA 形式与吸收的 MQA 形式）的取舍；TP、SP、CP 下的 KV 复制与通信；latent 与 RoPE key 的低比特量化；解码 kernel 流水；前缀缓存与投机解码的协同；把现有模型转换成 MLA | 增补前的主雷达只有 V3.2 报告与 FlashMLA 仓库两条，没有以 MLA 为对象的优化论文 |
| hybrid attention（SWA / CSA / HCA） | 滑窗层、全局层、压缩层并存时的 KV 建模（哪些层持久化）；不持久化状态的回放或重算；prefill 与 decode 的层集合不对称；前缀缓存正确性；图捕获；PD 传输边界 | 主雷达有 Looped CED、IndexCache 等跨层复用工作，没有滑窗层的 KV 管理，也没有同代 hybrid SWA 模型 |
| Indexer Top-K（增补） | 在 L 节 37 篇之外，补打分与选择的 kernel、index 缓存的卸载、以 DSA 为对象的新工作、与投机解码和并行式的交互 | 与 L 节不重复 |

与主雷达当前内容的重叠只有 2 篇：ML06 在主雷达的 M4 节只有一行速查条目，本增补把它展开成卡；HA12 在主雷达的 N 节（Engram 与 mHC 专题）已有一张卡，本增补只补充它在 hybrid attention 维度的含义。

文档结构：阅读指南 → 结论与速查表 → MLA（16 张）→ hybrid attention（26 张）→ Indexer Top-K（30 张）→ 工程条目（31 张）→ 扩展召回池（168 行）→ 三维汇总与落点地图 → 信息缺口与下一步追踪 → 方法与口径。想直接排期看三维汇总里的 P0、P1、P2 表；想判断下一代架构看结论先前的第 5 到第 7 条。

关于 CSA 与 HCA：目前没有以这两个名字发表的独立优化论文。本增补用三类工作覆盖它们——V4 / V4.1 自身的工程实现（工程条目一节）；同类的"压缩层与全注意力层交错"设计（HA13、HA14、HA15）；vLLM、SGLang、FlashInfer 与 CANN 对压缩状态池的实现（EN05、EN08、EN11、EN25）。

### 0.2 怎么读卡片

每张卡按原任务的输出格式写六个字段：来源与日期；摘要（问题、做法、带硬件口径的实测数字、是否需要训练、实现载体）；与 DeepSeek 模型演进的关系（架构 / 训练 / 推理系统 / 无）；框架侧价值点（KV / 算子 / 通信 / 调度 / 量化 / 服务化 / 无）；对 vLLM 与 vLLM-Ascend 的启示与迁移成本（高 / 中 / 低 / 不适用，附理由）；涉及的 DeepSeek 系统栈组件。

迁移成本的口径：**低**是不需要新 kernel，改动在配置、调度或元数据层；**中**是要改后端、元数据与调度的组合，或需要新的缓存规格；**高**是需要新 kernel、新运行时部件、模型侧重训或特定硬件；**不适用**是方法的前提在 V4.1-Flash 上不成立，或对象与推理无关。

卡片的编号前缀：ML 为 MLA，HA 为 hybrid attention，IX 为 Indexer Top-K，EN 为工程条目；扩展召回池用 RP。正文用卡片编号互相引用，例如"见 HA10"。

### 0.3 核实状态

- **论文卡**：每张都有全文精读笔记（`papers/attn-scan/notes/read/<组>/<arXiv-id>.md`），关键数字附英文原句与行号。卡片里的数字由脚本逐个回查到论文全文或笔记（`python3 -I reports/build_attention.py numbers`），全部命中。例外一张：HA21 的全文未能获取，仅据摘要，已在来源字段标明。
- **阅读深度分两档**：2026-12-10 精读的 37 篇里 36 篇读了全文（HA21 除外），另有 3 篇复用上一轮的全文精读笔记；2026-12-11 因账户用量上限改为节流模式，32 篇只读了摘要、贡献、方法概览与主表，阅读须知要求不读源码、落点只引用现成的本机代码地图。两档的数字都经过同样的回查，但后一档读得更浅，对论文局限的判断不如前一档细。
- **工程卡**：31 张，每张在来源字段末尾写明核实层级——页面亲读、核实代理开页、核实代理抄录、仅提交正文（页面未能打开，内容取自本机仓库的 squash 提交正文）、本机源码。
- **扩展召回池**：168 行，其中 15 行有全文笔记但判断不值得单独立卡，1 行仅据 arXiv 元数据摘要（全文未能获取），其余 152 行仅据摘要；表中的一句话直接写在行内。
- **没有上真机**：本机没有可用的 A5 卡。所有性能数字来自论文或他人的页面，昇腾上的收益都需要在 950DT 上实测；本轮在昇腾上实测的论文只有 6 篇，没有一篇给出 V4.1-Flash 的数字。
- **预印本**：全部论文未经同行评审；多篇存在内部数字不一致，已在对应卡片里写明。

## 1. 结论与速查表

### 1.1 结论先行

1. **V4.1-Flash 的注意力在昇腾 950DT 上已有端到端记录，但给定硬件与配置时每一环只有一条路径。** 上游 vLLM 为 MLA 提供 6 个稠密后端与多条稀疏路径，按算力优先级链取第一个通过配置校验的后端；vLLM-Ascend 只有一个查表后端 `ASCEND_MLA`，原生 FlashMLA 仅 A5、头数限于 {8, 12, 64, 96} 且只对投机解码开放，V4.1 层的 decode 上下文并行未支持，A3 上候选块仍是稠密打分后掩码（见文末的落点地图）。V4.1-Flash 有 64 个 query 头，TP=1 时落在支持集合内，TP=2 切成 32 头则不在。A3 四卡的回放测试在 EN02 合并时因离线环境下找不到 w8a8 权重而停在模型解析阶段，端到端没有跑通。ML06 是专门针对昇腾 Vector 核限制设计的 MLA 解码 kernel：算力利用率最高 86.8%，但 12 个测试点的绝对时延全部高于 GPU。
2. **MLA 的选路是一条被反复验证的规律：吸收式省带宽、非吸收式省算力，按 batch、query 长度、上下文长度与硬件的算力带宽比切换。** ML01 给出算术强度推导（吸收后约 100，FlashMLA 复用 latent 后约 200）；ML02 给出共享前缀走非吸收式的 batch 阈值（昇腾上算得 61，实现取 64，昇腾 NPU 上注意力吞吐最高 3×）；ML03 给出拐点（H800 295、H20-3e 31 FLOPs/byte，吸收式 MLA 在 TP=1、单 query 时为 242）。vLLM 上游已有按头维、后端、TP 规模查表的 masked-MHA 阈值，vLLM-Ascend 的 MLA 层统一走同一个 forward，没有看到等价的调优表（未核实是否存在）。
3. **MLA KV 的低比特化已经到了量化格式与 kernel 协同设计的阶段，共同点是 latent 与 RoPE key 分开定精度；FP8 与 FP4 的三篇还指出 K 与 V 对同一 latent 的 scale 需求不同。** FP8：ML07（内容 FP8 加 RoPE BF16，scale 融进概率矩阵，长输出解码的端到端解码吞吐最高 1.91×）。FP4：ML09（NoPE 用 16×16 二维块缩放，R1 上 cache 压到 1/3.2、Rubin 上 kernel 最高 2.82×；Kimi-K3 为 3.05× 与 2.71×）与 ML10（K、V 共享码字、各配一套 scale，356 B/token）。FP4 注意力的精度兜底：ML08（5% 的块用 FP16 即恢复 89.1% 的差距）。更低比特：ML11（只把 content latent 量化到 2 bit，RoPE key 保持 BF16）与 ML12（整份缓存约 2.5 bit）。V4.1-Flash 在 A5 上的 packed cache 用 BF16 存 scale，按规格推算是 544 B 与 320 B，DeepSeek 官方 FlashMLA 仓库 README 写明的 decode kernel KV 格式是 528 B 与 288 B。
4. **hybrid attention 的核心取舍：滑窗层的 KV 是"持久化并参与前缀命中"，还是"不持久化、命中后回放"。** HA01 走前者（生产环境命中率 93%）；vLLM 上游与 vLLM-Ascend 对 V4.1 走后者（`swa_bounded_replay`），vLLM-Ascend 已经把回放扩到两个 model runner（EN02）与 PCP、DP（EN03），但 vLLM-Ascend 的这四个 PR 都没有给出回放前后的吞吐对比。回放的裁剪只在 eager 步发生（EN01），MLA 与 SFA 后端的图支持等级是 UNIFORM_BATCH（EN04），V4.1 后端在代码里也是 UNIFORM_BATCH；PIECEWISE 图下回放的 PR 状态未核实——按作者判断，这是昇腾侧最该先补数据的一处。
5. **"浅 prefill、深 decode"正在成为一类架构范式。** HA10 直接以 V4.1 的 CED 为原型把解码器原地循环；HA11 让非锚点的 prefill token 只通过前 K 层；HA12 把块级稀疏换成 token 级 Top-K，并把交叉解码器稀疏层里独立的滑窗分支去掉，改为在稀疏选择里强制选入最近窗口，从而在构造上去掉了交叉解码器对窗口 KV 的依赖（论文只把 bounded replay 列为另一条近似路线，"不再需要回放"是据此的推论）；HA16 给出"不切断 prefill、事后回放生成状态"的调度思路。对引擎的含义（作者的推论）：prefill 与 decode 的层集合、KV 可见性、草稿器状态都要按阶段建模，PD 两侧传输的内容也随之变化。
6. **给出消融实验的两篇同代 hybrid SWA 生产模型（MiMo-V2-Flash、Step 3.5 Flash）都把 sink 或它的替代作为必要部分。** HA02（滑窗 128，与全局层 5:1，可学习的 sink bias，去掉即掉点）与 HA03（滑窗 512，3:1，用逐头门控代替 sink）；HA06 的实验显示带 sink 的纯滑窗在长上下文上仍远不及全注意力；它转述的已知结论是不加 sink 会灾难性退化。给稠密模型外挂滑窗的工作（HA04、HA05）都只在 prefill 用滑窗、decode 回到全注意力，与 V4.1"prefill 少算、decode 全算"的层不对称只是形似——V4.1 的 decode 读的是 Top-K 选中的全局 KV，不是全注意力；HA07 则不同，它按请求逐层在全注意力与稀疏注意力之间路由，不涉及滑窗。待办：昇腾侧 sink、滑窗与稀疏索引三种掩码的组合要在各后端逐一确认。
7. **压缩层（CSA 与 HCA 的同类设计）的工程难点在压缩时机与容量表示，而不在压缩本身。** HA15 每 8 个文本 token 追加一个 Summary token；HA14 把远端 Summary 再池化成 Meta 条目（1024× 压缩）并用 Lightning Indexer 选块；HA13 做非均匀压缩并明确对标 DeepSeek 的 CSA，给每个 head 按敏感度校准各自的容量预算。没有一篇能直接套到 V4.1-Flash 上。vLLM 的 KV 规格基类已经能表达固定压缩比（`tokens_per_state`，多个 token 共用一个槽位，上游压缩 KV 与昇腾侧折叠索引都在用）与"仍在压缩中的 token 组"（`CircularBufferSpec`）；按现有接口判断，表达不了的是 KSA2 那种"k_m 个 Summary 合并成一个 Meta 后原地释放槽位"，以及 NCA 那种各 head 容量不同的布局。
8. **Indexer 的优化重心从"省算力"转向"省选择这一步的延迟与中间量"。** 精确 Top-K 用上一步做预测（IX01，1.88×）；带证书的剪枝（IX02，TTFT 1.94×）；选择与注意力并行（IX11，Quest 与 InfLLM-v2 两种稀疏注意力下 per-token 解码时延平均快 1.35–1.47×，H100、TP=2）；倒排索引先选簇再精排（IX05）；按离散度自适应划分（IX03）。vLLM 的 RFC 给出，历史 1M、batch 32、query 512 的形状下 prefill indexer 一次调用累计物化 64.03 GiB 分数（EN12）。昇腾上 QLI 把打分与 Top-K 合成一个算子，省了中间量，代价是不能分开调度，A3 上还拿不到分值。
9. **稀疏注意力 kernel 在昇腾上的瓶颈证据指向 Vector 侧的 gather，而不是 Cube 的矩阵乘。** IX09 在 910C 上让相邻 query 共享 gather，相对 OPS-Transformer 的稀疏注意力 kernel，TP 下四个 LongBench 数据集的平均 kernel 时延降低 53.8%（GLM-5.3）与 28.7%（DeepSeek-V3.2），SP 下为 43.4% 与 17.1%；EN19 在 910B3 上测得 37.38 µs 里有 14.43 µs 在等 gather，Cube 只占 2.378 µs；EN30 按算力与带宽估算，每个 AI Core 的 head 数不小于 64 时才 compute-bound，64 头时两者大致平衡。A5 上还没有对应的剖析。
10. **index 缓存与"未被选中的 KV"是长上下文服务的一等约束，而 V4.1 上的这类卸载目前没有走通的路径。** IX28 给出 128K 下 indexer key 缓存占 HBM 的 33.7%（DeepSeek-V3.2 的示意配置；GLM-5.3 为 24.9%）；IX22 用统一逻辑编址把 TP 下的可用 KV 容量做到 HiSparse 的 9.3–11.4 倍；IX27、IX21、IX25 分别解决传输、主机侧扫描流量与 CPU 和 GPU 的分工。这些工作都要把未被选中的 KV 或 index 放到 GPU 之外。vLLM-Ascend 教程里"V4.1 不支持 layerwise KV Cache Pool 访问"的说法出自 A2 的 Mooncake 池一节；同一教程的 950DT 与 A3 的 Memcache 池在 Prefill 侧开着 `use_layerwise`，950DT 的实验性 PCP Prefill 又要求关掉。所以按层存取在 V4.1 上能否使用取决于后端、硬件与角色，这类卸载在昇腾上要逐项确认，目前没有实测。
11. **投机解码的草稿器 KV 是新的开销源。** HA20 给全注意力的 MTP 草稿头加 sink 与滑窗，每步快 1.28–1.44×；HA21 报告让 DSpark 在 256K 下解码快 45%（仅据摘要）；IX15 用草稿模型的注意力提前生成稀疏掩码。V4.1-Flash 的 DSpark 草稿器自带滑窗（主雷达 P23 的表述是它不共享目标的 Top-K 结果，本增补未独立核实）；主雷达 P23 的 DFly2 与 HA21 分别给出"共享目标的选择结果"与"按页取回远处上下文"两条路线，昇腾侧本轮没有找到对应的实现工作。

### 1.2 速查表

**MLA（16 张）**

| ID | 标题 | 主题 | 迁移 |
|---|---|---|---|
| ML01 | [Rethinking LLM Inference Bottlenecks: Insights from Latent Attention and Mixture-of-Experts](https://arxiv.org/abs/2507.15465) | 用算术强度重估 MLA 两种等价实现的瓶颈与并行选择 | 低 |
| ML02 | [TyphoonMLA: A Mixed Naive-Absorb MLA Kernel For Shared Prefix](https://arxiv.org/abs/2509.21081) | 共享前缀走 MHA 形式、非共享段走吸收式的混合 kernel | 中 |
| ML03 | [GQLA: Group-Query Latent Attention for Hardware-Adaptive Decoding](https://arxiv.org/abs/2605.15250) | MLA 的上投影按组共享，同一权重可在吸收式与可切分路径间选路 | 高 |
| ML04 | [TPLA: Tensor Parallel Latent Attention for Efficient Disaggregated Prefill and Decode Inference](https://arxiv.org/abs/2508.15881) | 把 MLA 的 latent 沿特征维切到各 TP rank | 高 |
| ML05 | [Hardware-Efficient Attention for Fast Decoding](https://arxiv.org/abs/2505.21487) | 以 decode 算术强度为准则的 MLA 变体（GLA）与分页地址计算 | 高 |
| ML06 | [AMLA: MUL by ADD in FlashAttention Rescaling](https://arxiv.org/abs/2509.25224) | 昇腾 910 上的 MLA 解码 kernel | 中 |
| ML07 | [SnapMLA: Efficient Long-Context MLA Decoding via Hardware-Aware FP8 Quantized Pipelining](https://arxiv.org/abs/2602.10718) | 内容 latent 用 FP8、RoPE key 保持 BF16 的解码流水 | 中 |
| ML08 | [ThriftAttention: Selective Mixed Precision for Long-Context FP4 Attention](https://arxiv.org/abs/2605.23081) | 少数重要的 query 与 key 块对用 FP16，其余用 FP4 | 高 |
| ML09 | [NVFP4-MLA: Unified FP4 KV-Cache Storage and Attention Computation for Multi-Head Latent Attention](https://arxiv.org/abs/2611.18972) | MLA 的 KV 存储与注意力计算都做到 FP4 | 高 |
| ML10 | [AscMLA: Unlocking FP4 Efficiency for Long-Context MLA Decoding through Asymmetric Scaling](https://arxiv.org/abs/2611.26106) | MLA 的 FP4 KV：K、V 共享码字、各配一套 scale | 高 |
| ML11 | [RoLaQ: Joint Rotation and Range Calibration for 2-Bit KV Caches in Multi-Head Latent Attention](https://arxiv.org/abs/2610.20686) | MLA 共享 content latent 的 2-bit 量化 | 高 |
| ML12 | [RAQ-MLA: Role-Aware Quantization for Multi-Head Latent Attention Caches](https://arxiv.org/abs/2610.33625) | 按 latent 与 RoPE key 的角色分别量化 | 高 |
| ML13 | [Irminsul: MLA-Native Position-Independent Caching for Agentic LLM Serving](https://arxiv.org/abs/2605.05696) | 利用 MLA 的结构做内容寻址的前缀缓存，命中后只旋转 64 维的 RoPE key | 中 |
| ML14 | [When the KV Cache Is Slower Than the GPU: Scaling Remote KV Tiers for Context-Parallel Prefill](https://arxiv.org/abs/2610.21500) | 远程 KV 层命中反而比重算慢：盈亏平衡判据与按 PCP rank 分片 | 中 |
| ML15 | [Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in Any Transformer-based LLMs](https://arxiv.org/abs/2502.14837) | MHA2MLA：把现成的 MHA 与 GQA 模型转换成 MLA | 高 |
| ML16 | [MLAfication: Efficiently Enabling High-Fidelity MLA for Modern LLMs](https://arxiv.org/abs/2610.17202) | MHA2MLA 的扩展：带 QKNorm 的现代模型也能转换成 MLA | 中 |

**Hybrid attention（26 张）**

| ID | 标题 | 主题 | 迁移 |
|---|---|---|---|
| HA01 | [Full-Pipeline Inference Optimization for MiMo-V2.5 Series: Pushing Hybrid SWA Efficiency to the Limit](https://arxiv.org/abs/2607.13095) | 生产级 hybrid SWA 推理：双 KV 池、窗口安全的前缀命中、三级缓存 | 中 |
| HA02 | [MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780) | 309B MoE，滑窗 128 与全局注意力 5:1 交错 | 低 |
| HA03 | [Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604) | 196B MoE，滑窗 512 与全注意力 3:1 交错，逐头门控代替 sink | 低 |
| HA04 | [SWAA: Sliding Window Attention Adaptation for Efficient and Quality Preserving Long Context Processing](https://arxiv.org/abs/2512.10411) | 把稠密模型适配为滑窗注意力：FA decode、层交错、sink、轻量微调 | 中 |
| HA05 | [NLL-Guided Full-Attention Layer Selection for Training-Free Sliding-Window Adaptation](https://arxiv.org/abs/2606.27791) | 用 NLL 退化选出保留全注意力的层 | 中 |
| HA06 | [Sliding-window beats linear attention](https://arxiv.org/abs/2608.28444) | 不训练的"滑窗加 4 个 sink"与线性注意力改造的对比 | 不适用 |
| HA07 | [Flux Attention: Context-Aware Hybrid Attention for Efficient LLMs Inference](https://arxiv.org/abs/2604.07394) | 按请求逐层选全注意力或稀疏注意力的路由器 | 中 |
| HA08 | [Accelerating Long-Context Decoding in Large-Scale Hybrid LLMs Without Retraining](https://arxiv.org/abs/2611.06133) | 混合模型残留全局层的"滑窗加固定前缀加页级 Top-K" | 中 |
| HA09 | [HeadWiseKV: Budgeted Per-Head Cache Residency for Hybrid Long-Context Language Models](https://arxiv.org/abs/2609.02029) | 混合模型残留全局层的逐 KV 头多档窗口 | 中 |
| HA10 | [CED-Loop: Depth Looping for Memory-Bound Decoder Inference](https://arxiv.org/abs/2612.07005) | CED 的解码器原地循环：削减 PD 分离下的权重访存 | 不适用 |
| HA11 | [Shallow Prefill, Deep Decoding: Efficient Long-Context Inference via Layer-Asymmetric KV Visibility](https://arxiv.org/abs/2605.06105) | prefill token 只过前 K 层，decode token 过全部层 | 高 |
| HA12 | [HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing](https://arxiv.org/abs/2609.26368) | 自解码器与交叉解码器两级跨层 KV 共享，prefill 只跑自解码器 | 高 |
| HA13 | [Native Compressed Attention: Trainable Attention with Non-Uniform KV Compression](https://arxiv.org/abs/2612.00550) | 微调后让现成模型读"锚点加摘要加近窗"的非均匀压缩缓存 | 高 |
| HA14 | [Kwai Summary Attention V2 Technical Report](https://arxiv.org/abs/2610.18654) | Summary 再池化成 Meta 条目，并用 Summary 做块级路由键 | 高 |
| HA15 | [Kwai Summary Attention Technical Report](https://arxiv.org/abs/2604.24432) | 每 8 个文本 token 追加一个 Summary token，与全注意力层 3:1 交错 | 高 |
| HA16 | [FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models](https://arxiv.org/abs/2611.26020) | 混合模型前缀缓存：不切断 prefill，事后回放生成精确检查点 | 高 |
| HA17 | [Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs](https://arxiv.org/abs/2608.30310) | 混合模型前缀缓存：不存循环检查点，命中后回放尾部重建状态 | 不适用 |
| HA18 | [HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads](https://arxiv.org/abs/2610.41508) | 混合模型的 KV 与循环检查点非对称分层 | 中 |
| HA19 | [TideCache: Efficient Hybrid LLM Serving with Transparent Cache Management and Layer-Wise Streaming](https://arxiv.org/abs/2611.26619) | 混合模型的三类缓存统一池化与按层流式加载 | 高 |
| HA20 | [Windowed-MTP: Removing the Full-Context Draft-KV Tax at Million-Token Context](https://arxiv.org/abs/2607.21535) | 给自带的全注意力 MTP 草稿头加 sink 与滑窗 | 低 |
| HA21 | [HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV](https://arxiv.org/abs/2612.14420) | 滑窗草稿器的远处上下文按页取回 | 中 |
| HA22 | [SPLASH: Switching Parallel Layouts of Attention with Seamless Handoff for LLM Serving](https://arxiv.org/abs/2609.37626) | 运行中的请求在 TP、CP、DP-attention 与 DOP 之间切换注意力并行布局 | 高 |
| HA23 | [Rethinking Heterogeneous System Disaggregation for Subquadratic Attention](https://arxiv.org/abs/2609.13134) | 按"驻留足迹是否随上下文增长"切分 decode | 不适用 |
| HA24 | [SparseEngine: Sparse-First Inference Engine](https://arxiv.org/abs/2609.39068) | 从零构建的稀疏优先引擎：统一多种稀疏、逐出、压缩方法并续接压缩后的 KV | 高 |
| HA25 | [Prefill-as-a-Service: KVCache of Next-Generation Models Could Go Cross-Datacenter](https://arxiv.org/abs/2604.15039) | 混合模型的 KV 变小后，把长且未命中的 prefill 外包到跨数据中心集群 | 中 |
| HA26 | [Empowering Hybrid Attention Models on NPUs](https://arxiv.org/abs/2609.32114) | 昇腾 310P / 310B 上线性注意力层的 prefill kernel | 高 |

**Indexer Top-K（30 张）**

| ID | 标题 | 主题 | 迁移 |
|---|---|---|---|
| IX01 | [Guess-Verify-Refine: Data-Aware Top-K for Sparse-Attention Decoding on Blackwell via Temporal Correlation](https://arxiv.org/abs/2604.22312) | 用上一步 Top-K 做预测的精确 Top-K kernel | 中 |
| IX02 | [DoSA: Dots Sparse Attention](https://arxiv.org/abs/2610.13990) | 用分数上界证书跳过进不了 Top-K 的 key | 高 |
| IX03 | [Not All Tokens Deserve Equal Resolution: Score-Adaptive Indexing for Sparse Attention in Long-Context LLMs](https://arxiv.org/abs/2612.09048) | 按 key 离散度自适应划分的层级索引 | 高 |
| IX04 | [LongCat Sparse Attention: Taming the Lightning via Streaming-aware Hierarchical Cross-Layer Indexing](https://arxiv.org/abs/2608.01662) | DSA 的三项改造：sink 加滑窗固定预算、跨层共用索引、page 粗筛加 token 精筛 | 高 |
| IX05 | [AttentionIndex: Accelerating Learned Sparse Attention with a Causal Inverted-File Index](https://arxiv.org/abs/2611.02508) | 按 indexer key 相似度建倒排索引，先选簇再精排 | 高 |
| IX06 | [HyScale: Scaling Long-Context Training for Learned Sparse Attention](https://arxiv.org/abs/2610.32057) | 学习型稀疏注意力的训练系统：打分与 Top-K 融合、只保留索引的重计算 | 高 |
| IX07 | [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) | GQA 上的块级 Top-k 稀疏注意力与小 k 的 Top-K kernel | 高 |
| IX08 | [VestigeKV: The NoPE-MLA KV Cache Carries Its Own Sparse-Attention Signal in a Vestigial Branch](https://arxiv.org/abs/2609.03949) | 用 NoPE-MLA 的 64 维分支做 query 无关的显著性信号 | 高 |
| IX09 | [QUILT: Rethinking Sparse-Attention Prefill through Shared Query Execution](https://arxiv.org/abs/2610.11134) | 相邻 query 共享 Top-K 的稀疏注意力 prefill kernel（昇腾实测） | 中 |
| IX10 | [How Much Dense Attention is Necessary? Oracle-Guided Sparse Prefill for Full/GQA Layers in Hybrid Long-Context Models](https://arxiv.org/abs/2606.07703) | 用 oracle 判定 GQA 层的稀疏 prefill 预算，再蒸馏出单头 indexer | 中 |
| IX11 | [Predict, Reuse, and Repair: Accelerating Dynamic Sparse Attention for Long-Context LLM Decoding](https://arxiv.org/abs/2606.30389) | 打分选择与稀疏注意力并行执行，再增量修复 | 高 |
| IX12 | [UNIQUE: Universal Top-k Sparse Attention for Training-free Inference and Sparsity-aware Training](https://arxiv.org/abs/2605.27740) | 免训练的页级 Top-k 稀疏注意力与融合打分 kernel | 中 |
| IX13 | [PQ-HSA: Reusing Product-Quantized Scores for Hybrid Sparse-Approximate Attention](https://arxiv.org/abs/2609.33746) | 一份 PQ 近似分数两用：Top-K 选择与背景近似 | 中 |
| IX14 | [Self-Indexing Attention for Compression-Compatible Sparse Long-Context LLM Inference](https://arxiv.org/abs/2609.13205) | key 符号位兼作索引与压缩表示 | 中 |
| IX15 | [STS: Efficient Sparse Attention with Speculative Token Sparsity](https://arxiv.org/abs/2605.15508) | 用草稿模型的注意力提前为目标模型生成逐头的稀疏掩码 | 高 |
| IX16 | [VSPrefill: Vertical-Slash Sparse Attention with Lightweight Indexing for Long-Context Prefilling](https://arxiv.org/abs/2603.04460) | 小型 indexer 以线性复杂度预测"竖列与斜线"的重要性 | 高 |
| IX17 | [UniPrefill: Universal Long-Context Prefill Acceleration via Block-wise Dynamic Sparsification](https://arxiv.org/abs/2605.06221) | 混合架构的全注意力层做块级 top-p，被丢弃的 token 不再进入后续层 | 中 |
| IX18 | [vAttention: Verified Sparse Attention](https://arxiv.org/abs/2510.05688) | Top-K 加抽样，按给定的误差界自适应定预算 | 高 |
| IX19 | [Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse Attention](https://arxiv.org/abs/2611.01022) | NVFP4 存 KV、原生 FP4 稠密扫描选块的 4-bit 稀疏注意力 | 高 |
| IX20 | [SALS: Sparse Attention in Latent Space for KV cache Compression](https://arxiv.org/abs/2510.24273) | 在低维潜空间里选 token，只重构被选中的 key | 不适用 |
| IX21 | [Fathom: Per-Query Read Depth for Sparse Decoding over Offloaded KV Caches](https://arxiv.org/abs/2609.17652) | 卸载到主机的 indexer key 按通道位平面存放，按 query 决定读取位数 | 高 |
| IX22 | [UlaCache: Unified Logical Addressing for Sparse LLM Serving](https://arxiv.org/abs/2610.29820) | GPU 与 CPU 内存统一按逻辑槽位编址的 KV 存储层 | 高 |
| IX23 | [NOSA: Native and Offloadable Sparse Attention](https://arxiv.org/abs/2510.13602) | 用"查询无关的驱逐头"给相邻 decode 步的选择重叠率一个下界 | 高 |
| IX24 | [Unifying Sparse Attention with Hierarchical Memory for Scalable Long-Context LLM Serving](https://arxiv.org/abs/2604.26837) | 把多种粒度的稀疏注意力统一成五段流水线，配 GPU 与主机分层的 KV 管理 | 高 |
| IX25 | [Mosaic: Efficient CPU-GPU Coordinated Block-Sparse Attention for Long-Context Decoding](https://arxiv.org/abs/2605.07719) | 主机常驻 KV 时，把稀疏检索任务按优先级分给 CPU 与 GPU | 高 |
| IX26 | [DexAttention: Distributed Sparse Attention through Rapid Online Planning and Persistent GPU Execution](https://arxiv.org/abs/2611.23512) | 上下文并行下按稀疏掩码在线规划计算与通信 | 高 |
| IX27 | [SparseServe: Unlocking Parallelism for Dynamic Sparse Attention in Long-Context LLM Serving](https://arxiv.org/abs/2509.24626) | 未被选中的 KV 卸到主机以换取更大 batch | 中 |
| IX28 | [XM-Sparse: High-Throughput Sparse-Attention LLM Serving over Scale-up Memory Pools](https://arxiv.org/abs/2611.22280) | KV 与 indexer key 一起卸载到 scale-up 内存池 | 高 |
| IX29 | [LISA: Linear-Indexed Sparse Attention for Efficient Long Chain-of-Thought Reasoning](https://arxiv.org/abs/2607.19358) | 线性注意力与 Lightning-Indexer 选 Top-M 的门控混合 | 高 |
| IX30 | [Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](https://arxiv.org/abs/2609.38832) | 把注意力头当专家：token 路由到 K 个头，每个头只存自己的 token 子序列 | 高 |

**工程条目（31 张）**

| ID | 标题 | 主题 | 迁移 |
|---|---|---|---|
| EN01 | [vLLM-Ascend PR #17496：Support DeepSeek V4.1 decoder bounded replay](https://github.com/vllm-project/vllm-ascend/pull/17496) | SWA 回放：最后一个 KV 源层之后只算滑窗 token | 低 |
| EN02 | [vLLM-Ascend PR #18936：decoder bounded replay 扩展到 Model Runner V1 / V2](https://github.com/vllm-project/vllm-ascend/pull/18936) | SWA 回放的 runner 侧元数据与 PD 修正 | 低 |
| EN03 | [vLLM-Ascend PR #19321 / #20210：SWA bounded replay 与 PCP、DP 的组合](https://github.com/vllm-project/vllm-ascend/pull/19321) | 回放与 Prefill Context Parallel、DP 的协同 | 低 |
| EN04 | [vLLM-Ascend Graph Mode Guide 与 PR #12744：ACL Graph 约束与 Breakable ACL Graph](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html) | 图模式：MLA / SFA 后端只支持 UNIFORM_BATCH | 中 |
| EN05 | [vLLM-Ascend PR #16925：Add DeepSeek V4.1 framework support（压缩 / 共享 KV cache 分配）](https://github.com/vllm-project/vllm-ascend/pull/16925) | V4.1 的 KV cache 建模：压缩 KV、indexer K、compressor 状态、滑窗组 | 低 |
| EN06 | [vLLM 设计文档：Hybrid KV Cache Manager（通用混合 KV 协调器的适用边界）](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html) | 通用"full + 滑窗"协调器只支持两类注意力 | 低 |
| EN07 | [vLLM PR #58132：Decoder-side SWA bounded replay for DeepSeek-V4.1（上游）](https://github.com/vllm-project/vllm/pull/58132) | 上游的解码器侧回放 | 低 |
| EN08 | [SGLang DeepSeek V4 Roadmap（issue #23602）与 Cookbook V4 部署页](https://github.com/sgl-project/sglang/issues/23602) | V4 在 SGLang 的路线图与运行口径 | 中 |
| EN09 | [SGLang Ascend NPU 文档：DeepSeek-V4-Flash 教程与 Best Practice](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash) | 昇腾上 V4-Flash 的 SGLang 配方 | 中 |
| EN10 | [SemiAnalysis InferenceX：MI355X 上 SGLang 服务 DeepSeek-V4-Pro 的 26 天优化](https://inferencex.semianalysis.com/blog/mi355x-deepseek-v4-pro-sglang-110x-in-26-days) | AMD 侧 V4 的注意力算子补齐清单 | 高 |
| EN11 | [Huawei CANN cann_ops_transformer：稀疏 MLA 与 lightning indexer 的算子接口](https://atomgit.com/cann/ops-transformer/tree/master/torch_extension) | 昇腾稀疏注意力与索引器算子的接口面 | 低 |
| EN12 | [vLLM RFC #53563：SM90 Exact Fused DSA Prefill Indexer](https://github.com/vllm-project/vllm/issues/53563) | prefill indexer：打分与精确 Top-K 融合、免物化 | 高 |
| EN13 | [vLLM RFC #30055：Sharded Context Parallelism for DeepSeek DSA](https://github.com/vllm-project/vllm/issues/30055) | 上下文并行：indexer 不能按 TP 切分 | 高 |
| EN14 | [vLLM issue #31473：DeepSeek-V3.2 Performance Optimization Tracking](https://github.com/vllm-project/vllm/issues/31473) | V3.2 在 vLLM 上的开销清单 | 中 |
| EN15 | [vLLM 博客 DeepSeek-V3.2-Exp in vLLM 与 IndexCache 文档](https://vllm.ai/blog/2025-09-29-deepseek-v3-2) | DSA 的 KV 布局与跨层索引复用开关 | 低 |
| EN16 | [vLLM-Ascend PR #16422：Add DeepSeek V4.1 sparse attention operators（QLI V2 / Sparse Flash MLA / compressor）](https://github.com/vllm-project/vllm-ascend/pull/16422) | V4.1 在昇腾上的原生算子层 | 低 |
| EN17 | [vLLM-Ascend PR #9390 / #14633：NPU 上的 IndexCache 与 CANN LightningIndexer](https://github.com/vllm-project/vllm-ascend/pull/9390) | 昇腾 indexer 的跨步复用与 CANN 算子替换 | 低 |
| EN18 | [vLLM-Ascend PR #17354 / #13716：稀疏 Flash MLA 的两条量化路径（FP8 KV 与 BF16 KV）](https://github.com/vllm-project/vllm-ascend/pull/17354) | 昇腾稀疏注意力直接读量化分页缓存 | 低 |
| EN19 | [vLLM-Ascend issue #22898：用双核组并行化稀疏 KV gather 与注意力（A2）](https://github.com/vllm-project/vllm-ascend/issues/22898) | 稀疏注意力算子剖析：瓶颈在 Vector 核的 gather | 高 |
| EN20 | [HiSparse 设计：vLLM 上游设计文档与 SGLang 文档](https://docs.vllm.ai/en/latest/design/hisparse.html) | 全量 KV 放 host、GPU 只留热页的分层稀疏注意力 | 高 |
| EN21 | [SGLang 对 DeepSeek-V3.2（DSA / NSA）的支持：Day-0 博客、PR #11061 与优化路线图 issue #11989](https://www.lmsys.org/blog/2025-09-29-deepseek-V32) | SGLang 的 NSA 后端与优化清单 | 中 |
| EN22 | [FlashMLA README：V4.1 稀疏注意力 kernel 的接口、528 B / 288 B KV 格式与昇腾性能](https://github.com/deepseek-ai/FlashMLA) | 官方稀疏注意力 kernel 的接口与 KV 布局 | 高 |
| EN23 | [DeepSelect README 与算法说明：DSA 的 Top-K kernel（阈值过滤加 radix-select）](https://github.com/deepseek-ai/DeepSelect) | 官方 Top-K kernel 的能力边界 | 中 |
| EN24 | [DeepGEMM README：lightning indexer 的打分算子（fp8_fp4_mqa_logits 及分页版）](https://github.com/deepseek-ai/DeepGEMM) | 官方 indexer 打分算子 | 中 |
| EN25 | [FlashInfer Release Highlights：HCA decode 后端、V4.1 双 cache 稀疏 MLA 与 indexer / Top-K kernel（v0.6.18 至 v0.7.6）](https://flashinfer.ai/releases) | NVIDIA 侧 V4 / V4.1 注意力 kernel 的第三方实现 | 高 |
| EN26 | [vLLM-Ascend PR #18742：外部 FlashMLA decode 上 main（MRV2）](https://github.com/vllm-project/vllm-ascend/pull/18742) | 昇腾 MLA 解码后端 | 中 |
| EN27 | [vLLM-Ascend PR #17615：统一 MLA prolog 并衔接 DCP](https://github.com/vllm-project/vllm-ascend/pull/17615) | 昇腾 MLA 预处理融合与 decode context parallel | 中 |
| EN28 | [vLLM-Ascend PR #17180：A5 上的 C8-MXFP（FP8 KV cache 加 E8M0 scale）](https://github.com/vllm-project/vllm-ascend/pull/17180) | 昇腾 FP8 KV cache 格式 | 中 |
| EN29 | [SGLang 文档 Attention Backend：MLA 后端约束矩阵（含 Ascend MLA 一行）](https://docs.sglang.io/docs/advanced_features/attention_backend) | MLA 各后端的页大小、KV 精度与投机解码约束 | 不适用 |
| EN30 | [FlashMLA 技术说明：昇腾 950 上的稀疏注意力 forward kernel 设计](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive.md) | 昇腾稀疏注意力 kernel 的一手设计说明 | 高 |
| EN31 | [FlashInfer Release Highlights：MLA 的 FP8 KV、统一 planned wrapper、MTP 与 DCP、稀疏 MLA decode（v0.6.14 至 v0.7.6）](https://flashinfer.ai/releases) | NVIDIA 侧 MLA kernel 的形状与并行能力清单 | 高 |

### 1.3 直接以 DeepSeek 模型为实验对象的论文

| 卡 | 模型 | 硬件与软件 | 关键数字 |
|---|---|---|---|
| IX09 | DeepSeek-V3.2（另 GLM-5.3） | 昇腾 910C、CANN 9.1.0 | kernel 时延 −28.7%（TP） |
| IX01 | V3.2 / V3.2-Exp | B200、TensorRT-LLM | Top-K 1.88×，TPOT −7.52% |
| IX02 | V3.2、GLM-5.2 | SGLang | TTFT 1.94× / 1.86× |
| IX03 | V3.2 | 8×H200、SGLang | TTFT 20.963 s → 13.120 s |
| IX05 | V4-Flash、GLM-5.3 | 8×B200、SGLang | 1M prefill 1.3–1.6× / 1.6–1.8× |
| IX14 | V4-Flash（0731） | 硬件未具名 | decode 池容量 +34.0% |
| IX28 | V3.2、GLM-5.3（模拟负载） | 8×B300、SGLang | 相对 HiSparse 1.57–1.75× |
| IX29 | R1-Distill-Qwen 1.5B / 7B | A100、eager | 每样本延迟 −23.9%（1.5B；7B 由 318.7 s 降到 235.9 s） |
| ML09 | R1、Kimi-K3 | Rubin | 相对 FP8 MLA 的 kernel 最高 2.82×（R1；Kimi-K3 为 2.71×） |
| ML07 | V3.1、LongCat-Flash-Thinking | 8×Hopper | 长输出解码的端到端解码吞吐最高 1.91× |
| ML03 | V3.1-Base（校准转换） | 8×H20-3e | 吞吐 +22.42–34.97% |
| ML04 | V3-0324、Kimi-K2-Base | FlashAttention-3 实现 | decode 1.79× / 1.93× |
| ML13 | V2-Lite、JoyAI-Flash（Moonlight 只做输出一致性） | SGLang 扩展 | agent_meta 负载下比精确前缀多回收的 token：V2-Lite 77.2%，JoyAI-Flash 82.7%（其余四种负载只有 0.04%–26.3%） |
| ML11 | V2-Lite（另 Moonlight、MiniCPM3） | A100 80GB | V2-Lite 上容量 3.96×，256K 输入的 decode 吞吐 2.51× |
| ML12 | DeepSeek-Coder-V2-Lite-Instruct、Moonlight、GLM-4.7-Flash、GLM-5.2-FP8（精度）；GLM-4.7-Flash（TPOT） | 2×H20、TP2、batch 1 | TPOT 快 1.10×（6.56 ms → 5.97 ms；GLM-4.7-Flash，512 输入 / 512 输出） |
| ML01 | R1 形态 | 模拟器（按 32×B200 配置） | 层重排后 decode 阶段注意力块的时延最多降到 1/103.12 |
| ML06 | V3 的 128 头配置 | 昇腾 910 | 算力利用率最高 86.8% |
| ML02 | DeepSeek-v3 与 Kimi K2 的注意力层 | 昇腾 NPU 与 GPU | 注意力吞吐最高 3× / 3.24× |
| HA10 | 以 V4.1 的 CED 为原型（Qwen3-1.7B） | Megatron-LM | 参数 −20.2% |
| HA21 | DSpark（仅据摘要） | 摘要未给 | 256K 解码 +45% |

在昇腾上实测的论文只有 6 篇：ML02、ML06、IX09、IX10（NPU 64G 上 256K 的 TTFT 1.71×，对象是 Qwen）、ML16（单卡 910B，只用合成 token 测系统效率）与 HA26（昇腾 310P，对象是线性注意力）。

## 2. MLA：选路、kernel、量化与缓存

按五个小节排列：两种等价实现的取舍与并行切分；解码 kernel；KV 量化；缓存与服务化；把现有模型转换成 MLA。

##### ML01. [Rethinking LLM Inference Bottlenecks: Insights from Latent Attention and Mixture-of-Experts](https://arxiv.org/abs/2507.15465)

- **来源**：论文（arXiv 预印本） · 2025-07-21
- **摘要**：传统观点是注意力受内存带宽限制、FFN 受算力限制。论文用算术强度分析 DeepSeek-R1 形态的 MLA 与 MoE。不做权重吸收（先解压 K、V 的 MHA 形式）时，decode 的 K 解压与核心注意力访存量随 batch 与上下文线性增长，batch 128、上下文 4096 时占注意力块时延的 59% 与 40%；做权重吸收（直接用 latent 的 MQA 形式）后，K 解压的成本降为 1/L，算术强度约为 100（FlashMLA 复用 latent 后约为 200），接近加速器的脊点，代价是打分层的 FLOPs 增至 4 倍，prefill 最多慢 2.21×；层重排后 decode 阶段注意力块的时延最多降到 1/103.12（按 32×B200 配置的建模值）。吸收之后所有 head 共享同一份 latent，TP 下每张卡仍存整份、算术强度按 TP 度下降，所以 decode 适合用 DP。端到端数字来自按 B200 配置的模拟器（用 H100 做节点级校验）。属于分析与模拟研究，无开源；主要结果不是实测。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：算子 / 通信
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。属于结论性分析。vLLM 上游已有按"头维乘后端乘 TP"的 MHA 与 MQA 阈值表，不需要新 kernel；vLLM-Ascend 的 MLA 层统一走同一个 forward，本轮没有看到等价的阈值调优表（未核实是否存在），可以参照论文的算术强度推导、结合 A3 与 A5 的算力带宽比补一张。
- **DeepSeek 栈组件**：无

##### ML02. [TyphoonMLA: A Mixed Naive-Absorb MLA Kernel For Shared Prefix](https://arxiv.org/abs/2509.21081)

- **来源**：论文（arXiv 预印本，华为） · 2025-09-25
- **摘要**：MLA 的吸收式 kernel 在 decode 下受算力限制，利用不了共享前缀带来的数据复用。TyphoonMLA 在 prefill 结束时把共享前缀对应的 latent 额外上投影为逐头的 K/V 常驻显存：decode 时共享段走非吸收式注意力（乘加系数 40，吸收式为 136），非共享段仍走吸收式，两路用 log-sum-exp 合并；batch 低于阈值（按 DeepSeek-V3 的参数与昇腾 NPU 的算力带宽比算得 61，实现取 64）时回退为纯吸收式。昇腾 NPU 上注意力吞吐最高 3×，GPU 上最高 3.24×，估计的端到端最高 1.48×，HBM 额外约 3%。不改模型；昇腾实现基于 CANN 与 CATLASS 自研吸收式 kernel，代码开源。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。需要三处改动：共享前缀 KV 的展开副本及其生命周期管理（前缀块被驱逐或被多个请求共享时要同步）；新的两段式 kernel 与 log-sum-exp 合并；调度器按 batch 选择路径。vLLM 上游的 MLA 层已是 prefill 走 MHA、decode 走 MQA，但共享前缀的 latent 没有常驻的展开副本；vLLM-Ascend 用融合 prolog 写 latent 缓存，需要增加"前缀段另写一份展开 K/V"的缓存规格。V4.1-Flash 的 decode 只读 Top-K 选中的 latent，展开副本是否划算取决于 Top-K 的命中率。
- **DeepSeek 栈组件**：无

##### ML03. [GQLA: Group-Query Latent Attention for Hardware-Adaptive Decoding](https://arxiv.org/abs/2605.15250)

- **来源**：论文（arXiv 预印本） · 2026-05-14
- **摘要**：MLA 的上投影逐头独立，展开后的 KV 不能像 GQA 那样按组切分，TP=8 时 latent 在每个 rank 上复制。GQLA 让每组若干 query 头共享一组 K/V 上投影，同一份权重支持两条等价路径：吸收式路径缓存 576 维 latent；GQA 路径物化 8 组 K/V（5120 B/token），可以随 TP 切分（TP=8 时每卡 640 B）。按 DeepSeek 的配置，TP=1 下的算术强度约为 242 FLOPs/byte，接近 H800 的 BF16 拐点 295、远高于 H20-3e 的 31，因此算力强的卡适合吸收式、算力弱的卡适合 GQA 路径，TP=8 时 GQA 路径在两种卡上都占优。校准转换后的 DeepSeek-V3.1-Base 在 8 张 H20-3e、TP=8 上，GQA 路径的输出吞吐比吸收式高 22.42–34.97%（容量调优后高 50.07%）。转换不做梯度更新，八项平均 77.79%（原 77.84%），但 WikiText-2 困惑度由 3.21 升到 6.05。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：算子 / 通信 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要模型侧改造（组共享的上投影，预训练或校准转换），现有 DeepSeek 检查点不能直接使用。vLLM 上游的 MLA 层按单 KV 头实现，vLLM-Ascend 的缓存规格以每个 TP rank 持有完整 latent 为前提；GQA 路径本身可以复用通用 GQA kernel，但对 V4.1 需要重训，不宜作为工程项。
- **DeepSeek 栈组件**：无

##### ML04. [TPLA: Tensor Parallel Latent Attention for Efficient Disaggregated Prefill and Decode Inference](https://arxiv.org/abs/2508.15881)

- **来源**：论文（arXiv 预印本） · 2025-08-21
- **摘要**：MLA 在 TP 下每个 rank 都要持有完整的 576 维 latent，KV 不随并行度缩减。TPLA 把 latent 按特征维对半切到两张卡：每个 rank 用全部 query 头对自己的分片做吸收式注意力，输出经投影分片后 all-reduce；RoPE key 在各卡复制。为了让分片上的 RMSNorm 与 softmax 近似全局值，用 PCA 或 Hadamard 正交变换重参数化权重并校准比例系数。只在 decode 使用，prefill 仍走原 MLA。DeepSeek-V3-0324 与 Kimi-K2-Base 在 32K 上下文下 decode 吞吐为 MLA 的 1.79× 与 1.93×；不训练直接转换时 DeepSeek-V3 八项平均由 72.10 降到 68.00。FlashAttention-3 实现，BF16；精度损失不可忽略。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：通信 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要权重重参数化（在校准集上做 PCA）、新的注意力层实现（每卡全部头乘以部分 latent），并且 prefill 与 decode 使用不同的权重形态。vLLM 上游的 MLA 层按单 KV 头实现，vLLM-Ascend 的缓存规格以每个 TP rank 持有完整 latent 为前提；改造涉及 KV cache 规格、权重加载与 TP 通信。它与"用 DP attention 让每卡持有全部头"的现行做法方向相反，只有在 DP 用不上（单请求长上下文）时才有参考价值。
- **DeepSeek 栈组件**：无

##### ML05. [Hardware-Efficient Attention for Fast Decoding](https://arxiv.org/abs/2505.21487)

- **来源**：论文（arXiv 预印本） · 2025-05-27
- **摘要**：decode 时 MHA 的算术强度约为 1，MLA 因为同一份 latent 既当 K 又当 V 而约为 2 倍头数；但 MLA 只有一个 latent 头，TP 下每个 rank 都要复制整份 latent。GLA 把 latent 拆成多个 latent 头，每组 query 头只访问本组的 latent 头，因此可以随 TP 切分而不复制；GTA 把 K 与 V 绑定成一个状态、只对一半 key 维做 RoPE，KV 缓存相对同组数的 GQA 减半。配套 kernel 用软件流水、warp 专业化与协作式分页地址计算，page size 1 与 64 同速。H100 上 GLA kernel 在 query 长度 1 时比 FlashMLA（2025-03-28 版本）快约 20%，长度 2 时超过 2×。需从头训练，质量只在不超过 1.47B 的模型上验证，服务实验用的是模拟结构；kernel 开源。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：算子 / 通信 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。GLA 需要模型侧从头训练，现有 DeepSeek 检查点不适用。可以单独借鉴的是 kernel 工程点：协作式分页地址计算让 page size 1 不降速。但 vLLM-Ascend 的 V4.1 路径使用 block size 128 的分页缓存并要求与 ACL Graph 捕获兼容，收益需要在该前提下重测。
- **DeepSeek 栈组件**：无

##### ML06. [AMLA: MUL by ADD in FlashAttention Rescaling](https://arxiv.org/abs/2509.25224)

- **来源**：论文（arXiv 预印本；面向昇腾的 MLA kernel） · 2025-09-24
- **摘要**：MLA 解码时 FlashAttention 要把 FP32 的输出块常驻片上缓冲：整块 256 KB，按 Cube 与 Vector 核 1:2 的比例摊到每个 Vector 核是 128 KB，已要与 192 KB 片上缓冲里的其他操作数争用，开 MTP 后再翻倍；于是在线 softmax 的重缩放只能绕全局内存。AMLA 利用 FP32 与 INT32 的位对应，用全局内存上的 INT32 原子加法修改指数域来完成重缩放，把流水压缩成三段，并配预载流水与分层 tiling。昇腾 910（论文称集成于 CloudMatrix384，双 die）上 batch 96、128 头、query 长度 2、KV 长度 16384 时耗时 1427 µs，达理论峰值 FLOPS 的 86.8%；同一测试点 GPU 为 1314 µs、67.4%。BF16 计算，不改模型；论文称 kernel 已集成进 CANN、将开源，截至 v1（2025-09-24）未见代码。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。主雷达的 M4 节有一行速查条目，本卡是它的展开。算法思想（指数域整数加与误差补偿）可以借鉴到 vLLM-Ascend 的 MLA kernel，论文称算子已集成进 CANN，没有说明在哪个算子包，框架侧的改动点只是接入新算子。论文是稠密 MLA kernel，V4.1-Flash 需要的是带 Top-K 稀疏索引与压缩 KV 的版本；而且按论文表格，GPU 基线在全部 12 个测试点的绝对时延都更低，昇腾的优势是利用率而不是延迟。硬件不是 A5，收益需要在 A5 上重测。
- **DeepSeek 栈组件**：无

##### ML07. [SnapMLA: Efficient Long-Context MLA Decoding via Hardware-Aware FP8 Quantized Pipelining](https://arxiv.org/abs/2602.10718)

- **来源**：论文（arXiv 预印本，美团 LongCat 团队与清华大学） · 2026-02-11
- **摘要**：MLA KV cache 的两部分数值特性不同：RoPE key 的动态范围达到正负 10 的 3 次方量级，FP8 量化后均方误差高一个量级；内容 latent 集中在正负 10 以内。SnapMLA 只对内容做逐 token 的 FP8 E4M3 量化，RoPE 保持 BF16，并把 RoPE 项除以内容的 scale，使其与 FP8 部分在同一数值域累加。value 沿归约维继承逐 token 的 scale，无法在矩阵乘之后反量化，于是把 scale 乘进注意力概率矩阵，对概率分块动态量化并把它的 scale 并入在线 softmax。8 张 Hopper GPU、16K–128K 上下文、DP/TP 为 1/8、4/2、8/1 下，DeepSeek-V3.1 与 LongCat-Flash-Thinking 在长输出解码负载下的端到端解码吞吐最高 1.91×，精度接近 BF16。不改模型；自定义 CUDA kernel，代码开源。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：量化 / 算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。算法层（内容 FP8 加 RoPE BF16、逐 token scale、scale 融入概率矩阵）与硬件无关，可以在 vLLM 的 KV cache 规格与 MLA 解码 kernel 里实现；kernel 绑定 Hopper 的 FP8 矩阵指令与 TMA，移植到昇腾要按 Cube 指令约束重写。vLLM-Ascend 已有 FP8 E4M3 的 QuantFlashMLA 适配，但目前限定于 Kimi-K3 的 DSpark 草稿层，且需要硬件支持 FP8 attention。
- **DeepSeek 栈组件**：无

##### ML08. [ThriftAttention: Selective Mixed Precision for Long-Context FP4 Attention](https://arxiv.org/abs/2605.23081)

- **来源**：论文（arXiv 预印本） · 2026-05-21
- **摘要**：FP4 注意力在长上下文下精度明显下降。论文由一阶误差界指出，量化误差正比于该 key 的注意力权重，因此集中在少数高分块。ThriftAttention 用 query 块与 key 块的均值点积打分，每个 query 块选 Top-k 个 key 块用 FP16 计算，其余用 NVFP4，两路经 online softmax 合并，实现为单个 CUDA kernel。只把 5% 的块提升到 FP16，就平均恢复了 FP4 到 FP16 差距的 89.1%；单卡 RTX PRO 6000 Blackwell 上 decode kernel 比 FlashAttention-2 快 3–5.5×，Qwen3-8B 在 131K 上下文的端到端生成约快 2×。不改模型，代码开源；但要同时保存 FP16 与 FP4 两份 cache（显存增加 28%），只在单卡、batch 1 下测 kernel；实验对象是 MHA 与 GQA 模型，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：量化 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。依赖 Blackwell 的 FP4 张量核与自写的 CUDA kernel，并要双格式的缓存；vLLM 上游需要新增注意力后端。vLLM-Ascend 侧没有 FP4 注意力（FP8 注意力也只在 A5 可用），V4.1 的量化稀疏 MLA 由 QSMLA 承担，要做"按块混合精度"属于 CANN 算子级改动。对 V4.1-Flash 的直接启示是一条判据：FP4 主 KV 的误差集中在少数高权重块上，如果 A5 上出现长上下文精度问题，可以优先评估对高权重块保留高精度。
- **DeepSeek 栈组件**：无

##### ML09. [NVFP4-MLA: Unified FP4 KV-Cache Storage and Attention Computation for Multi-Head Latent Attention](https://arxiv.org/abs/2611.18972)

- **来源**：论文（arXiv 预印本） · 2026-11-13
- **摘要**：MLA 的同一份 latent 既沿通道归约（算注意力分数）又沿 token 归约（加权求和 value），单一方向的块缩放格式难以兼顾。NVFP4-MLA 让 512 维 NoPE latent 用 16×16 的二维块缩放，query、key 与 softmax 概率一并量化，两个矩阵乘都跑 FP4 Tensor Core，64 维 RoPE key 另加残差。DeepSeek-R1 上九项基准均值 59.82（BF16 为 59.80），KV cache 由 70,272 降到 21,960 B/token；NVIDIA Rubin 上 kernel 比 FP8 MLA 最多快 2.82×（batch 8–1,024、KV 2–128K）。不改模型，TensorRT-LLM 实现，未给开源地址；只在 Rubin 上评估且未点名具体型号。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：量化 / 算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。上游 vLLM 已有 `nvfp4_ds_mla` 这一种 KV cache dtype（352 B/token，仅 SM100），但该方案需要 FP4 块缩放的矩阵乘、16×16 二维块布局、16 token 的 BF16 ring 与投机解码回滚，属于新 kernel、新 cache 布局加 PD 传输格式的组合改动。vLLM-Ascend 侧依赖 CANN 提供 FP4 矩阵指令与对应算子，不是框架侧能独立完成的。
- **DeepSeek 栈组件**：无

##### ML10. [AscMLA: Unlocking FP4 Efficiency for Long-Context MLA Decoding through Asymmetric Scaling](https://arxiv.org/abs/2611.26106)

- **来源**：论文（arXiv 预印本） · 2026-11-19
- **摘要**：MLA 的注意力分数沿通道归约、加权求和沿 token 归约，同一份 NVFP4 载荷无法同时喂给两个矩阵乘。AscMLA 只存一份 E2M1 码字：先按 V 逐 token 量化得到共享码字，再逐 16 通道块拟合 K 的 scale；注意力分数用 NVFP4 矩阵乘，value 侧把 V 的 scale 折进概率，省掉反量化。缓存 356 B/token，比 FP8 少 38.2%；40 个形状上比 TRT-LLM 的 FP8 实现几何平均快 1.35×，但注意力输出的相对误差最高 13.37%。不改模型，FlashInfer 加 SGLang 实现，未给开源地址；端到端精度只在 Kimi-K2.6 与 K3 上测了 GPQA-Diamond，不含 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：量化 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要新 kernel（原生 NVFP4 与 MXFP8–MXFP4 的矩阵乘、scale 多缓冲）和新的缓存写入 kernel。上游 vLLM 的 `nvfp4_ds_mla` 是 FP8 RoPE、没有独立的 V scale，与 356 B/token 的布局不同；vLLM-Ascend 的 A5 打包缓存按代码注释只有一套 scale，没有 K、V 两套视图，要改需要算子与缓存规格同时动。
- **DeepSeek 栈组件**：无

##### ML11. [RoLaQ: Joint Rotation and Range Calibration for 2-Bit KV Caches in Multi-Head Latent Attention](https://arxiv.org/abs/2610.20686)

- **来源**：论文（arXiv 预印本） · 2026-10-14
- **摘要**：MLA 的共享 latent 被 2-bit 量化后，误差会经 K、V 两个上投影以不同权重传到输出，重建增益还会改变预测的尺度。RoLaQ 在 K、V 投影的子空间内学习一个共享旋转，逐层学习量化阈值以保持单位响应，并用冻结的 BF16 教师以 KL 加注意力输出损失做校准（A100 上约 22 分钟）；RoPE key 保持 BF16。三个 MLA 模型上 2-bit 精度最高：DeepSeek-V2-Lite 46.7（BF16 49.4）。SGLang 加 Triton 的实现在 A100 80GB 上 KV 容量为 BF16 的 3.96×，256K 输入的解码吞吐 2.51×，但 1K–2K 输入时反而为 0.88×。不重训权重，代码开源；实验模型为 DeepSeek-V2-Lite、Moonlight 与 MiniCPM3。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：量化 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要逐层的稠密旋转矩阵（写路径上 512×512）、INT2 打包与解包 kernel，以及新的 KV cache dtype；上游 vLLM 的 dtype 枚举里没有 2-bit MLA latent 的条目。精度只在 4B–16B 模型上验证；短上下文下量化与解包的开销会抵消收益，serving 只在 DeepSeek-V2-Lite 加 A100 上测过。
- **DeepSeek 栈组件**：无

##### ML12. [RAQ-MLA: Role-Aware Quantization for Multi-Head Latent Attention Caches](https://arxiv.org/abs/2610.33625)

- **来源**：论文（arXiv 预印本） · 2026-10-24
- **摘要**：MLA 缓存的两个张量角色不同：positional key 贡献了 92.5% 的注意力分数归因，而 latent 的缓存误差主要经 value 抵达输出。RAQ-MLA 据此分别处理：latent 逐 token 用 INT2，并按 value 侧误差拟合可逆变换；位置 key 逐通道用 INT4，按位置 query 拟合变换。整份 cache 约 2.47 bit/元素（BF16 的 1/6.47），四个 MLA 模型的均值与 BF16 相差不到 0.5 点。不改模型，vLLM 实现在 GLM-4.7-Flash 上（2×H20、TP2、batch 1、512 输入 / 512 输出）TPOT 快 1.10×，输出 1K–8K 时快 6.8–9.0%，无代码；实验模型为 DeepSeek-Coder-V2-Lite-Instruct、Moonlight-16B-A3B、GLM-4.7-Flash 与 GLM-5.2-FP8，精度只在不超过 128K 的上下文上验证。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：量化 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要新的 KV cache dtype（latent INT2 与位置 key INT4 在页内混排）、页封口时量化，以及写路径上融合 512×512 变换矩阵的 kernel；vLLM 侧要改 MLA 的 RoPE key 读路径，vLLM-Ascend 侧依赖 CANN 算子支持。角色分析只基于 GLM-4.7-Flash，DeepSeek 系模型只出现在主表；方法依赖 RoPE key，对 NoPE 模型不适用。
- **DeepSeek 栈组件**：无

##### ML13. [Irminsul: MLA-Native Position-Independent Caching for Agentic LLM Serving](https://arxiv.org/abs/2605.05696)

- **来源**：论文（arXiv 预印本） · 2026-05-07
- **摘要**：智能体负载每一轮都把相同的 token 挪到新位置，精确前缀缓存在第一个分歧处失效；已有的位置无关缓存面向 GQA，命中后要修正整份 K。Irminsul 利用 MLA 的 KV 行可以分解为不带位置的 512 维 latent 与带 RoPE 的 64 维 key：按内容分块并做内容寻址，命中时只对那 64 维做一次相对旋转，绝对位置小于 32 的首块仍走普通 prefill 以避开 attention sink；布局是跨会话共享的 latent 池加每请求的 RoPE key 池。旋转误差为 4.7×10⁻³（相对 L2，BF16）。在 DeepSeek-V2-Lite、Moonlight-16B-A3B、JoyAI-Flash 三个 MLA MoE 模型上评估；agent_meta 负载下比精确前缀多回收的 token 在 DeepSeek-V2-Lite 上为 77.2%、在 JoyAI-Flash 上为 82.7%（sysvar、compact、rerank、tool_variants 四种负载下精确前缀已覆盖 74–100%，只多回收 26.3%、0.4%、0.04%、0.04%），Moonlight 只做输出一致性验证；每次命中节省 63% 的 prefill 能耗（序列长 4096）。不改模型；扩展 SGLang 的 RadixCache；回收率在"观察者模式"下测得，端到端 TTFT 收益未测，未见开源。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。vLLM 上游的前缀缓存以 token 序列的哈希为键，改成内容哈希需要新的缓存索引（跨会话的 latent 池加每请求的 RoPE key 池）以及重排后的块语义，属于 KV 元数据与调度层改动；kernel 侧要在加载 latent 时对 RoPE key 施加旋转，vLLM-Ascend 需要在 MLA 的 prefill 路径里新增这一步，或先走 gather、旋转、scatter 的非融合路径。它给出的"NoPE 分量可复用、RoPE 分量须修正"这一逐分量判据最可用；但它不能直接用于 V4 的 HCA 层，也不适用于 V4.1-Flash 的压缩 KV 与跨层共享结构。
- **DeepSeek 栈组件**：无

##### ML14. [When the KV Cache Is Slower Than the GPU: Scaling Remote KV Tiers for Context-Parallel Prefill](https://arxiv.org/abs/2610.21500)

- **来源**：论文（arXiv 预印本） · 2026-10-15
- **摘要**：生产环境给 vLLM 引擎加远程 KV 层（LMCache 加 Valkey）之后，16K 提示的 p99 TTFT 从 3.96 s 升到 17.3 s。回放生产请求流发现：16K 的提示重算只要 0.31 s，从远程层加载却要 0.88 s；同步加载在 PCP8 下会卡住全部 8 个 rank，命中密集时队列失稳（p99 达 83.32 s，GPU 利用率 7%）。由此给出成本模型：命中划算要求带宽超过"每 token KV 字节数乘 prefill 速率"（GLM-5.3 在 B300 上为 2.53 GB/s），且提示长度超过约 17K token（每次命中约有 0.33 s 的固定开销）。改进是把 MLA 的 KV 存储按 chunk 序号分给各 PCP rank、远程层按 rank 分区（读取带宽由 1.71 升到 10.76 GB/s）、异步加载。命中密集的请求流 p99 从 83.32 s 降到 0.67 s，prefill 吞吐提高 14%。不改模型；vLLM 0.31.0 加 LMCache 0.5.5 的补丁，称已提交上游；每种条件只跑一次，只测了 prefill；实验对象是 GLM-5.3。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。改动集中在 LMCache 与 vLLM 调度器的 KV 查找语义，核心引擎不需要新 kernel。在 vLLM-Ascend 上落地需要 PCP 路径对 V4.1 生效，并且分片的前提是各 rank 在 all-gather 之后持有同一份 latent。最直接可用的是那条判据：先量出 A3 与 A5 的 prefill 速率和每 token 的 KV 字节数，再决定要不要开远程 KV 层。
- **DeepSeek 栈组件**：无

##### ML15. [Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in Any Transformer-based LLMs](https://arxiv.org/abs/2502.14837)

- **来源**：论文（arXiv 预印本） · 2025-02-20
- **摘要**：把现成的 MHA 或 GQA 模型改成 MLA 以获得 latent KV cache，难点是 RoPE 与低秩压缩不兼容，又不能从头预训练。MHA2MLA 分两步：先按各二维频率子空间对注意力分数的贡献排序，只保留少数子空间带 RoPE，其余转为 NoPE；再对 NoPE 的 K 投影与 V 投影的拼接矩阵做联合 SVD，得到 MLA 的下投影与上投影，直接复用预训练参数。之后只需要约 0.6% 到 1% 预训练数据量的继续训练。Llama2-7B 上 KV cache 减少 92.19%（latent 维度 64 加 Int4 量化），LongBench 只降约 1%；latent 维度 16、BF16 时压缩到 12.5%，降 2.3%。需要继续训练，不是免训练的；训练细节公开，推理走标准 MLA 流程；只在 Llama2 与 SmolLM 上验证，未报告推理吞吐；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 量化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要模型侧继续训练才能恢复精度。转换后的几何不在上游 MLA 支持的 head size（320、512、576）与 FlashInfer 的 RoPE 维度约束之内，昇腾原生 FlashMLA 又要求 latent 512 维、RoPE 64 维，要服务这类模型必须补 kernel 适配。DeepSeek 系模型本身已是 MLA，无需转换；这条路线只对"想借 MLA 省 KV 的非 DeepSeek 模型"有意义。
- **DeepSeek 栈组件**：无

##### ML16. [MLAfication: Efficiently Enabling High-Fidelity MLA for Modern LLMs](https://arxiv.org/abs/2610.17202)

- **来源**：论文（arXiv 预印本） · 2026-10-12
- **摘要**：把 MHA 或 GQA 模型改成 MLA 时，QKNorm 的逐 token 归一化因子使 key 的上投影无法吸收进 query 投影，MoE 又怕全参数微调扰动路由。MLAfication 用每层每个 KV 头一个校准常数取代 KNorm 的逐 token 分母并折进上投影，不需要额外的 cache 或自定义 kernel；恢复训练改为对原模型做 KL 蒸馏，只更新 QKV 一侧被改动的参数（Qwen3-8B 只有 0.91B 可训练，Qwen3-30B-A3B 只有 0.50B）。单卡 H200、vLLM、16K 加 16K、并发 256 下，Qwen3-30B-A3B 的 FP8 MLA-128 吞吐为 BF16 GQA 的 5.35×，配 Int4 KV 后 cache 减少 94.73%；另在单张昇腾 910B（CANN 9.1）上，MLA-128 在 12 个负载中的 11 个超过基线，几何平均吞吐比 1.932×。需要蒸馏训练，质量并非无损；昇腾上的结果只用合成 token 测系统效率；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 量化 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。转换本身要模型侧蒸馏训练。推理侧 latent 维度 256 与 512 落在上游 MLA 支持的 head size（320、512、576）之内，latent 128 需要另行适配；昇腾上 latent 256 不被支持，28 个头在 latent 512 时要补到 32。对已是 MLA 的 DeepSeek 系模型无需转换；它给出的"latent 宽度是容量旋钮"的吞吐曲线，可以作为昇腾上评估窄 latent MLA 的参照。
- **DeepSeek 栈组件**：无


## 3. Hybrid attention（SWA / CSA / HCA）：层模式、KV 持久化与回放

按九个小节排列：同代 hybrid SWA 生产模型；把稠密模型适配为滑窗与残留全局层的降级；"浅 prefill、深 decode"与循环深度；压缩注意力（CSA 与 HCA 的同类设计）；混合模型的前缀缓存与回放；投机解码的草稿器；服务化与并行布局；昇腾。

##### HA01. [Full-Pipeline Inference Optimization for MiMo-V2.5 Series: Pushing Hybrid SWA Efficiency to the Limit](https://arxiv.org/abs/2607.13095)

- **来源**：论文（arXiv 预印本，小米 MiMo 团队） · 2026-07-14
- **摘要**：Hybrid SWA 的理论收益（注意力计算与 KV 约为全注意力的 1/7）在生产中受限于 KV 管理、前缀命中与分层存储。论文基于 SGLang v0.5.5 为 MiMo-V2.5-Pro（70 层：60 层滑窗 128、10 层全注意力，MoE）重构 KV 系统：全注意力池与滑窗池分离，滑窗层按窗口大小持久化；前缀树按"窗口安全长度"匹配，每个 chunk 结束即释放窗外 KV，并处理"全注意力层命中而滑窗层未命中"时的状态修复；配设备、主机、远端存储三级缓存与亲和路由。生产口径：KV 命中率均值 93%，prefill 的专家并行减半使端到端提升约 40%，长请求 TTFT P90 降 30.5%。无需训练，部分优化已回馈 SGLang；未给 GPU 型号与 batch，实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。机制上对应 vLLM 上游已有的混合 KV cache group（滑窗组加全注意力组）与前缀命中的尾部连续块规则，不需要新 kernel，但要补"chunk 结束即释放窗外 KV"与设备、主机两级的滑窗状态同步修复。vLLM 上游与 vLLM-Ascend 对 V4.1 选了另一个设计点：滑窗层不参与前缀缓存、命中后靠回放补窗；是否改走"滑窗 KV 持久化并参与命中"需要与回放方案在同一硬件上对比后再定。
- **DeepSeek 栈组件**：无

##### HA02. [MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)

- **来源**：官方技术报告（arXiv 预印本，小米） · 2026-01-06
- **摘要**：309B 总参数、15B 激活的 MoE 模型：48 层里 39 层是滑窗 128、9 层是全局注意力（每 5 个滑窗层接 1 个全局层，首个 block 用全局注意力），每个头带加在 softmax 分母上的可学习 sink bias；MTP 块用滑窗加稠密 FFN。作者称长上下文下 KV cache 与注意力计算降近 6×（未给口径；全局层 4 个 KV 头、滑窗层 8 个，按层数比约 5.3×）；消融显示滑窗 128 优于全全局层而滑窗 512 明显退化，去掉 sink bias 则通用基准下降；3 层 MTP 在 16K 输入 1K 输出下解码加速 1.82–2.70×。需从头训练，权重开源；不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。vLLM 上游已有 MiMo-V2-Flash 的实现（`vllm/model_executor/models/mimo_v2.py`，按 `hybrid_layer_pattern` 建滑窗层并传入逐层窗口与 sink bias），不需要新 kernel；vLLM-Ascend 需确认滑窗加 sink 的注意力后端在 ACL Graph 下的逐层元数据。对 V4.1-Flash 本身没有迁移需求，价值是"固定周期 hybrid SWA 加 sink"这一同代设计的对照。
- **DeepSeek 栈组件**：无

##### HA03. [Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604)

- **来源**：官方技术报告（arXiv 预印本，Step 系列） · 2026-02-11
- **摘要**：196B 总参数、11B 激活的 MoE 模型：首个全局注意力层之后，每个 hybrid block 由 3 个滑窗 512 层加 1 个 GQA 全注意力层组成；滑窗层的查询头由 64 增到 96，并用逐头门控充当数据相关的 sink；8 个 KV 头对齐 8 路 TP；MTP-3 的草稿头同样用滑窗。作者在 30B-A3B 上的消融给出：以该布局的注意力 FLOPs 为 1.00，全注意力为 2.68（decode）与 2.90（prefill），滑窗层加头后为 1.01 与 1.02；100B-A10B 上门控比 sink 高 1.97。选滑窗而不选线性注意力的理由是线性注意力的状态更新不利于投机解码的树形草稿与并行验证。需从头训练，权重开放；速度数字来自 FLOPs 与模拟延迟，不是实测；不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。vLLM 上游已有 Step 3.5 的实现（`vllm/model_executor/models/step3p5.py`：只有 `layer_type == "sliding_attention"` 的层传逐层窗口，门控由 `g_proj` 实现），对 V4.1-Flash 没有迁移需求。可借鉴点在模型侧——滑窗层增加查询头、用门控代替 sink；昇腾侧只需确认滑窗加门控路径在 ACL Graph 下可捕获。
- **DeepSeek 栈组件**：无

##### HA04. [SWAA: Sliding Window Attention Adaptation for Efficient and Quality Preserving Long Context Processing](https://arxiv.org/abs/2512.10411)

- **来源**：论文（arXiv 预印本） · 2025-12-11
- **摘要**：全注意力模型直接换成滑窗注意力会长上下文崩溃（Qwen3-4B-Thinking 上 LongMemEval 由 73.0 跌到 3.2），原因是训练与推理失配、远处通路中断。SWAA 组合四个手段：只在 prefill 用滑窗、decode 回到全注意力；全注意力层与滑窗层交错；保留开头若干 sink token；LoRA 微调——单用任何一个都无效。SFT 加交错层加全注意力 decode 得到 73.2（全注意力 73.0）；单张 H100、vLLM、128K 输入 512 输出下，加上全注意力 decode 后 TTFT 从 1681.44 s 降到 963.39 s。需要 LoRA 权重并改 FlashAttention-2 kernel，代码公开；效率只有一个工作点，实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。配方简单但需要模型侧的 LoRA 权重。vLLM 侧需要"保留开头 token 加窗口"的掩码与"prefill 滑窗、decode 全注意力"的按阶段掩码——现有滑窗后端在 decode 阶段同样只看窗口，不能直接复用；vLLM-Ascend 还需对应的注意力算子变体。V4.1-Flash 已内建滑窗 128，不需要这套适配；可参考的是两条工程结论：全注意力 decode 不省 KV 内存，交错层会破坏窗口外 KV 的可复用性。
- **DeepSeek 栈组件**：无

##### HA05. [NLL-Guided Full-Attention Layer Selection for Training-Free Sliding-Window Adaptation](https://arxiv.org/abs/2606.27791)

- **来源**：论文（arXiv 预印本；由自动化系统生成、人类作者审阅） · 2026-06-26
- **摘要**：把全注意力模型改成混合滑窗时，保留全注意力的层选错就会大幅掉点（Qwen3-4B 上好坏选法相差超过 26 个百分点）。方法不需要训练：逐层测量"该层 prefill 改用滑窗时答案 token 的 NLL 退化"，取退化最大的层保留全注意力，其余层滑窗 prefill、全注意力 decode。Qwen3-4B-Thinking-2507、LongMemEval_24k（500 样本）、窗口 2048 下，9/36 层保留全注意力得 64.6%，接近一半层保留的 65.0%，比四分之一周期交错高 10.4 个百分点；校准约 15 分钟（4 张 GPU）。基于 vLLM，代码公开；只有精度，没有任何延迟或内存实测，多数基线数字取自 SWAA 论文，实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。选层只是离线脚本，成本低；难点在部署——"滑窗 prefill 加全注意力 decode"要求注意力后端按阶段切换掩码，且所有层都要保留完整 KV，属于后端与元数据改动；vLLM-Ascend 还需确认所用算子支持相应掩码。对已内建滑窗的 V4.1-Flash 不需要这一步。
- **DeepSeek 栈组件**：无

##### HA06. [Sliding-window beats linear attention](https://arxiv.org/abs/2608.28444)

- **来源**：论文（arXiv 预印本） · 2026-08-28
- **摘要**：把 1.3B 到 72B 模型的注意力掩码直接改成"前 4 个 token 加最近 w−4 个 token"的滑窗（不做任何训练），在短上下文基准上不逊于多数需要微调的线性注意力改造：窗口 64 时 11 个基模型中有 9 个取得最好的平均成绩（MMLU 恢复 93.2%，QRWKV6 为 92.4%）。但纯滑窗在长上下文上远不及全注意力：Llama-3.1-8B 的 4K 多针检索上滑窗 512 为 23.0（LoLCATs 5.8），Qwen2.5-32B-Instruct 的 16K 长上下文为 32.7（全注意力 61.7）；去掉 sink 会灾难性退化。不需要训练，没有框架实现，未开源；速度与内存只在 4 层玩具模型上测且只有图；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构
- **框架侧价值点**：KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。V4.1-Flash 已内建训练过的滑窗 128 层，无需迁移。若要在 vLLM 或 vLLM-Ascend 上把其他全注意力模型在运行时降级为滑窗，只需逐层窗口与 sink 配置（上游的 `per_layer_sliding_window`），不需要新 kernel；但本文窗口 64–512、上下文不超过 16K 的结论不覆盖长上下文服务场景。它的反面结论——纯滑窗长上下文不行——正是 DeepSeek 保留全局压缩层（CSA / HCA）的理由。
- **DeepSeek 栈组件**：无

##### HA07. [Flux Attention: Context-Aware Hybrid Attention for Efficient LLMs Inference](https://arxiv.org/abs/2604.07394)

- **来源**：论文（arXiv 预印本） · 2026-04-08
- **摘要**：静态的全/稀疏层分配不适配不同任务的检索需求，而头级动态稀疏在 decode 时因检索头与稀疏头的同步长尾难以变现。Flux Attention 冻结骨干、只训练一个轻量层路由器：prefill 时按首尾各 100 token 为每一层选全注意力或稀疏注意力，决策缓存后在 decode 全程复用；稀疏层只保留稀疏 kernel 所需的最小 KV，整层跳过历史 KV 的加载。Llama-3.1-8B-Instruct、256K 上下文、单卡 A800、batch 1 下，可核对的 Table 16 给出 prefill 快 1.77×、decode 快 2.22×（摘要的 2.8× 与 2.0× 来自图片），但 RULER 精度较稠密低 13–17 分。路由器训练 12 小时（8×A800），代码开源；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。模型侧需要训练路由器；vLLM 侧需要支持"逐请求的层模式加按层裁剪 KV 写入"，而现有层模式都是静态配置。批量服务时不同请求的层模式不同，在 CUDA Graph 或 ACL Graph 下要求捕获时的层集合固定，需要按路由结果分桶或让该段退化为 eager；稀疏分支本身可以复用已有的块稀疏 kernel。
- **DeepSeek 栈组件**：无

##### HA08. [Accelerating Long-Context Decoding in Large-Scale Hybrid LLMs Without Retraining](https://arxiv.org/abs/2611.06133)

- **来源**：论文（arXiv 预印本） · 2026-11-04
- **摘要**：大规模混合模型里，残留的全注意力层主导长上下文 decode。论文以 vLLM 插件把选中的全注意力层换成三路：最近 W 个 token、序列开头 256 个固定 token、Quest 选出的 Q 个 token；选择每 32 步刷新一次，两次刷新之间把窗口加宽以免漏掉 token；每层的 W 与 Q 由多目标搜索得到。prefill 不变，KV cache 不省。batch 4 下 Qwen3.5-4B、Qwen3.5-122B-A10B、Ornith-1.0-397B 在 64K 与 256K 上分别加速 1.26× 与 2.22×、1.20× 与 2.23×、1.16× 与 2.06×，长上下文精度差在 0.5 个百分点以内，短上下文变慢。不改模型；vLLM 加 Triton，已开源；实验模型不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。上游 vLLM 已有 `per_layer_sliding_window`，论文以插件替换注意力类即可运行；vLLM-Ascend 需要 Quest 页摘要与 Top-K 的昇腾 kernel，并确认被改写的层在 ACL Graph 下形状固定。对 V4.1-Flash 不适用，它的全局层已是 CSA2 稀疏注意力；价值在给其他 hybrid 模型做"全局层训练无关降级"时的逐层窗口与预算搜索方法。
- **DeepSeek 栈组件**：无

##### HA09. [HeadWiseKV: Budgeted Per-Head Cache Residency for Hybrid Long-Context Language Models](https://arxiv.org/abs/2609.02029)

- **来源**：论文（arXiv 预印本） · 2026-09-02
- **摘要**：混合模型只是把 KV 瓶颈挪到了少数残留的全局层，这些层的 KV 仍随上下文线性增长。HeadWiseKV 给每个物理 KV 头离线选一档历史窗口（8K、16K、32K 或全长），按执行顺序逐层校准，取满足余弦相似度阈值的最短窗口；运行时按"窗口加 KV 头"分组分配物理 KV，而不是在全量 cache 上加掩码。Qwen3.6-27B、128K、留存 68.95% 时 RULER 为 99.65（全量 100.00）；112K 时峰值显存降低 8.59%，可用的最大上下文由 114K 扩到 161K。不改模型；llama.cpp 原型，未开源；实验模型不是 DeepSeek 模型，小模型上明显掉点。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。上游 vLLM 的 KV cache 组以层为粒度，不同页大小的组按最小公倍数与最大公约数对齐；逐 KV 头的窗口需要新的 KV cache spec 与"按头读取不同长度后缀"的注意力 kernel，vLLM-Ascend 还需对应后端。V4.1-Flash 的全局层已是压缩或稀疏 KV，该方法不直接适用；可借鉴的是"按策略矩阵做容量规划"的思路，其阈值是保真阈值而不是固定压缩比。
- **DeepSeek 栈组件**：无

##### HA10. [CED-Loop: Depth Looping for Memory-Bound Decoder Inference](https://arxiv.org/abs/2612.07005)

- **来源**：论文（arXiv 预印本） · 2026-12-04
- **摘要**：PD 分离下，CED 的 decode 全程与 prefill 尾段（解码器只处理末尾一个窗口的 token，却要读全部解码器权重）都是带宽受限的。CED-Loop 把若干逻辑解码层合并成少量物理块并原地循环执行，解码器的独立参数约降为循环次数的倒数；全局 K/V 在编码器与解码器的边界只投影一次，缓存布局是一份全局 KV 加每个逻辑步一份 128 窗口的滑窗 KV。它以 DeepSeek-V4.1-Flash 的 CED（20 个编码层加 20 个解码层，prefill 只跑编码器）为原型，但去掉了 CSA2、MoE、mHC、Engram 与投机解码，实验模型是 Qwen3-1.7B 改造成的稠密 CED：参数由 1.72B 降到 1.37B，解析 KV 缓存在 4K 时减少 45%，1K 时 TPOT 降低 2.7%（单请求、不开 KV cache），MMLU 低 2.66 分；4K 时因为稠密的全局分支占主导，单步耗时反而由 90.7 ms 变成 140.9 ms。需重训；Megatron-LM 实现，未开源。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。循环的解码器需要在预训练阶段改变架构，不能施加在已发布的 V4.1-Flash 上，所以对当前排期"不适用"。作为下一代架构的参考：全局 KV 跨所有解码块与循环轮次共享，这与上游"跨层共享主 KV"的层元组共享槽位同构；但每个逻辑步仍要一份窗口 KV，与上游现行"滑窗 KV 不持久化、回放兜底"是相反的取舍，需要新的 KVCacheSpec 与调度策略。循环本身并不节省 KV（7 个物理块跑两遍仍是 14 次解码器应用）。
- **DeepSeek 栈组件**：无

##### HA11. [Shallow Prefill, Deep Decoding: Efficient Long-Context Inference via Layer-Asymmetric KV Visibility](https://arxiv.org/abs/2605.06105)

- **来源**：论文（arXiv 预印本） · 2026-05-07
- **摘要**：长上下文里 prefill token 的 KV 在每一层都被缓存并反复读取。SPEED 让非锚点的 prefill token 只通过前 K 层、只在这 K 层物化 KV；decode token 仍通过全部层，上层的 decode 注意力只看 BoS 锚点与已生成的 token，位置编号不变。从 Llama-3.1-8B Base 做受控的指令微调：K=24 加 BoS（prefill 只用 75% 的层）在 11 项基准上平均 51.2（全深度为 51.4），128K 上下文的 TTFT 快 33%、TPOT 快 22%、活跃 KV 少 25.0%；没有锚点时 K=24 掉到 49.1。需微调；Hugging Face 实现，无公开代码；效率没有在 continuous batching 与前缀共享下测，实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要模型侧做 SPEED 感知的微调；推理侧要让 KV 管理器按"token 类型乘层"分配槽位（上层不为非锚点的 prefill token 分配），并改逐层的注意力可见性。vLLM 的 KVCacheSpec 体系与昇腾的插件 builder 都按层类型定规格，槽位不区分 token 类型（现有的压缩规格只是多个 token 共用一个槽位），需要新的分配策略与页对齐规则。它与 V4.1 的 CED 方向一致但更激进——上层的 decode 不再读任何非锚点的 prefill KV；对 V4.1-Flash 本身不适用，因为解码器依赖编码器投影出的全局 KV。
- **DeepSeek 栈组件**：无

##### HA12. [HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing](https://arxiv.org/abs/2609.26368)

- **来源**：论文（arXiv 预印本，小米） · 2026-09-22
- **摘要**：面向 agent 的长上下文 prefill 与 KV 偏大、块级稀疏不够准。HySparse2 采用 YOCO 式的两级跨层 KV 共享：交叉解码器的全注意力层，其 K/V 由自解码器对应层的隐状态经逐层投影得到，稀疏层复用同一块内全注意力层的 KV 与索引；在 KV 复用之上做两项改动：把块级稀疏换成 token 级 Top-K（128 个强制局部 token 加 1024 个全局 token），并去掉交叉解码器稀疏层里独立的滑窗分支，改为把最近窗口强制选入稀疏选择；prefill 只跑自解码器。80B-A3B 模型、1M token 下，prefill FLOPs 较 HySparse 与 hybrid SWA 降低 2.92× 与 5.02×，KV cache 为 2.69 GB，RULER-v2 高 19.81 分。需重训，未开源；实验模型为小米内部模型，不是 DeepSeek 模型；骨干用了把混合矩阵固定为单位阵的简化 mHC。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。主雷达的 N 节已经为同一篇论文立了卡（侧重 mHC 与跨层 KV 共享的角度），本卡只补充它在 hybrid attention 维度的含义。需要模型侧按该结构预训练，对 V4.1-Flash 无需迁移。vLLM 侧需要跨层 KV 共享的 cache spec 与"prefill 提前退出、解码器 KV 由编码器隐状态投影生成"的执行路径，上游目前只有 YOCO 式 KV 共享的 fast-prefill 开关。它的参考价值是"去掉解码器滑窗回放"的一条架构路线：把最近窗口强制选进 Top-K，就不必为交叉解码器重建窗口 KV；论文把 DeepSeek 的 bounded replay 列为对照的另一条近似路线。
- **DeepSeek 栈组件**：mHC

##### HA13. [Native Compressed Attention: Trainable Attention with Non-Uniform KV Compression](https://arxiv.org/abs/2612.00550)

- **来源**：论文（arXiv 预印本） · 2026-11-30
- **摘要**：免训练的 KV 压缩在混合模型上掉点严重：对 Qwen3.5-4B 做 4× 压缩，RULER 下降 12 分。NCA 让训练与推理按同一规则压缩：每个 1,024 token 的 chunk 一完成就压缩，打分器留出锚点，其余 token 按 32 token 的块合并成摘要 token，近窗与 sink 不压缩；各 head 的锚点份额按敏感度校准后固定，缓存容量可以预先确定。三个 4B 模型各微调 2,000 步后，4–8× 压缩的平均分与未压缩相当（4× 时三模型三基准平均 63.7，最强基线 55.8，未压缩 61.8）；Qwen3.5-4B 4× 压缩、单张 H100 上估计吞吐最高 3.5×。需微调；Triton kernel，未开源；训练长度不超过 64K，256K 时 RULER 比未压缩低 5.1 分；吞吐是估计值而不是端到端实测。
- **与 DeepSeek 模型演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要模型侧微调（预热加全参数微调各约 2.1B token），推理侧需要新的注意力 kernel（各 head 的缓存条目数不同、摘要带标量偏置）与压缩模块；vLLM 的分页 KV 管理器不支持"chunk 压缩后原地合并、head 之间容量不同"的缓存。它明确对标 DeepSeek 的 CSA，但作者自述没有稀疏 indexer、也没有跨层缓存复用，不是 CSA2 的完整复现；对 V4.1-Flash 本身不适用。值得借鉴的是"chunk 完成即压缩、之后不再处理"的压缩时机与每 head 固定容量的分配方式。
- **DeepSeek 栈组件**：无

##### HA14. [Kwai Summary Attention V2 Technical Report](https://arxiv.org/abs/2610.18654)

- **来源**：厂商技术报告（arXiv 预印本，快手 OneRec 团队） · 2026-10-13
- **摘要**：Hybrid KSA 里的 Summary token 原先只充当低分辨率的记忆。KSA V2 给出两种延伸：C-KSA 在每层内把 k_m 个远端 Summary KV 池化成一个 Meta 条目，远处历史的压缩率升到 k_s·k_m（k_s=8、k_m=128 时为 1024×）；S-KSA 把文本块池化成路由键，经 Lightning Indexer 选块之后，主注意力只读被选中块的原文 KV。在预训练的 Hybrid KSA 上继续预训练：1.9B 模型、128K 上下文、batch 1 下，C-KSA 加 S-KSA 的常驻缓存为 6.31 GiB（Hybrid KSA 为 10.59 GiB，全注意力为 24.00 GiB），prefill 吞吐为 Hybrid KSA 的 1.51×、decode 为 1.27×；六个长度的 RULER 均值 72.39%，与 Hybrid KSA 的 72.61% 相当。需继续预训练；自研 kernel，脚本开源；效率只测了 1.9B、batch 1、不超过 128K；不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要模型侧继续预训练，推理侧需要新的 KV cache 布局（当前 chunk、滑窗文本的环形缓冲、远端的 Summary 与 Meta 区、Summary 环形缓冲四段）与配套的 prefill、decode kernel 以及块级 indexer。vLLM 的 KV 规格基类已有 `tokens_per_state`（多个 token 共用一个槽位，上游压缩 KV 与昇腾侧折叠索引都在用）与 `CircularBufferSpec`（为"仍在压缩中的 token 组"保留的一块缓冲），固定压缩比与"压缩进行中"都能表达；按现有接口判断，表达不了的是"k_m 个 Summary 合并成一个 Meta 后原地释放 k_m−1 个槽位"这种合并后原地回收。它是 V4 的 HCA（128× 重度压缩）最接近的外部同构设计；S-KSA 的块级选择只相当于 V4.1 的块级候选过滤，V4.1 最终仍做 token 级 Top-K。可作为"压缩状态随 chunk 更新"的参照；对 V4.1-Flash 本身不适用。
- **DeepSeek 栈组件**：无

##### HA15. [Kwai Summary Attention Technical Report](https://arxiv.org/abs/2604.24432)

- **来源**：厂商技术报告（arXiv 预印本，快手） · 2026-04-27
- **摘要**：KSA 每 8 个文本 token 追加一个 Summary token：Summary 只看本 chunk 内的文本；文本看 128 个 chunk 的滑窗文本与更早的 Summary；窗口按 chunk 对齐，每个历史 chunk 要么全文可见，要么只经 Summary 可见。与全注意力层按 3:1 交错得到 Hybrid-KSA。从零训练时 RULER-128K 比全注意力高 16.60 点，继续预训练时高 5.81 点；128K 上下文下缓存 6.47 GB（全注意力 18.6 GB；正文称小 2.8×，图注写 2.5×），decode 吞吐 2.3×。需训练；自研 kernel 与脚本开源；参数量与硬件未给，推理数字的口径不一致；不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要模型侧训练（从零或三阶段继续预训练），推理侧需要专用的 KV cache 布局与 kernel。vLLM 的滑窗规格与通用 KVCacheSpec 只描述"窗口内可见、窗口外不可见"，表达不了"窗口外经 Summary token 可见、Summary KV 追加式增长"的第三段，需要新的 spec 与分页回收逻辑；对 V4.1-Flash 不适用。可借鉴的是用三段连续布局把可见性规则编码进地址，decode 不需要 gather 或拼接。
- **DeepSeek 栈组件**：无

##### HA16. [FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models](https://arxiv.org/abs/2611.26020)

- **来源**：论文（arXiv 预印本） · 2026-11-19
- **摘要**：混合模型只能从保存过循环状态的位置复用前缀：vLLM 的对齐网格在 Qwen 与 Falcon-H1 上漏掉 2–8% 与 6–20% 的可复用 token，而细粒度的精确缓存要把 prefill 切成多段，步数增加 1.44–1.86×。FrontierReplay 不切断前向，只记录循环层的输入，事后用只算状态的 Triton 回放 kernel 在 16 token 的边界生成精确检查点，单 token 成本比整段重算低 6–37×，结果与不间断的 prefill 逐位一致；检查点按"会话前沿"分层保留。vLLM 0.30.0、单卡 A800、8 个锚点上，goodput 为 vLLM 的 1.11–4.26×，TTFT 中位数降低 16–89%。不改模型，无代码链接；实验对象是 Qwen3.5 与 Falcon-H1，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要三类新组件：循环层入口处记录输入的 hook 与日志页、按循环架构分别编写且逐位复现前向数值的回放 kernel、基于 CUDA 虚拟内存的检查点池；vLLM-Ascend 需要把回放 kernel 移植到昇腾并找到虚拟内存管理的等价物。对 V4.1-Flash 不适用，因为它没有循环层。可借鉴的是"不切断 prefill、事后只回放一部分层来生成所需状态"这一调度思路，它与 V4.1 的解码器回放同属用回放换取调度自由度。
- **DeepSeek 栈组件**：无

##### HA17. [Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs](https://arxiv.org/abs/2608.30310)

- **来源**：论文（arXiv 预印本） · 2026-08-31
- **摘要**：混合模型里线性注意力的循环状态不能回退到任意位置，现有做法只能在保存过检查点的离散边界复用前缀。Tail-Replay 利用门控 DeltaNet 类线性层的门控衰减会削弱远处输入这一性质：只缓存全注意力层的 KV 与输出隐状态，命中后每组线性层从零状态回放匹配前缀最近 5% 或 10% 的隐状态来近似重建状态，并配合 FFN 跳过与主机到设备传输的重叠。H100 上三个 GDN 混合模型在 LongBench 与 RULER 上保留全量 prefill 质量的 92.8–99.9%，32K 前缀的 TTFT 相对全量 prefill 最高快 14.3×。不改模型，但输出是近似的；原型，未集成服务引擎；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。对 V4.1-Flash 不适用：它没有线性注意力层，滑窗 128 层的状态就是最近 128 个 token 的 KV，命中后可以精确回放（上游的 `swa_bounded_replay`）；CSA2 的压缩 KV 按 token 块组织。如果 vLLM-Ascend 以后要服务 GDN 或 Mamba 类混合模型，需要新增"缓存全注意力层输出隐状态、从零回放线性层"的路径与对应 NPU kernel，并接受输出偏差。
- **DeepSeek 栈组件**：无

##### HA18. [HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads](https://arxiv.org/abs/2610.41508)

- **来源**：论文（arXiv 预印本） · 2026-10-30
- **摘要**：agent 负载会改写、回溯上下文，可复用的前缀常常落在没有循环检查点的位置，而多存检查点又会挤占其他会话的 KV（Qwen3.5-9B 每 1,024 token 存一次、32K 上下文下，仅 FP32 的循环矩阵就约 1.6 GB，而 BF16 的 KV 只有 1.1 GB）。HiState 利用一个不对称性：命中时要读全部匹配的 KV，却只读一个定长检查点（间隔 1,024 token 时访问量只占存储量的 3.1%）。因此 KV 优先留在 CPU 内存，历史检查点放 SSD，并自适应地选检查点间隔、统一淘汰两类缓存。在 vLLM 上实现；Qwen3.5-9B、单张 H100、两个编码 agent trace 上，p99 TTFT 相对 vLLM-Marconi 与 SGLang-HiCache 最高快 5.73× 与 5.44×。不改模型，无代码链接；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。全部是缓存管理与调度层面的改动，不需要新 kernel 或重训。论文指出 vLLM 当时尚不支持混合模型的缓存卸载，作者自己扩展出 CPU 与 SSD 两档，说明上游要先补齐混合模型循环状态的跨层卸载。对 V4.1-Flash 只部分适用：上游卸载管理器不卸载走回放的滑窗层（`vllm/vllm/v1/simple_kv_offload/manager.py:353-355` 的注释："Bounded-replay SWA (DSV4.1) is never offloaded"），可分层的对象只剩压缩 KV 与 indexer K。
- **DeepSeek 栈组件**：无

##### HA19. [TideCache: Efficient Hybrid LLM Serving with Transparent Cache Management and Layer-Wise Streaming](https://arxiv.org/abs/2611.26619)

- **来源**：论文（arXiv 预印本） · 2026-11-19
- **摘要**：混合模型的全局 KV 与滑窗层、循环层的定长状态共用显存，固定划分容易一个池闲置而另一个池阻塞；分层缓存恢复出的前缀又会整轮占驻 GPU。TideCache 在 SGLang 上实现透明缓存池：虚拟地址固定、物理页可搬，三类缓存之间搬页而不移动活数据；Cache Streamer 把各全局层流式地别名到 2 个槽，双缓冲逐层预取主机上的前缀，并用图内的标志位保住整张 CUDA Graph。GB300 与 GH200 上七种配置的合成负载中，相对调优后的 SGLang 加 HiCache，agent 轮次最多 2.04×，P50 每 token 延迟降低 20–59%。不改模型、不改 kernel，新增约 9K 行代码，无代码链接；实验不含 DeepSeek 模型，但含全局层为 DSA 的 GLM-5.3-Flash 与 MLA 全局层的 Kimi K3。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。机制建立在 CUDA 的虚拟内存 API 与批量异步拷贝之上，vLLM-Ascend 需要昇腾侧的物理页重映射与批量异步拷贝等价物（是否存在未核实）。vLLM 上游已有混合模型 KV 管理器（cache group 之间共享页）与主机内存分层接口，可以作为接入点，但"虚拟地址固定、物理页可搬"的页表层仍要新写；收益以 NVLink-C2C 实测 211 GB/s 为前提，流式只作用于主机上已有的历史前缀。
- **DeepSeek 栈组件**：无

##### HA20. [Windowed-MTP: Removing the Full-Context Draft-KV Tax at Million-Token Context](https://arxiv.org/abs/2607.21535)

- **来源**：论文（arXiv 预印本） · 2026-07-23
- **摘要**：混合模型只有 8–12 层全注意力，而自带的全注意力 MTP 草稿头每步要把全上下文 KV 读若干遍：草稿长度 6 时草稿耗时达到目标验证的 61–102%，1M 上下文、低接受率时原生 MTP 反而比不投机更慢（两个困难任务上为 0.86× 与 0.58×）。Windowed-MTP 只在草稿侧把可见 KV 缩到 sink 加最近 4032 个 token，目标验证不变，因此不改变目标分布；草稿 KV 改存定长的环形缓冲区，回收 1M 下占 7.7–11.1% 的草稿池。单卡 B200、SGLang、三个混合模型、1M、batch 1 下，每步提速（与接受率无关）1.28–1.44×，接受长度的中位比为 0.96。不改模型；窗口部分论文称已合入 SGLang；实验不含 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。窗口只改草稿侧的 KV 索引（论文附录给出伪代码），不需要新 kernel 或新的注意力掩码；vLLM 上的落点是投机解码草稿模型的 block table 构造与一个配置项，vLLM-Ascend 需保证该索引在 ACL Graph 捕获时形状固定。把物理回收（环形缓冲区）做出来要改草稿 KV 的分配器，属于中等改动。V4.1-Flash 已用 DSpark 取代 MTP，草稿器自带滑窗 128，是否存在仍读全上下文 KV 的草稿层需要另行确认。
- **DeepSeek 栈组件**：无

##### HA21. [HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV](https://arxiv.org/abs/2612.14420)

- **来源**：论文（arXiv 预印本；全文未能获取，仅据摘要） · 2026-12-09
- **摘要**：投机解码的草稿器已改用滑窗注意力来限制 KV 与起草时间，但窗口读不到远处上下文，256K 时接受长度最多下降 43%。HiDraft 不训练、不改变目标分布：每次验证前向中由目标模型的注意力选出草稿器要读的远处上下文页；分层的草稿 KV 把未选中的页留在主机 DRAM，并在验证运行期间取回选中的页，使草稿器以窗口级的内存与起草时间获得远处上下文。摘要称 11 组草稿与目标组合上比滑窗草稿最多快 2.6×，DFlash2 相对目标的平均加速由 2.82× 升到 4.04×，使 DSpark 在 256K 下解码快 45%，并发服务中比选择结果常驻 GPU 多支持 2.2× 请求。模型、硬件与测量口径摘要未给，代码仓库为 sharar-project/HiDraft。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。全文未获取，无法评估改动量。按摘要，改动落在投机解码草稿 KV 的分配（页可以留在主机）与"目标选页、草稿取页"这条路径上；V4.1-Flash 的 DSpark 草稿器自带滑窗，若目标侧的 Top-K 结果可以直接复用来选页，则主要是调度与元数据改动，否则需要新的选页算子。它是本轮立卡的论文里唯一给出 DSpark 长上下文解码收益的，值得拿到全文后精读。
- **DeepSeek 栈组件**：DSpark

##### HA22. [SPLASH: Switching Parallel Layouts of Attention with Seamless Handoff for LLM Serving](https://arxiv.org/abs/2609.37626)

- **来源**：论文（arXiv 预印本） · 2026-09-29
- **摘要**：负载运行中请求数与上下文长度不断变化，启动时固定的注意力并行布局无法全程最优。Splash 把布局拆成"权重如何切分"与"KV 归谁所有"两个选择，把 4 种布局之间的 12 个切换方向归约为 discard、all-gather、all-to-all 三种原语，在普通 step 内逐层后台搬运缺失的状态；并给出零冗余布局 DOP（权重按 TP 切分、KV 按请求单一属主）。B200 服务 GLM-5.3（FP8、batch 16、每请求 256K）时，切换的额外开销中位数为 0.02–11.76 ms（阻塞式切换最高 667.31 ms），中位数低于步时的 0.51%；DOP 的 KV 容量比 DP-attention 高 27.3%；摘要称跟随最优布局的吞吐比固定布局高 1.3–1.73×（这个数字只出现在摘要与结论，正文没有对应的动态负载实验）。不改模型；基于 SGLang 0.5.10，称已开源；每种布局要各捕获一份 CUDA Graph；实验对象含 DeepSeek-V3.2（H200）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / 通信 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要在运行中的 worker 组内改变权重分片与 KV 属主、逐层搬运状态，并为每种布局各捕获一份图。vLLM 上游要让调度器能在 step 边界切换注意力后端的并行元数据，并保证各 rank 的集合通信序列一致；vLLM-Ascend 还要解决 ACL Graph 的地址绑定与 DOP 所需的变长 all-to-all。它利用了 MLA latent 没有 head 轴、TP 下每个 rank 都存整份历史这一性质；对 V4.1 的启示是"按负载切换布局"的前提是每种布局都有一份可用的图与元数据。
- **DeepSeek 栈组件**：无

##### HA23. [Rethinking Heterogeneous System Disaggregation for Subquadratic Attention](https://arxiv.org/abs/2609.13134)

- **来源**：论文（arXiv 预印本） · 2026-09-11
- **摘要**：面向 GPU 加片上 SRAM 的 ASIC 这类异构系统，已有的 PD 分离与注意力和 FFN 分离都以稠密注意力为前提。SQD 的判据是：decode 中只有稠密注意力与 Top-K 选择（indexer 扫全量 KV）的驻留状态随上下文增长，Top-K 之后的注意力、线性或滑窗注意力以及 FFN 的足迹是静态的。于是把 prefill 与"二次"的 decode 注意力放在 GPU，把"亚二次"的注意力加 FFN 放到 ASIC，激活只在遇到二次层时跨网；对稀疏注意力模型，用跨层共享索引的预取与按经验频率驱逐的"已选 KV"缓存，以前面若干层的执行时间隐藏未命中。在 8 张 B200 的代理机（decode 侧限制到 16/148 个 SM）上，GLM-5.2、Nemotron 3 Ultra、Gemma4-31B 的能效比最强的纯 GPU 基线平均高 53%、31%、56%。不改模型；改造版 SGLang，未给开源链接；decode 池是限 SM 的代理而不是真实 ASIC；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：服务化 / 通信 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。依赖 vLLM-Ascend 生态里不存在的 SRAM 协处理器与微秒级的单边写，还需要跨芯片类型的分层运行时，所以"不适用"。可以低成本借鉴的是判据本身：按"哪些层的驻留状态随上下文增长"决定它们放在哪一池设备、激活在哪一层跨网，这与 V4.1 里"少数压缩层加多数滑窗层"的结构直接对应。
- **DeepSeek 栈组件**：无

##### HA24. [SparseEngine: Sparse-First Inference Engine](https://arxiv.org/abs/2609.39068)

- **来源**：论文（arXiv 预印本） · 2026-09-30
- **摘要**：现有的稀疏推理引擎把方法绑在特定的 KV 布局或固定工作流上，难以同时支持动态稀疏、逐出、压缩、量化以及统一的调度、容量管理与缓存复用。SparseEngine 以模型原生模块的执行顺序为不变量：一个控制器在 prefill、attention、layer、decode 的边界提供细粒度钩子；每种方法自管的缓存管理器拥有自己的 KV 表示、布局与元数据；再用一个视图层把私有状态解析成注意力后端可读的形式。其上实现了 Chain Cache（逐出型方法按逻辑前缀续接压缩后的 KV，只 prefill 增量后缀）与前缀缓存剪枝（区间内物理回收 KV、保留逻辑前缀键）。128K 输入、H100 下，SnapKV 在各自最大可测 batch 上的 decode 吞吐约为原生 vLLM 的 10×，Quest 与 OmniKV 在同并发下为 1.5–2.6×；LongBench 20 项对比与参考实现平均相差 +0.17 分。不改模型；自研引擎，代码称已开源；没有实现 PD 分离；实验不含 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。它是独立引擎而不是 vLLM 插件。要在 vLLM 上实现同类能力，需要解开 KV 布局、逻辑到物理的映射、block 表与前缀缓存对"物理连续"的假设，并让视图接口适配各注意力后端与图捕获；vLLM-Ascend 还要为逐出后的非连续 KV 提供 kernel。其中"逐出态的会话级续接"若限定在全注意力层，属于调度与元数据层改动，成本中等。
- **DeepSeek 栈组件**：无

##### HA25. [Prefill-as-a-Service: KVCache of Next-Generation Models Could Go Cross-Datacenter](https://arxiv.org/abs/2604.15039)

- **来源**：论文（arXiv 预印本，Moonshot AI） · 2026-04-16
- **摘要**：PD 分离的部署边界由 KV 传输带宽决定：稠密 GQA 模型单实例、32K 输入的 KV 产出速率约 60 Gbps，只能留在 RDMA 岛内；线性注意力或滑窗的混合模型把它降了约一个量级（32K 时 MiMo-V2-Flash 为 4.66 Gbps，MiniMax-M2.5 为 59.93 Gbps）。但 KV 变小并不够，突发、长度偏斜、前缀缓存分布不均与链路波动会让"全部外包 prefill"拥塞。PrfaaS 只把"未命中的增量长度"超过阈值的请求路由到独立的 prefill 集群，KV 经商用以太网流式回传给本地的 PD 集群；配上基于 vLLM 混合 KV 管理器的混合前缀缓存池、用解析吞吐模型求阈值与 P/D 配比、双时间尺度的带宽与缓存感知调度。案例研究（内部的 1T 参数 Kimi Linear 架构模型，32 张 H200 加 64 张 H20，100 Gbps 链路）：相对 96 张 H20 的同构 PD，吞吐高 54%、P90 TTFT 低 64%，出口带宽只有约 13 Gbps；这些数字由实测的 profiling 数据代入吞吐模型得出，不是端到端实测。不改模型，未开源；没有使用 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：服务化 / 调度 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。核心是调度与元数据（路由阈值、全局 KV 元数据、跨集群的缓存亲和），而且论文自述基于 vLLM 的混合 KV 管理器；但跨集群的 KV 传输需要层粒度的"prefill 与传输"流水线、多连接 TCP 与拥塞监控，属于 KV connector 与传输层的新增工程。vLLM-Ascend 现有的 1P1D 配方需要增加跨集群的 TCP 路径。对 V4.1 的适用性取决于压缩 KV 与滑窗层能否按层流式回传；vLLM-Ascend 教程里 A2 的 Mooncake 池不支持 V4.1 的 layerwise 访问，Memcache 池在 Prefill 侧则开着 layerwise，要逐项确认。
- **DeepSeek 栈组件**：无

##### HA26. [Empowering Hybrid Attention Models on NPUs](https://arxiv.org/abs/2609.32114)

- **来源**：论文（arXiv 预印本） · 2026-09-26
- **摘要**：论文中的 hybrid attention 指"线性注意力（GDN / KDA）加全注意力"的混合模型，与 DeepSeek 的 SWA / CSA / HCA 无关，价值在昇腾算子工程。边缘 NPU 上线性注意力层的 prefill 反而更慢：Ascend 310P 上 Qwen3.5-2B 的线性层乘加次数少 8.7× 却慢 3.02×，线性层占 prefill 延迟的 75.16%–76.99%，矩阵单元利用率只有 0.20%–0.41%。HA-NPU 把按 chunk 并行改为按头映射到单个 AI Core 并整层融合，按中间张量的生命周期重排算子，离线规划 Matrix 与 Vector 之间的布局转换。4096 token 时 kernel 较 vLLM-Ascend 提速 11.60–19.28×，端到端 1.60–2.03×（310P，batch 未说明）。不改模型，约 1.3 万行 C/C++ 接入 vLLM-Ascend，代码称将开源。
- **与 DeepSeek 模型演进的关系**：无
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。对 DeepSeek 模型不适用（V3.2 / V4 / V4.1 不含线性注意力层）。若 vLLM-Ascend 需要在 A3 / A5 上服务 Qwen3.5、Kimi 一类模型，这是直接可参考的昇腾 kernel 设计；但论文只在 310P / 310B 两款边缘芯片上验证，片上缓冲容量与带宽不同，结论不能直接外推。
- **DeepSeek 栈组件**：无


## 4. Indexer Top-K 稀疏 attention：打分、选择、缓存与服务化

按七个小节排列：以 DSA 或学习型 indexer 为对象的工作；打分与选择的算法和 kernel；与投机解码的交互；prefill；低精度与潜在空间；缓存卸载与服务化；架构。

##### IX01. [Guess-Verify-Refine: Data-Aware Top-K for Sparse-Attention Decoding on Blackwell via Temporal Correlation](https://arxiv.org/abs/2604.22312)

- **来源**：论文（arXiv 预印本） · 2026-04-24
- **摘要**：DSA 解码阶段的精确 Top-2048 用 radix-select，需要 3–4 趟全行扫描。GVR 利用相邻解码步之间 Top-K 的高度重合（第 20–60 层平均重合 35–50%），用上一步的 Top-K 作预测：按其分数均值定初始阈值，用割线式的计数把候选数收敛到 K 与 6144 之间，收集候选后在共享内存里精确选出，只需 1–2 趟全行扫描。B200 上用 V3.2 真实解码的 logits 测，单算子平均快 1.88×（逐层最高 2.42×），输出与 `torch.topk` 逐位一致；100K 上下文时端到端 TPOT 最多降低 7.52%。不改模型；集成在 TensorRT-LLM；只在 V3.2 上测，单卡、单 batch。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。算法与精确性条件与硬件无关，但实现是 CUDA（单 CTA、约 60 KB 共享内存），需要用 Ascend C 重做并核实片上缓冲容量；每层要保留一份上一步 Top-K 的反馈缓冲，并在 ACL Graph 下保持地址稳定。门控写死了 K=2048 与序列长度小于 200K 的条件，V4.1-Flash 的 Top-512 需要重新标定；序列长度小于 16K 时该方法比基线慢。
- **DeepSeek 栈组件**：无

##### IX02. [DoSA: Dots Sparse Attention](https://arxiv.org/abs/2610.13990)

- **来源**：论文（arXiv 预印本） · 2026-09-26
- **摘要**：DSA 的 indexer 要对每个 key 算全部 head 的分数：约 100 万 token 时，indexer 占 GLM-5.2 prefill 时间的 73.0%、DeepSeek-V3.2 的 90.8%。DoSA 借鉴信息检索里的 MaxScore 与 WAND：先用一个种子集得到 Top-K 阈值的下界，再用少量 head 给每个 key 构造分数上界，低于阈值的 key 带着证书被跳过，只有幸存者做全 head 打分，选择结果与原 scorer 的 Top-K 相同。SGLang 上约 100 万 token 的 TTFT 加速 1.86×（GLM-5.2）与 1.94×（DeepSeek-V3.2）；60 个 prefill 配置上相对 SGLang 加速 1.12–2.74×；剪枝率在多数层超过 95%。不改模型；CUDA kernel 开源，但依赖 Blackwell 的特性；只测计算收益，没有任务精度数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。实现依赖 Blackwell 的片上累加器、FP8 Tensor Core 与生产者消费者 warp 分工，需要用 Ascend C 重写；每个 indexer key 要带保守的 RMS 摘要与 scale，意味着要改 indexer K cache 的布局；约 100 万 key 时额外需要 9.94 GiB 工作空间。V4.1-Flash 的 prefill indexer 负担远小于 V3.2（已有候选块与跨层复用），收益不能按论文比例外推。
- **DeepSeek 栈组件**：无

##### IX03. [Not All Tokens Deserve Equal Resolution: Score-Adaptive Indexing for Sparse Attention in Long-Context LLMs](https://arxiv.org/abs/2612.09048)

- **来源**：论文（arXiv 预印本） · 2026-12-05
- **摘要**：固定分块加均值摘要的层级索引假设每个区域都能被一个摘要同等代表。SCALE 在摘要数量固定的前提下按 key 的离散度放置边界：离散度高的区域切细，同质的相邻块合并；摘要仍是均值 key，候选内用原 indexer 精确重打分。DeepSeek-V3.2、8×H200、SGLang、TP8、batch 1 下，同样的摘要数与 8,192 个候选的预算，Top-2048 的候选召回比固定块高 0.32–2.37 个百分点，RULER 由 65.6 升到 83.5（相对 HISA-64），128K 输入的 TTFT 由 20.963 s 降到 13.120 s。不改模型；Triton 与自研算子实现。TTFT 并不优于同预算的固定块（SCALE-128 为 12.960 s，HISA-128 为 12.230 s），召回增益与下游分数的增幅不匹配。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要在昇腾上新增离散度统计、带惩罚的动态规划切分与合并、按区间长度加权的 radix 选择、融合的重打分四类算子，Triton 部分要换成 triton-ascend，其余用 Ascend C 重写；侧流与 CUDA Graph 要换成 NPU 多流与 ACL Graph。V4.1-Flash 的候选块是训练得到的，换成免训练的自适应区间之前必须先回放验证候选召回。
- **DeepSeek 栈组件**：无

##### IX04. [LongCat Sparse Attention: Taming the Lightning via Streaming-aware Hierarchical Cross-Layer Indexing](https://arxiv.org/abs/2608.01662)

- **来源**：论文（arXiv 预印本，美团 LongCat 团队） · 2026-08-03
- **摘要**：DSA 有两个系统级瓶颈：token 级 Top-K 的输出不连续，稀疏注意力 gather 时只能用到约 4.5% 的峰值带宽；indexer 在 prefill 的总开销是 O(L²)，1024K 上下文的 decode 中占单层延迟的 90%。LSA 做三项可组合的改动：把约一半注意力预算固定给 sink 与滑窗（需训练）；相邻两层经蒸馏共用一次 indexer（需训练）；page 级粗筛加 token 级精筛（免训练，约 200K token 以上才回本，1024K 时 indexer 快 4.11×）。在未披露型号的自研加速器上，相对作者自实现的 DSA，69B-A3B 模型 prefill 快 1.42–3.60×、decode 快 1.25–1.40×。模型开源，kernel 未开源；实验对象是 LongCat 自有模型，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子 / KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。前两项需要模型侧重训，不能套用到已发布的 V4.1-Flash 权重；第三项虽然免训练，但要在 vLLM-Ascend 的 indexer 路径上新增 page 均值缓存、page 级 Top-M 与 token 级重打分两类算子，而 V4.1-Flash 已经有训练得到的候选块机制。稀疏分支与连续滑窗分支双流执行、按 online-softmax 合并的注意力算子，是 V4.1"滑窗 128 加 Top-K 全局 KV"读模式可以直接对照的设计。
- **DeepSeek 栈组件**：无

##### IX05. [AttentionIndex: Accelerating Learned Sparse Attention with a Causal Inverted-File Index](https://arxiv.org/abs/2611.02508)

- **来源**：论文（arXiv 预印本） · 2026-11-02
- **摘要**：学习型稀疏注意力的 indexer 仍要逐个 query 对全部历史打分再做 Top-K：1M token 的 prefill 中，打分与 Top-K 合计占 DeepSeek-V4-Flash prefill 时间的 53%、GLM-5.3 的 58%。AttentionIndex 为每个请求、每个索引层维护一个按 indexer key 相似度聚类的倒排索引：query 先给簇代表打分，按预算取前若干簇的成员作为候选，再用原生 indexer 分数精确重打分；新 key 进入开放窗口，周期性封口与重拟合，并保证因果性。8×B200、TP=8、SGLang 上，1M 处 prefill 吞吐为穷举打分的 1.6–1.8×（GLM-5.3）与 1.3–1.6×（DeepSeek-V4-Flash）。免训练；Triton 与 TileLang kernel，未开源；同预算下比 HiSA 慢，decode 每步成本未优化。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要在昇腾上新增 k-means 封口与重拟合、倒排链 gather、候选打包与重映射三类算子，Triton 与 TileLang 实现不能直接移植；TP 下索引状态的广播要走 HCCL。V4.1-Flash 已有训练得到的候选块机制，预算要以压缩条目为单位重新标定；索引按请求、按层私有，跨请求的前缀缓存复用与索引内存占用论文没有讨论。
- **DeepSeek 栈组件**：无

##### IX06. [HyScale: Scaling Long-Context Training for Learned Sparse Attention](https://arxiv.org/abs/2610.32057)

- **来源**：论文（arXiv 预印本） · 2026-10-23
- **摘要**：训练学习型稀疏注意力（DSA、CSA 一类）时，选择要对每个 query 给全部前序 token 打分；现有系统先把 n×L 的分数表写回显存再做 Top-K，全量重计算时又把选择整个重跑一遍，GLM-5.1 在 1M token 时选择占一个训练步的 47%。HyScale 的出发点是"选择的输出是索引而不是激活"：FlashTopK 边打分边筛出约 2.5K 个候选，不落分数表（1M 时一层的分数表要 32 GiB，而选中的索引只要 64 MiB）；selection replay 在重计算时只保留前向的 k 个索引，只重打这 k 个分。512 张 H20 上，GLM-5.1 的 1M token 训练比 Megatron-LM 快 2.07×；按论文复现的 DeepSeek-V4-Flash 的 CSA 层在 32 张 H800 上快 2.01×。基于 Megatron-LM、BF16，未见开源；V4-Flash 的 CSA 层是作者按论文复现的，不是官方实现。
- **与 DeepSeek 模型演进的关系**：训练 / 推理系统
- **框架侧价值点**：算子 / 调度 / 通信
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。主体是训练系统，不在 vLLM 的范围内；FlashTopK 目前只支持 BF16，作者把推理、FP8 与 Blackwell 列为未来工作。推理侧若借鉴"乐观点值加失败重选"，vLLM 上游要在 DeepGEMM 打分与 DeepSelect 之外另写融合 kernel；vLLM-Ascend 侧打分与 Top-K 由 QLI 一体完成，需要 CANN 算子级改动。它与 vLLM 的 RFC（EN12）从训练和推理两侧指向同一件事：分数表不该落显存。
- **DeepSeek 栈组件**：无

##### IX07. [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392)

- **来源**：厂商技术报告（arXiv 预印本，MiniMax） · 2026-06-11
- **摘要**：面向 1M 级上下文的部署成本，MSA 在 GQA 层上附加索引分支：每个 KV 组一个 index query 头、全组共享一个 index key 头，token 分数在块内取最大值得到块分，逐组选 Top-k 块并强制保留局部块，主分支只对选中块做精确的 softmax 注意力。索引分支只由 KL 对齐损失训练，需要预训练或 400B token 的继续预训练。109B 总参数的 MoE（64 个 query 头、4 个 KV 头）、块长 128、k=16 时，1M 上下文下每 token 的注意力 FLOPs 降低 28.4×，H800 上 prefill 快 14.2×、decode 快 7.6×（注意力模块级口径，没有 batch 与端到端数字）；Top-K kernel 在 128K 上下文、1024 块、k=16 时 779 µs，为 torch.topk 的 5.1×。自研 CUDA kernel 开源，未报告 vLLM 或 SGLang 集成；实验对象是 MiniMax 自家模型，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。MSA 依赖模型结构（逐 KV 组的 index 头、块级取最大值的选择），V4.1-Flash 权重已定，不能直接套用，可迁移的只有 kernel 思路：小 k 的 warp 级最小堆 Top-K，以及"KV 在外层、沿 query 维预切分 tile"的稀疏 prefill 调度。vLLM-Ascend 的 QSMLA 若要引入这种预调度与两阶段合并需要新 kernel，而且 Top-K 目前在 QLI 内部完成，不能单独调度。本篇没有 lookahead 机制，那是其后续工作 MSA2（主雷达 L33）的内容。
- **DeepSeek 栈组件**：无

##### IX08. [VestigeKV: The NoPE-MLA KV Cache Carries Its Own Sparse-Attention Signal in a Vestigial Branch](https://arxiv.org/abs/2609.03949)

- **来源**：论文（arXiv 预印本） · 2026-09-03
- **摘要**：长寿命的 KV cache 必须在读取它的 query 出现之前压缩，基于已观测注意力的选择因此失效：8× 压缩下 H2O 与 SnapKV 的 needle 召回为 0.00 与 0.33。VestigeKV 发现 NoPE-MLA 的 64 维解耦分支（占每行 576 维的 11%）在训练后成了 token 显著性的通道：每 4096 token 的块闭合时按该切片排序，排名靠前的行留在"常驻层"，其余行原样移入 GPU 上的归档层；每一步用"分支和加秩 r 草图加残差"的索引扫描归档行，把可能胜出的行取回。Kimi Linear 48B、SGLang 两卡流水并行下，8× 与 32× 压缩的召回保持 1.00 与 0.96，每步只读约 26% 的字节，496K 上下文的端到端加速 1.39×。同一个算子在带 RoPE 的 MLA 上退化到 0.08（对照是 DeepSeek-V2-Lite）。不训练、不量化 cache 行，收益是速度而不是容量；GPU 型号未标明，只测了一个模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。上游需要新增注意力后端、七个融合的 Triton kernel 与归档索引表，而且要求 page size 为 1、不支持投机解码。对 V4.1-Flash 实质不适用：它的 64 维分支承载位置信息（448 维 NoPE 加 64 维 RoPE），按论文自己的对照提供不了这个信号。它的价值是一条否定性结论——DeepSeek 系 MLA 不能靠解耦分支做 query 无关的 KV 显著性判断。
- **DeepSeek 栈组件**：无

##### IX09. [QUILT: Rethinking Sparse-Attention Prefill through Shared Query Execution](https://arxiv.org/abs/2610.11134)

- **来源**：论文（arXiv 预印本） · 2026-10-08
- **摘要**：稀疏注意力 kernel 逐个 query 加载并反量化它选中的 KV，而相邻 query 的 Top-K 高度重叠（组大小为 2 时各层重叠率超过 85.91%）。QUILT 把一组 query 的选中集合级联分解为共享段与独有段，共享的 KV 只加载、反量化一次；集合运算化为排序、移位、比较的向量原语，填进注意力流水线中向量侧的空隙；末级残差做近似裁剪。昇腾 910C、CANN 9.1.0 上，相对 OPS-Transformer 的稀疏注意力 kernel，GLM-5.3 与 DeepSeek-V3.2 的 kernel 时延在 TP 下平均降低 53.8% 与 28.7%（SP 下 43.4% 与 17.1%）。不改模型与索引生成，只做 prefill，未开源；全部是相对百分比，没有绝对时延与 batch。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 量化 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。这是本批论文里少数在昇腾上实测的稀疏注意力 prefill kernel。它替换的是 Top-K 之后的稀疏注意力 kernel；vLLM-Ascend 的 V4.1 路径用的是 CANN 封装算子（A5 上为 `mixed_quant_sparse_flash_mla`），需要在算子内部实现 query 分组与级联共享，论文未开源；末级裁剪是近似，需要单独评估精度。
- **DeepSeek 栈组件**：无

##### IX10. [How Much Dense Attention is Necessary? Oracle-Guided Sparse Prefill for Full/GQA Layers in Hybrid Long-Context Models](https://arxiv.org/abs/2606.07703)

- **来源**：论文（arXiv 预印本） · 2026-06-05
- **摘要**：混合模型里残留的全注意力与 GQA 层在 prefill 时仍要对历史稠密打分。论文先用"按注意力质量取 Top-k"的 oracle 把"预算够不够"与"indexer 准不准"分开：在 Qwen 家族各模型所测的最长上下文上，oracle 与稠密注意力的差距在 1 个百分点以内。再据此蒸馏单头 indexer：主干冻结、预算可调，prefill 走稀疏而 decode 仍稠密。单独蒸馏的 indexer 在 16K 与 32K 验证集上比稠密高 2.04 与 1.13 点。在线服务（vLLM，batch 1，关闭前缀缓存）下，Qwen3.5-0.8B 在 NPU 64G 上 256K 的 TTFT 由 17.928 s 降到 10.491 s（1.71×），基线是 vLLM-Ascend 的 FlashAttention；Qwen3.5-9B 在 GPU 上 256K 为 1.93×。只训 indexer，未见代码；质量证据只到 32K；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。它的稠密基线之一就是 vLLM-Ascend 的 FlashAttention，说明这类"indexer 加 Top-k 的稀疏 prefill"可以在昇腾栈上落地，但需要 indexer 投影、打分、Top-K 与从分页缓存取 KV 的算子链。V4.1-Flash 已有 QLI、DeepSelect 与候选块打分，直接移植的价值不大；方法论价值在"先用 oracle 定预算、再看 indexer 差距"这一评估顺序，可用于在昇腾上标定 QLI 的候选块大小。
- **DeepSeek 栈组件**：无

##### IX11. [Predict, Reuse, and Repair: Accelerating Dynamic Sparse Attention for Long-Context LLM Decoding](https://arxiv.org/abs/2606.30389)

- **来源**：论文（arXiv 预印本） · 2026-06-29
- **摘要**：Top-k 稀疏注意力的 decode 存在"先选择、后注意力"的串行依赖（选择占单 token 延迟最高 41%；上下文从 16K 到 512K，这条串行路径占解码延迟的 60% 到 71%）。PRR 不改模型：用指数滑动平均预测器外推本步的 Top-K 块集合，在真实 Top-K 选择进行的同时对预测集合投机计算稀疏注意力，真实集合得到后用 online-softmax 只对漏选块补算并合并。H100、TP=2、batch 1 下，相对串行执行平均加速 1.35×（Quest）与 1.47×（InfLLM-v2），预测集合与真实集合重合约 98%。自研 CUDA kernel，已开源。论文中的 DSA 指动态稀疏注意力而不是 DeepSeek Sparse Attention，实验对象是 GQA 模型（含 DeepSeek-R1-8B 蒸馏版）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要新的 kernel 接口（稀疏注意力返回输出、softmax 分母与运行最大值，并支持增量合并），以及打分与注意力并行时的带宽余量。V4.1-Flash 的 indexer K 跨层共享、主注意力是 MLA 的 MQA 模式，状态形状与论文设定不同；每个请求还要维护逐块状态，校准依赖 prefill 阶段的重要性分数轨迹，与前缀缓存命中、chunked prefill 的交互论文没有讨论。
- **DeepSeek 栈组件**：无

##### IX12. [UNIQUE: Universal Top-k Sparse Attention for Training-free Inference and Sparsity-aware Training](https://arxiv.org/abs/2605.27740)

- **来源**：论文（arXiv 预印本） · 2026-05-26
- **摘要**：针对免训练 Top-k 稀疏注意力在高稀疏度下掉点、又难以兼顾稀疏感知训练的问题。UNIQUE 以 KV 页为粒度，用"页内 key 均值与 query 的点积加标准差偏置"打分，Top-k 用两轮 8-bit radix 选择；打分的收尾阶段融合矩阵乘、偏置与组内最大值，中间分数不写回 HBM。H100、Ministral-3-8B、预算 512 下 LongBench-Pro 36.58、RULER 90.78（全注意力为 37.70 与 93.15）；batch 80、32K 时注意力 kernel 较稠密 FlashInfer 快 11.4×。默认免训练，也可 LoRA 微调；vLLM 加自研 CUDA kernel，未开源；实验模型为 8B 级 GQA 模型，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。机制免训练，但 V4.1-Flash 的分层 indexer 是训练出来的，替换打分函数等于改变模型见到的选择分布，需要逐层验证质量。kernel 侧要在昇腾上新写融合打分与 radix Top-k 算子，不能只改调度或元数据。论文的预算口径前后不一致（表题写 KV token 数，正文写页数），引用时需要注明。
- **DeepSeek 栈组件**：无

##### IX13. [PQ-HSA: Reusing Product-Quantized Scores for Hybrid Sparse-Approximate Attention](https://arxiv.org/abs/2609.33746)

- **来源**：论文（arXiv 预印本） · 2026-09-27
- **摘要**：decode 稀疏注意力把未选中的 token 权重置零，聚合类任务因此掉点。PQ-HSA 在 prefill 后对每个 KV 头的 key 建倒排文件加乘积量化的索引（每 token 每 KV 头 4 字节码），decode 每步扫描全部码字得到逐 token 的近似 logit，一份分数两用：排名靠前的 token 用原始 K/V 精确计算，其余按簇求和后作为背景项进入同一个 softmax。单卡 H20、vLLM、Llama-3.1-8B、128K、1–2% 预算下，背景项使宏平均由 0.71 升到 0.83；注意力调用较 FlashAttention-3 快 1.58×。不改模型，以 vLLM 插件形式实现并开源；实验模型为 GQA 模型，未在 DeepSeek 稀疏模型上验证。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 量化 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。接入面是 prefill 后建索引与 decode 注意力调用两处，不改引擎源码；但需要昇腾上的码字扫描、逐簇归约与批量 k-means kernel。论文的收益模型依赖 GQA 组大小，V4.1-Flash 的主注意力是 MLA 的 MQA 模式，不直接适用；新 token 每 256 步才编码进索引，与前缀缓存命中时索引如何复用，论文没有给数据。
- **DeepSeek 栈组件**：无

##### IX14. [Self-Indexing Attention for Compression-Compatible Sparse Long-Context LLM Inference](https://arxiv.org/abs/2609.13205)

- **来源**：论文（arXiv 预印本） · 2026-08-16
- **摘要**：稀疏注意力的索引与 KV 压缩通常是两套表示，prefill 与 decode 的检索策略也不同。Self-Indexing Attention 用逐层、逐 KV 头的随机 Hadamard 变换旋转 Q 与 K，key 的符号位同时充当 1-bit 索引与压缩表示，分数是符号一致数减去阈值乘 key 范数，按位计数即可；prefill 在组内共享候选，decode 在头间共享候选。约 5% 密度下 prefill 算子快 6.1×、decode 快 10.3×；在 DeepSeekV4-Flash（0731）上用它替换原生 FP8 indexer cache，LongBench Pro 64K 总分相近，decode 池容量增加 34.0%。不改权重，未见开源；硬件平台未具名，模型版本与 V4.1-Flash 的关系未能核实。同组前作 Self-Indexing KVCache（arXiv 2603.14224）给出了查表打分与 2-bit KV 的 kernel 细节。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：算子 / 量化 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。改动点在 indexer 写入（旋转加符号打包）与 Top-K 打分 kernel，模型权重不变。昇腾缺少论文所依赖的按位矩阵指令，popcount 打分需要用 Ascend C 另行实现并验证吞吐。质量证据只有 LongBench Pro 与 RULER 的少量运行，检索保留质量 81.95%，低于精确 Top-K 的 92.55%。
- **DeepSeek 栈组件**：无

##### IX15. [STS: Efficient Sparse Attention with Speculative Token Sparsity](https://arxiv.org/abs/2605.15508)

- **来源**：论文（arXiv 预印本） · 2026-05-15
- **摘要**：现有 token 稀疏方法的选择逻辑紧挨着目标注意力，既占关键路径，又通常只在 decode 生效。STS 离线按注意力 Top-k 索引的交集，把目标模型的每个头映射到草稿模型的一个头；在线由草稿模型的稠密注意力逐头取 Top-k 得到 token 级掩码，经映射交给目标模型做块稀疏注意力，掩码随投机批次生成与丢弃。因为掩码提前已知，还可以预取已卸载的 KV 块。H20 上 Llama-3.1-8B 配 1B 草稿模型：10K、32K、100K 上下文相对稠密注意力加速 1.36×、2.06×、2.88×；预取把卸载带来的延迟开销从 14–19× 降到 6–8×。不改模型；实现在 vLLM v0.9.2 与 FlashInfer v0.1.6 上，未见开源链接；实验模型是 Llama-3 系列，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。V4.1-Flash 自带训练过的 indexer，不需要用草稿模型的注意力来选 token。若要利用"选择结果提前已知"这一性质，需要让 DSpark 的草稿阶段或跨层复用的索引来驱动预取，并改注意力 kernel 接受逐头的掩码，属于新 kernel 与调度改动；昇腾侧原生 FlashMLA 目前只对 DSpark、DFlash 投机开放，动态投机与 decode 上下文并行的组合不支持。
- **DeepSeek 栈组件**：DSpark

##### IX16. [VSPrefill: Vertical-Slash Sparse Attention with Lightweight Indexing for Long-Context Prefilling](https://arxiv.org/abs/2603.04460)

- **来源**：论文（arXiv 预印本） · 2026-03-03
- **摘要**：可训练的块级门控对掩码的预测本身仍是二次复杂度。VSPrefill 利用注意力里的"竖列"（全局重要的 token）与"斜线"（固定的相对位置）结构，用一个小的 VSIndexer 从 RoPE 之后的 K 与 V 直接输出两条分数，把掩码构造降到线性复杂度；训练时冻结骨干，用改写的 FlashAttention 在线聚合真值做 KL 蒸馏；推理时按累积阈值逐层定预算，融合 kernel 即时合并两列有序索引。H20 上 Qwen3-4B-Instruct 与 Llama-3.1-8B 在 RULER 4K–128K 上平均加速 1.91× 与 1.75×，128K 的 Pareto 点为 4.95×，LongBench 保留 98.35% 与 98.13%。需要轻量训练（Qwen3-4B 适配约 6 GPU 小时），未见开源链接；只覆盖 prefill，训练长度到 32K 而评测到 128K；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：训练 / 推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要为每个模型训练并挂载 VSIndexer，属于模型侧改动。V4.1-Flash 已有训练好的分层 indexer，其 K 由源层的 compressor latent 导出，输入形态与这里的"RoPE 后的 K 拼接 V"不同，不能直接套用；可单独借鉴的只有 kernel 写法（query 无关的线性 indexer、训练时不落地 n×n 矩阵的真值聚合、推理时按块读索引并用 Merge Path 合并），而 TileLang 在昇腾上是否可用未核实。
- **DeepSeek 栈组件**：无

##### IX17. [UniPrefill: Universal Long-Context Prefill Acceleration via Block-wise Dynamic Sparsification](https://arxiv.org/abs/2605.06221)

- **来源**：论文（arXiv 预印本） · 2026-05-07
- **摘要**：现有的 prefill 稀疏化只加速注意力算子，在线性或滑窗的混合架构上收益被摊薄，而且多数不支持连续批处理。UniPrefill 在每个全注意力层用最后 128 个 query 对全长打分，按 64 token 的块做 top-p（阈值 0.99 或 0.98）保留，sink 与查询窗口恒保留；被丢弃的 token 的状态原样带到后续所有层，因此注意力与 GEMM 的 FLOPs 同时节省。实现为 vLLM v0.16.0 上的 Triton 融合算子，并扩展调度器以支持 prefill 与 decode 共批以及张量并行。TP=8、128K 输入下 Llama-3.1-8B、Qwen3-Next-80B-A3B、Gemma-3-12B 的 TTFT 最高加速 2.26×、1.68×、1.49×。不改模型，代码开源；只加速 prefill，被丢弃的 token 不写 KV，decode 各层看到的是有损且逐层不同的上下文；GPU 型号未报告；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：调度 / KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。作者已在 vLLM 上开源实现（Triton kernel 加调度器扩展），对通用混合架构有可参考的改动范围。对 V4.1-Flash 有一处结构性障碍：主 KV 与 indexer K 只在 KV 源层与索引源层落盘并跨层复用，"逐层丢弃、各层 KV 长度不同"与之冲突，需要模型侧重新设计。Triton kernel 在昇腾上是否可用未核实。
- **DeepSeek 栈组件**：无

##### IX18. [vAttention: Verified Sparse Attention](https://arxiv.org/abs/2510.05688)

- **来源**：论文（arXiv 预印本） · 2025-10-07
- **摘要**：近似的 Top-k、Top-p 与哈希抽样各自只在特定的分数分布下占优，而且都没有近似质量的保证。vAttention 先取 sink、局部窗与近似 Top-k 给出的重载 token，再对余下的 token 均匀抽样，按用户给定的误差上界与置信参数分别确定分子、分母的采样预算，并逐头逐层在线调整。在 Llama-3.1-8B 与 DeepSeek-R1-Distill-Llama-8B 上，10% 稀疏度下把 HashAttention 的 RULER32K-HARD 平均分提高 4.6 与 4.3 个百分点；论文还指出 oracle 的 Top-p 并不总能达到全模型质量，即固定 k 的 Top-k 不是质量上限。不改模型；索引计算是朴素的 PyTorch，速度收益只在 KV 位于主机时测得，代码开源；实验对象不含 DSA 或 CSA 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。V4.1-Flash 的稀疏注意力由训练过的 indexer 给出固定的 Top-512，主注意力 kernel 按索引取 KV，昇腾上由 QLI 一体完成打分与 Top-K，不支持带重要性权重的随机抽样与变长的索引集；在线替换需要改候选生成与主注意力 kernel，而且抽样带来输出非确定性，与图捕获和 batch 不变性要求冲突。更现实的用法是离线质量评估：用"每头每层注意力输出的相对误差以给定概率不超过给定上界"这一口径去评估固定 k 的选择。
- **DeepSeek 栈组件**：无

##### IX19. [Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse Attention](https://arxiv.org/abs/2611.01022)

- **来源**：论文（arXiv 预印本） · 2026-10-31
- **摘要**：面向智能体长上下文 decode 的 KV 容量与带宽瓶颈，提出不改模型的 4 bit 稀疏注意力：KV 以 NVFP4 按 128 token 的页存储；用 Blackwell 的原生 FP4 张量核对全部 key 做稠密扫描，得到块级的注意力质量；每个 KV 头组共用一组选中的块，只对选中的块做 FP16 的 PV（FP32 累加）；首块与当前块保留 BF16 副本，prefill 走 FP8。不训练 indexer，而是用低精度打分加块级选择。单卡 GB300、128K 上下文、batch 16 下，Qwen3.8-27B 取 64 个块取得 1.94× 的端到端 decode 加速，KV 池容量为 BF16 的 2.58–2.76 倍；取 128 个块时四个模型都没有检出精度损失。载体是 TensorRT-LLM 加 CuTe 与 Triton kernel，未开源；只在 Blackwell 上验证，只针对 GQA 或 MHA 的全注意力层；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：量化 / 算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。依赖 Blackwell 的 FP4 张量核与一整套新 kernel（扫描、选择、gather、打包写入）以及块对齐的缓存布局。vLLM-Ascend 侧连 FP8 注意力都只在 A5 可用，FP4 的量化部分无法直接迁移；可借鉴的只是两点分工：用低精度做稠密打分、用较高精度做 PV，以及按 128 token 的块选择，后者与 V4.1 CSA2 的候选块粒度相近。
- **DeepSeek 栈组件**：无

##### IX20. [SALS: Sparse Attention in Latent Space for KV cache Compression](https://arxiv.org/abs/2510.24273)

- **来源**：论文（arXiv 预印本） · 2025-10-28
- **摘要**：MHA 与 GQA 模型的 KV cache 难以低秩压缩：RoPE 会抬高 key 的方差与秩，压缩 RoPE 之后的 key 不准，压缩 RoPE 之前的 key 又要把全部 key 重构回来才能旋转。SALS 用校准集做特征分解得到联合投影矩阵，只存 RoPE 之前的低秩 key（保留 25% 或 12.5%）与量化的 value；打分只取潜向量的前若干维做点积，选出 Top-N 之后只重构这些 key、施加 RoPE、做稀疏注意力，并用 Triton kernel 把选择、重构、RoPE 三步融合。LLaMA2-7B-Chat、单卡 Ampere、4K 序列下注意力算子比 FlashAttention2 快 5.7×（摘要口径，正文另一处写 7.46×，RULER 一节的上下文长度描述也前后不一）；LLaMA3.1-8B 上 25% 压缩的 RULER 为 80.81（基线 81.60）。不训练，只需离线校准；代码未开源；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子 / 量化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。它是给 MHA 与 GQA 模型外挂一层投影与量化的 value cache，需要改模型结构、缓存格式并新写 kernel。V4.1-Flash 已有压缩的潜向量，indexer K 本来就由 compressor 的 latent 导出，不需要再叠一层低秩投影，所以"不适用"。可参考的只是两条经验：用低维潜向量做代理打分，以及浅层不稀疏化。
- **DeepSeek 栈组件**：无

##### IX21. [Fathom: Per-Query Read Depth for Sparse Decoding over Offloaded KV Caches](https://arxiv.org/abs/2609.17652)

- **来源**：论文（arXiv 预印本） · 2026-09-15
- **摘要**：KV cache 与打分索引都放在主机内存时，decode 一步的瓶颈是对全部 n 个 key 做扫描排名的 PCIe 流量。Fathom 把 key 量化成每通道 4 bit 的均匀码（每 64 个 token 的块内每个通道一个 scale），按"通道优先、位平面"存放，读前 t 个位平面恰好就是该通道的 t-bit 量化；每个 query 按边际误差做逆注水，决定每个通道读 0–4 位，同一 KV 组的 query 头共用一份计划。不改模型，只需离线校准通道方差。A100、Qwen3-8B、k=512、batch 1、1M token 时，56-bit 读取的 decode 步 GPU 时间为 177 ms，比 136-bit 的对比扫描（296 ms）快 1.67×；若索引留在 HBM 则不更快。Triton 原型加研究用的卸载框架，已开源，未集成到 vLLM 或 SGLang；实验对象是 GQA 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 量化 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要新的 indexer K 存储格式（通道优先的位平面）与新的扫描 kernel；vLLM 与 vLLM-Ascend 现有的 FP8 与 MXFP4 indexer K 不是均匀标量码，论文明确说这类格式的前缀是符号位和指数位，收益要实测。而且只有索引卸载到主机时才有时间收益，vLLM-Ascend 上 layerwise 在 V4.1 能否使用取决于后端与硬件（A2 的 Mooncake 池不支持）；卸载表均为 batch 1，128K 以上用合成 KV。
- **DeepSeek 栈组件**：无

##### IX22. [UlaCache: Unified Logical Addressing for Sparse LLM Serving](https://arxiv.org/abs/2610.29820)

- **来源**：论文（arXiv 预印本） · 2026-10-21
- **摘要**：稀疏注意力减少了每步读取，但未被选中的 KV 仍须保留，容量仍然限制 decode 并发；HiCache 与 LMCache 的 CPU 部分只用于前缀复用，HiSparse 的 GPU 缓冲只是 CPU 副本，MLA 在 TP 下每个 rank 还各存一份相同的 KV。UlaCache 让引擎用稳定的逻辑 ID 分配、访问、释放 KV，存储层负责物理放置、驻留与搬运：TP 下 KV 与 index key 按逻辑地址分片到各 rank，计算 rank 在本地缓冲命中、未命中经 CUDA IPC 取回，分数 all-gather 后统一 Top-K；GPU 池跨请求共享，由位图桶式的并行 LRU 管理。不改模型，集成在 SGLang v0.5.22，开源。TP 下可用 KV 容量为 HiSparse 的 9.3–11.4 倍；开启 MTP 投机时峰值 decode 吞吐为 HiSparse 的 1.10×（GLM-5.3、8×H200、DPA）与 1.59×（TP），HY4 Preview 在 8×B300 上为 1.27× 与 1.93×。实验不含 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 通信
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要跨 GPU 与 CPU 的存储池、地址映射、每次访问返回"存储区加物理槽位"的视图、TP 跨 rank gather 以及 LRU 的设备端 kernel；vLLM 上游要以 hybrid KV cache manager 的 block ID 作为逻辑地址来改造 block pool 与注意力元数据。vLLM-Ascend 还要把 CUDA IPC 与 CUDA stream 换成昇腾的等价机制，而 layerwise 在 V4.1 上能否使用取决于后端与硬件（教程里 A2 的 Mooncake 池不支持，Memcache 池在 Prefill 侧开着）。可以参考它的 SGLang 集成。
- **DeepSeek 栈组件**：无

##### IX23. [NOSA: Native and Offloadable Sparse Attention](https://arxiv.org/abs/2510.13602)

- **来源**：论文（arXiv 预印本） · 2025-10-15
- **摘要**：训练无关的 KV 卸载因训练与推理的稀疏模式不一致，在长生成任务上明显掉点；可训练的块级稀疏注意力质量好，但访问不受约束、无法卸载。作者观察到 InfLLMv2 相邻解码步的选择只有约 80% 的局部性，不足以抵消 PCIe 带宽的限制，于是把选择拆成两部分：查询相关的 Top-k 不设约束；查询无关的"驱逐头"给每个 KV 一个重要性分数，未被选中的以后也不再选。可以证明局部性的下界是 k_e/k，因此每步从主机搬到 GPU 的 KV 量有上界。需要在长上下文继续预训练与 SFT 阶段启用。自训的 1B、3B、8B 模型在 LongBench 与 HELMET 上优于卸载基线；A800 单卡、PCIe 4.0、96K 输入、等效 batch 64 时 decode 吞吐最高为全注意力的 5.04×、InfLLMv2 的 1.92×。配套的卸载系统基于 FlashInfer 与 Triton，未集成进 vLLM 或 SGLang，代码开源；实验对象不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。局部性约束必须在训练期注入，对已发布的 V4.1-Flash 权重不适用。它的卸载系统是独立实现，"块选择、集合差、批量主机到设备传输"这条路径若要在 vLLM-Ascend 上借鉴，需要新增主机侧索引卸载的传输算子，而 layerwise 在 V4.1 上能否使用取决于后端与硬件（教程里 A2 的 Mooncake 池不支持，Memcache 池在 Prefill 侧开着）。在通用实现下它反而比 InfLLMv2 慢，说明收益很大一部分来自系统实现。
- **DeepSeek 栈组件**：无

##### IX24. [Unifying Sparse Attention with Hierarchical Memory for Scalable Long-Context LLM Serving](https://arxiv.org/abs/2604.26837)

- **来源**：论文（arXiv 预印本） · 2026-04-29
- **摘要**：完整 KV 放进主机内存之后，稀疏注意力受制于不规则的 GPU 与主机之间取数，以及逐头元数据按最坏情况预分配。Spin 基于 vLLM，把多种粒度的稀疏算法统一成 Index、Select、Offload、Retrieve、Attention 五段流水线，取数与卸载由系统接管；按头的物理页配"必需页"与"缓冲页"两级 GPU 缓冲、时间戳分桶的近似 LRU 与两级页表。Qwen3-14B 在 A100 上（1.5 req/s）在线吞吐为 vLLM 的 2.34–3.80×，TTFT 低 7–9×，元数据的 HBM 占用减少 49–78×；摘要称相对原算法实现端到端 1.66–5.66×。不改模型；约 7K 行 C++ 与 CUDA 加 3K 行 Python，未见开源链接；TPOT 高于 vLLM，没有精度数字；实验模型是 MHA 与 GQA 模型，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要新的"按头分区"的 KV 缓冲管理器、GPU 上的 LRU 与批量拷贝 kernel 以及主机侧的元数据表，属于新的运行时部件。vLLM 上游的 KV 管理按 KV cache group 组织，不按"被选中的分区"驻留；vLLM-Ascend 上 layerwise 在 V4.1 能否使用取决于后端与硬件（教程里 A2 的 Mooncake 池不支持，Memcache 池在 Prefill 侧开着）。V4.1 的选择单位是 token 而不是块或簇，按页取回的效率会打折。
- **DeepSeek 栈组件**：无

##### IX25. [Mosaic: Efficient CPU-GPU Coordinated Block-Sparse Attention for Long-Context Decoding](https://arxiv.org/abs/2605.07719)

- **来源**：论文（arXiv 预印本） · 2026-05-08
- **摘要**：KV 卸载或 PD 分离之后上下文 KV 常驻 CPU，块稀疏 decode 要么受 PCIe 取块限制，要么让 CPU 侧的 Top-K 与注意力占住关键路径（GPU 空闲超过 60%）。Mosaic 用一个 0.112M 参数的预测器在线判定每个头是"流式头"还是"检索头"：流式头只看 GPU 常驻的 KV，检索头按访问代价选块大小并逐头定预算；检索任务进入统一的优先级队列，由 CPU 核与 GPU 动态领取。A100 上 Llama-3.1-8B 与 Qwen2.5-7B 的 TPOT 比调优后的 Quest 快 1.9–3.7×，RULER 均分距全注意力 0.78 与 1.54 分。不改模型，但每个模型需要约 8 小时的离线画像；基于 Hugging Face Transformers，约 2K 行 Python 加 3K 行 C++ 与 CUDA，已开源。作者自述对模型自带 indexer 的方法，其预算与粒度选择不直接适用。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。算法主体对自带 indexer 的 V4.1-Flash 不适用。可迁移的只有"CPU 与 GPU 协同执行稀疏检索"的调度思路，而这需要主机侧能按 V4.1 的量化 KV 记录做稀疏注意力的算子、每层把 query 下发到主机并回传合并，以及 NPU 可直接访问的常驻 KV，都是新部件，落点未核实。
- **DeepSeek 栈组件**：无

##### IX26. [DexAttention: Distributed Sparse Attention through Rapid Online Planning and Persistent GPU Execution](https://arxiv.org/abs/2611.23512)

- **来源**：论文（arXiv 预印本） · 2026-11-17
- **摘要**：上下文并行下做稀疏注意力，各 GPU 仍可能经 ring 或 all-gather 收到整段 KV，动态掩码的规划代价还可能超过它节省的时间。DexAttention 用 GPU 加速的拓扑感知聚类分配 tile（不改变输入的归属），CPU 上的贪心调度器产出每个 rank 的传输与计算表，每个 GPU 每趟只启动一个常驻 kernel，按依赖信号派发并与通信重叠；节点内各 GPU 共享的远端数据在网卡只接收一次再本地转发。16 张 RTX A5000（4 个节点）上，11 组训练配置的端到端几何平均加速 1.39×，块级稀疏的视频注意力比 Ring Attention 快 2.11–2.37×，动态规划每趟 6–23 ms。不改模型，面向训练与 prefill 的上下文并行；基于 PyTorch、NCCL、NVSHMEM 与 FlashAttention 2，代码开源。一个重要的反面结论：token 级 Top-K 的选中集合覆盖了每个 GPU 上 99–100% 的前序 KV，不带来通信节省；prefill 上相对 Ring Attention 只有 0.98–1.07×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：通信 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。依赖 NVSHMEM 信号驱动的常驻注意力 kernel 与新的规划器。vLLM 上游在 decode 上下文并行下对稀疏 indexer 采用"只交换各 rank 的局部 Top-K 候选再合并"，昇腾侧是 `distributed_topk`，而且 V4.1 层在昇腾上 `supports_dcp=False`，没有可以直接挂接的分布式稀疏执行层；昇腾上是否有与 NVSHMEM 对应的原语未核实。收益是在低带宽互联（PCIe 加单网卡）上取得的，放到高互联带宽环境会明显缩小。
- **DeepSeek 栈组件**：无

##### IX27. [SparseServe: Unlocking Parallelism for Dynamic Sparse Attention in Long-Context LLM Serving](https://arxiv.org/abs/2509.24626)

- **来源**：论文（arXiv 预印本） · 2025-09-29
- **摘要**：动态稀疏注意力把 decode 瓶颈从 HBM 带宽转到 HBM 容量：所有 KV 都得留在 HBM 以备被选中，限制了 batch。SparseServe（基于 vLLM）把全量 KV 放在主机内存，HBM 只做按头的块级 LRU 缓存，块元数据留在 HBM；碎片化的按头传输用两个引擎解决——主机到设备由一个 GPU kernel 并行直读所有选中块（超过 20 GB/s，普通拷贝不到 5 GB/s），设备到主机先整块拷到缓冲、再由 CPU 线程异步散写（超过 23 GB/s）。调度器用"过去 12 步选中块的并集"估计 decode 的工作集，只在总工作集不超过可用 HBM 时接纳请求；prefill 按层分段执行，使 HBM 占用不超过一层。不改模型，未见开源链接。A100 40GB、PCIe Gen4、7B 与 8B 模型、token 预算 2048 下，相对 vLLM 的 TTFT 最多降低 9.26×，吞吐最高 3.14×，TBT 高出不超过 20%；实验用的是外挂在稠密模型上的块级稀疏注意力，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。不需要重训，改动在调度器（接纳条件增加可用 HBM 约束）与执行器（按层分段 prefill、保存与加载的流水）。vLLM-Ascend 上需要等价于 GPU 直读与 CPU 散写的传输算子；按层分段 prefill 要与 ACL Graph 的整图捕获以及 V4.1 的跨层索引依赖协调，而 layerwise 在 V4.1 上能否使用取决于后端与硬件（教程里 A2 的 Mooncake 池不支持，Memcache 池在 Prefill 侧开着）。工作集估计依赖"相邻 query 选中的块高度重叠"，这一性质在训练得到的 token 级 indexer 上是否成立没有测过。
- **DeepSeek 栈组件**：无

##### IX28. [XM-Sparse: High-Throughput Sparse-Attention LLM Serving over Scale-up Memory Pools](https://arxiv.org/abs/2611.22280)

- **来源**：论文（arXiv 预印本，Netpreme 与 HKUST；评测用厂商自家内存扩展产品的虚拟机） · 2026-11-17
- **摘要**：稀疏注意力解码只读被选中的 KV，但必须保留全部历史 KV，HBM 容量限制了并发；现有卸载系统走主机内存，受 PCIe 带宽与容量限制，还把热 KV 缓冲和整份 indexer key 缓存留在 HBM（128K 时约占 DeepSeek-V3.2 与 GLM-5.3 示意配置总 HBM 的 33.7% 与 24.9%）。XM-Sparse 把全量 KV 与 indexer key 缓存都放到经 NVLink 直连的 DDR5 内存池：KV 按需取回，取回与注意力融合进改过的 FlashMLA kernel；indexer key 页用 GPU 发起的 DMA 预取并做优先级调度，让位于按需取回与模型通信。SGLang 之上约 8K 行实现；8 张 B300 中 4 张跑解码、另 4 张模拟内存节点。相对 HiSparse，DeepSeek-V3.2 与 GLM-5.3 的生成吞吐为 1.57–1.75× 与 2.05–4.52×，但相对同一后端的朴素集成只有 1.10–1.34× 与 1.06–1.29×，大部分增益来自内存池本身的带宽。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。依赖 scale-up 内存池这类硬件（论文设定为 NVLink 5.0 下每 GPU 900 GB/s 的 DDR5 节点），vLLM-Ascend 没有现成等价物，不能直接移植。可借鉴的是两点机制证据：indexer key 缓存是确定性全量扫描、适合预取，而 KV 取回是延迟受限（把热缓冲缩到 2K、miss 率升到约 25%，吞吐反而上升）；取回与注意力融合的 kernel 把常驻 tile 排在缺失 tile 之前。吞吐数字采用固定 15% miss 率的模拟负载，引用时需要注明。
- **DeepSeek 栈组件**：无

##### IX29. [LISA: Linear-Indexed Sparse Attention for Efficient Long Chain-of-Thought Reasoning](https://arxiv.org/abs/2607.19358)

- **来源**：论文（arXiv 预印本，阿里巴巴等） · 2026-05-29
- **摘要**：把已有的推理模型（DeepSeek-R1-Distill-Qwen 1.5B 与 7B）的 28 个 block 中 23 个改造成 LISA 层：线性注意力分支与固定预算的稀疏自注意力分支并联、逐层门控；稀疏分支的 indexer 借鉴 DeepSeek V3.2 的 Lightning Indexer（每 4 个教师头对应 1 个 indexer 头，分数相加后取 Top-256），读全量 KV cache 里对应的位置。两阶段训练各约 240 H100 GPU 小时，额外参数约 6.0–7.4%。1.5B 模型五项数学基准平均由 51.6 升到 57.1，单张 A100、eager 模式下每样本平均延迟由 300.0 s 降到 228.4 s（降 23.9%）；7B 为 65.9 对 70.6、318.7 s 对 235.9 s。indexer 选中的 token 覆盖教师注意力质量的 80%（Top-512 为 88%）。保留全量 KV，没有在 vLLM 或 SGLang 里实现。
- **与 DeepSeek 模型演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要两阶段训练，不能套用到已发布的 V4.1-Flash；作者明确说明保留全量 KV cache、indexer 仍扫描全上下文，序列级复杂度仍是二次，收益只是常数因子。对 vLLM-Ascend 没有可直接移植的内容，参考价值在"小预算 Top-M 即可覆盖约八成注意力质量"这一训练侧证据，以及没有自定义 kernel 时 eager 模式下的实现代价。
- **DeepSeek 栈组件**：无

##### IX30. [Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](https://arxiv.org/abs/2609.38832)

- **来源**：论文（arXiv 预印本，北京大学） · 2026-09-30
- **摘要**：NAMOH 把注意力头当作专家：每个 token 由路由器激活 H 个头中的 K 个，路由发生在 QKV 投影之前，未被选中的 token 与头组合不生成 Q、K、V，也不占 KV cache；每个头只保存并注意路由到自己的 token 子序列，因此不需要扫描全历史来打分。相对 H 头的 MHA，KV 存储为 K/H，每步 KV 访问约为 (K/H) 的平方（H=32、K=8 时分别为 1/4 与 1/16）；可选的"头相对 RoPE"把位置编码跨度从 T 压到约 T·K/H。从零训练 0.6B–1.2B 模型（每个 24B token）：NAMOH-32A16 在 10 项基准平均 41.13，高于 MHA-32 的 39.73 与同存储、同激活的 SA-16 的 37.11。需要从零训练，不是 DeepSeek 模型。
- **与 DeepSeek 模型演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要从零训练，对 V4.1-Flash 不适用。引擎侧若将来支持这类模型，需要"按头变长的打包注意力"与按头的 KV cache 组，decode 只启动被激活头的 query；现有 vLLM 与 vLLM-Ascend 的注意力后端都假设每个头看到同一序列，改动量大。它的价值是指出一条不同于"学习式 indexer"的稀疏化路线：路由只看当前 token，不随上下文长度增长。
- **DeepSeek 栈组件**：无


## 5. 工程条目：vLLM / vLLM-Ascend / SGLang / 内核库

按来源类型排列："来源"字段末尾的括号写明核实层级。GitHub 页面在检索当天被账号级限流，vLLM-Ascend 有 8 个 PR（涉及 6 张卡）只有本机仓库的提交正文，已在各卡标明。

##### EN01. [vLLM-Ascend PR #17496：Support DeepSeek V4.1 decoder bounded replay](https://github.com/vllm-project/vllm-ascend/pull/17496)

- **来源**：vLLM-Ascend PR（页面亲读，PR 描述与本机 squash 提交逐字一致） · 2026-10-15
- **摘要**：对齐上游 vLLM #58132：prefill 时最后一个 KV 源层之后的解码器层（40 层中的第 21–39 层）只持有滑窗 KV，这些层只处理每条请求末尾的滑窗 token，解码 token 与 prompt logprobs 所需的行保留；回放批次与独立的注意力元数据经 MRV2 的 model-state hook 准备，由 Triton kernel 收集行、位置与 slot mapping，并跨 DP rank（含空闲 rank）协调回放决策与 token 数。开关为 `--swa-bounded-replay`；要求 MRV2 且图模式为 NONE 或 FULL_DECODE_ONLY，裁剪只在 eager 步发生；序列并行要求 DSA CP，投机解码只支持窗口兼容的 DSpark，PP、PCP、DCP、microbatching、LoRA 以及回放边界之后带 Engram 层的配置会禁用回放并告警。PR 的测试一节只写了 "Waiting to be tested"，没有吞吐或时延数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。已在 vLLM-Ascend 合入，是 Ascend 侧对应上游 layer-20 replay 的落点（`vllm_ascend/models/deepseek_v41/decoder_replay_layers.py`）。剩余工作不是移植，而是放开图模式与补性能数据：PIECEWISE 图下的回放（#19286）与 DP>1 无 PCP 时的行为均未核实。
- **DeepSeek 栈组件**：无

##### EN02. [vLLM-Ascend PR #18936：decoder bounded replay 扩展到 Model Runner V1 / V2](https://github.com/vllm-project/vllm-ascend/pull/18936)

- **来源**：vLLM-Ascend PR（页面亲读＋本机提交比对） · 2026-10-19
- **摘要**：把回放所需的 query offset、position、slot mapping 与 DP 协调下沉到 `NPUModelRunner` 与 `AscendModelState`，回放后恢复原执行上下文；去掉对旧版 vLLM 0.30 回放协议的兼容层，改用当前上游回放 API；修正 PD 场景下"仅通知型回放请求"的 KV 传输完成上报；重建 DSpark 的 SWA cache spec 时转发继承的 `bounded_replay` 设置。功能验证：Ascend 950DT、MRV2 eager、P 与 D 两侧显式开启 DSpark 5 token 与回放，3/3 条端到端请求通过，AISBench 固定 GSM8K 48 题得 44/48；吞吐与时延写明 "Hardware measurements remain pending"。合并时 A3 四卡端到端因模型拉取失败未跑通，两个端到端用例随后在 PR 内被移除。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / KV / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。已合入，说明 DSpark 草稿器与回放共存的前提已经具备。A3 多卡路径与性能数字仍缺，做容量规划时不能假设回放在昇腾上有收益，需要自己测。
- **DeepSeek 栈组件**：DSpark

##### EN03. [vLLM-Ascend PR #19321 / #20210：SWA bounded replay 与 PCP、DP 的组合](https://github.com/vllm-project/vllm-ascend/pull/19321)

- **来源**：vLLM-Ascend PR（#19321 页面亲读＋本机提交比对；#20210 由核实代理开页） · 2026-10-29
- **摘要**：#19321 让回放与 Prefill Context Parallel（PCP）共存（含关闭前缀缓存的冷 prefill）：回放时每个 PCP rank 保留自己原本拥有的后缀 token，回放边界按全局请求计算并重建注意力元数据，不重新切分 token 以保持 KV slot 归属；要求 DP=1 且 prefill 为 eager。端到端在 8 张 Ascend 950DT（PCP=8、TP=1、EP=8、MRV2、eager、关闭前缀缓存）10/10 通过，worker 日志确认第 21–39 层走了回放，GSM8K 固定 48 题 44/48。#20210 进一步放开 PCP 与 DP 同时使用（DP2 / PCP4 / TP1 加 EP，18/18 请求完成），GSM8K 43/48，但作者自述精度验收标准尚未确立，一条 1905 token 的用例与全量路径输出不一致且原因未查。两者都没有做回放前后的吞吐对比。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / KV / 通信
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。已合入。对长上下文 prefill 的 1M 场景，PCP 是必选项，这条线说明"回放 + PCP + DP"在功能上已通；下一步是 eager 之外的图模式与性能数据，引用时应注明尚无收益证据。
- **DeepSeek 栈组件**：DSpark

##### EN04. [vLLM-Ascend Graph Mode Guide 与 PR #12744：ACL Graph 约束与 Breakable ACL Graph](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html)

- **来源**：vLLM-Ascend 官方文档（页面亲读）＋ vLLM-Ascend PR #12744（核实代理开页＋本机提交比对，2026-08-24 合并） · 2026-08-24
- **摘要**：文档给出昇腾图路径与后端兼容表：默认图路径用 `torch.npu.NPUGraph` 做 ACL Graph 捕获与回放；`mla_v1`、`context_parallel/mla_cp`、`sfa_v1`、`context_parallel/sfa_cp` 都只支持 UNIFORM_BATCH（"full graph is more restricted"），上下文并行下 FULL 模式 "not sufficiently supported"，请求的图模式会被自动收窄为 mixed 或 piecewise；编码器—解码器模型在 Ascend 上回落到 PIECEWISE 或 NONE。PR #12744 引入 BreakableACLGraph：分段 ACL Graph 不再依赖 torch.compile，用装饰器即可分段；开关为 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`（上游会对部分架构自动打开，Ascend 在该变量缺省时保持关闭）。页面没有性能数字；线上 latest 页与本机快照（多出 "Static kernels with Breakable ACLGraph" 小节）内容不一致。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。已合入但默认关闭。V4.1 的回放只在 eager 步裁剪，DSA V4.1 后端又不在文档的兼容表内，混合注意力层在 NPU 上的图覆盖仍要靠 PIECEWISE 或 Breakable 路径逐项打通；收益需在 950DT 上实测，并按安装版本核对文档。
- **DeepSeek 栈组件**：无

##### EN05. [vLLM-Ascend PR #16925：Add DeepSeek V4.1 framework support（压缩 / 共享 KV cache 分配）](https://github.com/vllm-project/vllm-ascend/pull/16925)

- **来源**：vLLM-Ascend PR（页面未能打开；描述取自本机 squash 提交正文，合并状态见 #16422 页面的交叉引用） · 2026-09-21
- **摘要**：V4.1 在 vLLM-Ascend 的框架接入：增加 V4.1 DSA 注意力与上下文并行、压缩 / 共享 KV cache 分配、compressor 环形缓冲状态与 DSpark 集成，并注册文本与视觉模型、权重加载和 ModelSlim 量化。KV 建模（本机代码）：A5 上滑窗记录为 FP8 值加每 32 个值一个 BF16 scale，主 KV 记录为每字节两个 FP4 值加每 16 个值一个 BF16 scale，`tokens_per_state=compress_ratio`；每个 KV 源槽位把主 KV、indexer K、可选的折叠索引、compressor 状态与若干滑窗层绑成一组别名，再分成 MLA 组、状态组、按列切出的滑窗组与草稿滑窗组（`UniformTypeKVCacheSpecs`）；`bounded_replay` 为真时滑窗层 `prefix_cacheable=False`、`prefix_replay_tokens` 取窗口长度。提交自述不声称端到端精度与双节点结果，A2 / A3 / 310P 的硬件测试待做。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。已合入，是 V4.1 在昇腾上所有 KV 相关优化的起点。滑窗层不参与前缀缓存而靠回放补窗，这一设计与 MiMo 式"滑窗 KV 也进前缀缓存"是两个不同的设计点，比较两者收益需要在同一硬件上实测。
- **DeepSeek 栈组件**：DSpark / Engram

##### EN06. [vLLM 设计文档：Hybrid KV Cache Manager（通用混合 KV 协调器的适用边界）](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html)

- **来源**：vLLM 官方设计文档（核实代理抄录，六个关键句逐字核对一致；文档自述基于 commit 458e74） · 2026-12-10
- **摘要**：通用混合 KV 协调器只处理"full attention 加一种高效注意力"的模型：滑窗层只为最近 `sliding_window_size` 个 token 保留 slot，窗外 block 被释放；前缀命中只要求尾部 `sliding_window_size - 1` 个 token 在缓存中；先求 full 层的最长命中，再在该长度内求滑窗层命中。文档明确该算法不支持没有 full 层或超过两类注意力的模型，`HybridKVCacheCoordinator` 只接受两个 KV cache group；跨层共享 KV 的层由 KVCacheManager 忽略，只在模型 runner 里做 patch。V4 / V4.1 的"滑窗 + 压缩状态 + 跨层共享 KV"超出该范围，上游因此在模型目录内自行声明 KV cache spec（本机 `vllm/models/deepseek_v41/attention.py`：只有 KV 源层声明压缩 KV cache，`compress_ratio==0` 的层是纯滑窗；compressor 状态用 `CircularBufferSpec`）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。属于机制说明，不是待移植项。给稠密模型做 SWA 改造（固定周期的 hybrid SWA）可以直接复用通用协调器；V4.1 这类结构在 vLLM 与 vLLM-Ascend 都必须走模型自声明 spec 的路线，新增层类型时要同步维护上游与 Ascend 两组 spec。线上页比本机快照旧。
- **DeepSeek 栈组件**：无

##### EN07. [vLLM PR #58132：Decoder-side SWA bounded replay for DeepSeek-V4.1（上游）](https://github.com/vllm-project/vllm/pull/58132)

- **来源**：vLLM PR（页面只取到时间线片段；状态框与描述正文未能获取） · 2026-09-22
- **摘要**：上游在编码器侧回放（#56227）之上增加解码器侧回放：最后一个 KV 源层之后的层（V4.1-Flash 40 层中的第 21–39 层）只持有滑窗 KV，prefill 时可以只处理尾部窗口。时间线显示该 PR 于 2026-09-22 标记为 ready，分支于 2026-09-29 删除；AMD 方在 2026-10-09 的移植提交说明 ROCm 经 AMD 模型类提供 V4.1，需要另行构造 `decoder_replay_layers`。本机 vLLM 快照（62d4bc3）中有 `vllm/models/deepseek_v41/decoder_replay_layers.py`，可确认代码已在上游；合并状态、合并日期与性能数字都没有取得页面证据。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。上游已有的机制，vLLM-Ascend 已由 #17496、#18936、#19321 对齐。引用回放收益时应以 vLLM 博客与 PR #59894 的数字为准，本 PR 页面本身没有数字。
- **DeepSeek 栈组件**：无

##### EN08. [SGLang DeepSeek V4 Roadmap（issue #23602）与 Cookbook V4 部署页](https://github.com/sgl-project/sglang/issues/23602)

- **来源**：SGLang issue（roadmap，页面亲读）＋ SGLang 官方文档 Cookbook V4 页（页面亲读） · 2026-10-13
- **摘要**：路线图（2026-04-24 开启、2026-10-13 因不活跃自动关闭，1/11 完成）列出 V4 的 PP 与 PD（#24704）、HiCache 接入压缩注意力 KV（#24691）、BF16 KV 解码路径（#26915）、breakable CUDA graph 加 DP attention（#25195）等 PR 编号，并指出仓库里不少 `deepseek_v4_*` 组件实为通用的 NSA / 稀疏注意力基础设施。Cookbook V4 页给出运行口径：`SGLANG_DSV4_COMPRESS_STATE_DTYPE` 控制 C4 与 C128 压缩状态池的 dtype（默认 float32，可改 bf16，不改权重与主 KV 精度）；`--enable-deepseek-v4-fp4-indexer` 启用实验性的 FP4 C4 indexer，且其 prefill 路径不被图捕获；`--swa-full-tokens-ratio` 在 prefill 与 decode 两侧取值不同（示例为 0.02 与 0.005）；HiSparse 仅在 decode 角色开放。页面没有注意力相关的吞吐数字，各 PR 的合并状态未逐一核实。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 量化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。不能直接移植，但给出了三个可对照的旋钮：压缩状态池精度、indexer 低精度、滑窗层内存占比。vLLM-Ascend 上是否有等价的运行期开关未核实；若要补，落点在 `vllm_ascend/models/deepseek_v41/cache_config.py` 的 cache spec 分组生成处。
- **DeepSeek 栈组件**：无

##### EN09. [SGLang Ascend NPU 文档：DeepSeek-V4-Flash 教程与 Best Practice](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash)

- **来源**：SGLang 官方文档（昇腾硬件平台章节，页面亲读；自述基于 SGLang v0.5.16 与 CANN 9.0.0 镜像） · 2026-12-10
- **摘要**：昇腾上 V4-Flash 走 `--attention-backend dsv4`、BF16 KV、ModelSlim W8A8 量化与默认开启的 NPU Graph；单机 PD 混合配方为 TP8 加 DP8 与 DP attention、page size 128，并显式关闭多项融合（`SGLANG_OPT_FP8_WO_A_GEMM=0`、`SGLANG_OPT_FUSE_WQA_WKV=0`、`SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False`、`SGLANG_OPT_USE_TILELANG_MHC_POST=False`）；1P1D（16 卡）prefill 侧关闭图与 radix cache，decode 侧开 EAGLE 投机（2 步、3 个草稿 token）。压缩器融合开关为 `SGLANG_DSV4_NPU_FUSED_COMPRESSOR=1`，prefill 侧的开关随场景取 0 或 1。页面只给 TPOT 目标 50 ms 与测试形状，没有列吞吐数值。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 量化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。是 vLLM-Ascend 的直接对照：SGLang 在昇腾上已把融合压缩器做成可开关的算子，而 vLLM-Ascend 的 compressor 走 #16422 引入的算子层。两边可以互相验证"融合与否"的收益方向，但文档无吞吐数字，结论需各自实测。
- **DeepSeek 栈组件**：无

##### EN10. [SemiAnalysis InferenceX：MI355X 上 SGLang 服务 DeepSeek-V4-Pro 的 26 天优化](https://inferencex.semianalysis.com/blog/mi355x-deepseek-v4-pro-sglang-110x-in-26-days)

- **来源**：第三方基准博客（SemiAnalysis InferenceX，页面亲读） · 2026-05-26
- **摘要**：记录在 AMD MI355X 单机 8 卡上，SGLang 的 `amd/deepseek_v4` 分支把 V4-Pro（8K 输入 / 1K 输出）从 2026-04-25 首测的 20.4 tok/s/GPU 做到 2026-05-21 的 2,256 tok/s/GPU（9.4 tok/s/user，DP attention），是首测点的 110.5×。注意力相关的 PR：TileLang 注意力路径与 indexer（#24033、#24050）、Triton 稀疏 MLA kernel（#24930）、prefill 与 extend 的 gather 加 attention 融合（#25878、#25977）、压缩器的逐算子融合与 fused softmax pool（#24424、#25020、#25245、#25353）、融合 compress-decode（#24249）与 RoPE Hadamard 融合（#24727）。作者注明 2026-05-02 起的数据均为 FP4，且同负载下 B200 上 SGLang 的曲线在 15–30 tok/s/user 区间仍高出约 5×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。ROCm 专用实现不能复用。可借鉴的是"新模型先在分支上补算子"的节奏与压缩器融合清单，可对照 vLLM-Ascend 上 compressor 与稀疏注意力算子的补齐顺序；文中把 mHC 误展开为 multi-head compress，引用时勿沿用。
- **DeepSeek 栈组件**：mHC

##### EN11. [Huawei CANN cann_ops_transformer：稀疏 MLA 与 lightning indexer 的算子接口](https://atomgit.com/cann/ops-transformer/tree/master/torch_extension)

- **来源**：华为 CANN 算子扩展包（本机 CANN 9.3.0 安装包源码逐行核对；公开仓页面未能获取） · 2026-12-10
- **摘要**：`ops/attention/` 下 45 个算子目录中与 DSA 直接相关的有 `sparse_flash_mla`、`quant_sparse_flash_mla`、`mixed_quant_sparse_flash_mla`、`sparse_lightning_indexer`、`quant_lightning_indexer_v2`、`lightning_indexer_v2`、`compressor`、`kv_compress_epilog` 等。`mixed_quant_sparse_flash_mla` 一次接收原文 KV 与压缩 KV 两路（`ori_kv` 与 `cmp_kv`）及其索引、页表、长度和 `cmp_ratio`，调度元数据由独立的子算子生成（2048 个 int32）；`sparse_lightning_indexer` 带 `candidate_block_indices` 与 `candidate_block_size=8` 等候选块参数。安装包内没有基准数据；`ori`、`cmp`、`mask_mode`、`quant_mode` 的取值语义在文件内没有注释，它们与 V4.1 CSA2 结构的对应是按参数名所作的推断。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。这是 vLLM-Ascend 在 A5 上已经依赖的算子面。新优化若能在现有接口内表达（两路 KV、候选块）就只需改编排层；超出接口语义的改动（新增掩码模式、新的量化格式）需要 CANN 侧配合。
- **DeepSeek 栈组件**：无

##### EN12. [vLLM RFC #53563：SM90 Exact Fused DSA Prefill Indexer](https://github.com/vllm-project/vllm/issues/53563)

- **来源**：vLLM RFC（issue；正文由核实代理抄录，状态与评论未获取） · 2026-08-24
- **摘要**：提议为 `SparseAttnIndexer` 的 prefill 路径增加可选的 SM90 后端：在单个 CUDA kernel 内完成 FP8 打分与精确 Top-K，不把完整分数张量或中间候选写回 HBM。现状路径（gather K、`fp8_fp4_mqa_logits`、物化 logits、`top_k_per_row_prefill`）在 H=1M、B=32、Q=512 时峰值分数块 508.25 MiB，一次 indexer 调用累计物化 64.03 GiB 分数，而最终的 Top-K 索引只有 128 MiB。单卡 H20、合成 FP8 输入（H64、D=128、topk=2048，665 个形状）上相对 vLLM 0.27.1 的 FP32 DeepGEMM 加 TopK 几何平均加速 1.39×，665 个形状中 604 个更快；只保证集合语义，输出顺序不稳定；不含 DCP。作者声明 H800 / H100、真实模型、CUDA Graph 与端到端 TTFT 的验证待做。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。思路与 LiteTopK、StreamIndex 同类，是 Ascend 上 QLI 之外降低 indexer workspace 的方向；kernel 为 CUDA 专用，vLLM-Ascend 需要在 Ascend C 或 CANN 算子内实现，且本机上游快照的 `attention_config` 里尚无对应开关。
- **DeepSeek 栈组件**：无

##### EN13. [vLLM RFC #30055：Sharded Context Parallelism for DeepSeek DSA](https://github.com/vllm-project/vllm/issues/30055)

- **来源**：vLLM RFC（issue；作者来自昇腾社区，正文由核实代理抄录，状态未获取） · 2025-12-04
- **摘要**：指出 DSA 的 indexer 无法按 TP 切分，CP 下每个 rank 都要对自己那段序列完整执行一遍 indexer，且权重与 KV 在 rank 间冗余；提出按单卡粒度做 CP 的 Sharded CP，权重借鉴 FSDP（o_proj 与 q_proj 用 shard linear，需要时异步 all-gather），对 NPU 私有格式（如 Ascend 的 NZ）改用 broadcast。作者称初版在 vLLM-Ascend（Ascend 910C）上对 DeepSeek-V3.2 取得 "336%" 的性能提升（未给 batch、上下文与口径），对应 vLLM-Ascend #4702。该路线后来在 vLLM-Ascend 中被 PCP 取代（本机提交历史 #19493 "Remove legacy DSA-CP implementation"，2026-10-30）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：通信 / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。属于已被 PCP 取代的历史路线，不建议重启。保留价值在于问题定义：indexer 不能 TP 切分，这一点在 V4.1 的分层索引器上依然成立，PCP 与 DCP 的设计仍要回答 indexer 的冗余计算如何消除。
- **DeepSeek 栈组件**：无

##### EN14. [vLLM issue #31473：DeepSeek-V3.2 Performance Optimization Tracking](https://github.com/vllm-project/vllm/issues/31473)

- **来源**：vLLM issue（性能跟踪；正文由核实代理抄录，清单内各 PR 的状态未获取） · 2025-12-29
- **摘要**：上游对 V3.2 在 vLLM 上主要开销项的清单：indexer 多流重叠（#35226）；prefill 侧"当前用吸收式（省访存的 MQA）而非非吸收式（省算力的 MHA）路径，短上下文 prefill 次优，吸收式多约 3.36× FLOPs"，计划对序列长度不超过 topk 的请求走非吸收式 MHA（#34744）；FP8 KV 改用稀疏 prefill kernel（#27532）；decode 侧更快的 `top_k_per_row`（#33680）与长上下文修复（#34265）；Hopper 与 Blackwell 上 indexer 的 MTP 支持（#35878）；TP 下引入 FlashInfer Sparse MLA（#33451）。除 3.36× 这一比值外，页面没有实测吞吐数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。这份清单是 V3.2 时代 indexer 与稀疏注意力优化的索引，多数已在 NVIDIA 落地。vLLM-Ascend 上"按序列长度选吸收或非吸收路径""indexer 与 attention 多流重叠"是否有对应实现未核实，可作为对照检查项。
- **DeepSeek 栈组件**：无

##### EN15. [vLLM 博客 DeepSeek-V3.2-Exp in vLLM 与 IndexCache 文档](https://vllm.ai/blog/2025-09-29-deepseek-v3-2)

- **来源**：vLLM 官方博客（2025-09-29）＋ vLLM 官方文档 features/index_cache（页面显示 2026-04-29）；均由核实代理抄录 · 2025-09-29
- **摘要**：博客给出 Day-0 支持的落地口径：lightning indexer 走 DeepGEMM，稀疏注意力走 FlashMLA；indexer K cache 单独分配 buffer；MLA 每 token KV 为 656 B（512 个 FP8 NoPE 值、4 个 FP32 scale、64 个 BF16 RoPE 值），因此只支持 block size 64；并指出"大 batch 长上下文下 logits 张量在逐行 topk 之前被物化"是明确的挑战。页面没有性能数字。IndexCache 文档给出三个开关：`use_index_cache`、`index_topk_freq`（4 表示 1/4 的层计算）与逐层的 `index_topk_pattern`（F 为 Full，S 为 Shared），同样没有性能数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。属于机制说明：656 B 布局与"只支持 block 64"是 V3.2 路径的硬约束；IndexCache 的 F / S 模式是 V4.1 Full / Reuse 层模式的前身，vLLM-Ascend 上的对应实现见 #9390。
- **DeepSeek 栈组件**：无

##### EN16. [vLLM-Ascend PR #16422：Add DeepSeek V4.1 sparse attention operators（QLI V2 / Sparse Flash MLA / compressor）](https://github.com/vllm-project/vllm-ascend/pull/16422)

- **来源**：vLLM-Ascend PR（核实代理开页＋本机提交比对） · 2026-09-14
- **摘要**：V4.1 在昇腾上的原生算子层：Quant Lightning Indexer V2 及其元数据算子、Sparse Flash MLA 及元数据算子、compressor、index 准备、query 量化、Engram INT8 与配套的 MoE 算子更新；只注册算子能力，模型接入拆到后续 PR。单卡 NPU 算子回归 359 passed，A3 原生重建通过。本机代码位于 `csrc/attention/quant_lightning_indexer_v2/`、`sparse_flash_mla/`、`compressor/` 等目录，以及 `vllm_ascend/attention/sparse_flash_mla.py` 与 `vllm_ascend/attention/indexer.py`。页面时间线记录过一个构建问题：CANN 9.1.0 不导出所需符号，A5 的 OPC 加载 `liboptiling.so` 失败。没有吞吐或时延数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。已合入，是 Ascend 侧 V4.1 注意力路径的底座。RFC #24571 中 FlashMLA 与 DeepSelect 两步替换的都是这一层里的 kernel，对外接口位置不变。
- **DeepSeek 栈组件**：Engram

##### EN17. [vLLM-Ascend PR #9390 / #14633：NPU 上的 IndexCache 与 CANN LightningIndexer](https://github.com/vllm-project/vllm-ascend/pull/9390)

- **来源**：vLLM-Ascend PR（两个页面均未能打开；描述与数字取自本机 squash 提交正文） · 2026-09-29
- **摘要**：#9390 为 DSA 模型（DeepSeek V4 / V4-Flash）实现 IndexCache：解码时 S 层读缓存的 `topk_indices`，F 层执行 `npu_quant_lightning_indexer` 并写 buffer，prefill 始终重算；提交正文给出 DeepSeek V4-Flash、Ascend 910B4、输入 32K 输出 1K 下吞吐 1,423 → 1,554 tok/s（+9.18%），TTFT 6,182 → 5,813 ms，TPOT 186.4 → 171.8 ms，GPQA-diamond −0.51 pt。#14633 把非量化的 LightningIndexer 自定义算子换成 CANN 的 `torch_npu.npu_lightning_indexer`（FP16 / BF16、decode / prefill、`sparse_count` 64 / 256 / 2048 共 24 例 44,544 个索引全部一致），Atlas A3 上算子中位时延 decode KV=4K 由 0.0815 ms 降到 0.0761 ms（快 6.7%），KV=16K 快 5.7%，batched prefill 快 3.4%。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。两者均已合入。IndexCache 的收益是 V4 在 910B4 上的口径；V4.1 已把跨层复用做进模型结构（Reuse 层），这类跨步复用对 V4.1 的增量需要在 950DT 上重测。
- **DeepSeek 栈组件**：无

##### EN18. [vLLM-Ascend PR #17354 / #13716：稀疏 Flash MLA 的两条量化路径（FP8 KV 与 BF16 KV）](https://github.com/vllm-project/vllm-ascend/pull/17354)

- **来源**：vLLM-Ascend PR（两个页面均未能打开；描述取自本机 squash 提交正文） · 2026-10-15
- **摘要**：#17354 把 DSV4 的稀疏注意力统一到 CANN `cann_ops_transformer` 的 MixedQuantSparseFlashMla 算子族，替换原有的树内自定义算子：量化页布局为 608 B/token（RoPE 64 个 BF16 共 128 B、NoPE 448 个 FP8、7 个 BF16 scale 共 14 B、填充 18 B），FP8 滑窗缓存行从 head_dim 加 128 缩到 head_dim 加 96；`max_seqlen_cmp_kv` 与全窗口右边界改由 host 侧的 `max_seqlen_kv` 与 `total_q_tokens` 推导，去掉热路径上的 NPU 到 CPU 同步；TurboQuant 路径以 quantMode=3 共用同一算子。#13716 让 A5 上 BF16 KV 的 DSV4 走 SparseFlashMla，A3 的 FP8 路径不变。两个提交正文都没有吞吐或时延数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 量化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。已合入。它与 V4.1 的 544 B / 320 B packed cache 到 `qsmla` 的路径属于同一算子族的不同量化模式，排查 KV 布局问题时可以对照两套行宽（608 B 与 544 B）。
- **DeepSeek 栈组件**：无

##### EN19. [vLLM-Ascend issue #22898：用双核组并行化稀疏 KV gather 与注意力（A2）](https://github.com/vllm-project/vllm-ascend/issues/22898)

- **来源**：vLLM-Ascend issue（性能提议；正文由核实代理抄录，状态与评论未获取） · 2026-11-23
- **摘要**：作者在 Ascend 910B3 上单独剖析 `SparseFlashMla`：当前混合核组为 1 个 Cube 核加 2 个 Vector 核（1C2V），长上下文 KV 矩阵乘开始前 Cube 必须等两个 Vector 核完成 KV 的 gather 与写入。复现形状是 V4.1-Flash TP8 的单卡形状（1 个请求、1 行 query、8 个 query 头、1 个 KV 头、head_dim 512，读 128 token 滑窗加 512 个长上下文位置），算子中位 Event 时延 37.38 µs，其中 14.43 µs 是 `syncV0C1` 等待，`aiv_scalar_time` 为 23.721 与 21.439 µs，而 `aic_cube_time` 仅 2.378 µs。提议给每行 query 配两个 1C2V 核组，分别处理前后各 256 个长上下文条目，再用 FP32 的 softmax 统计合并；服务级原型（V4.1-Flash W4A8、TP8、约 50K 输入 550 输出、并发 6）输出吞吐由 329.03 升到 332.66 tok/s（+1.10%）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。这是直接面向昇腾的稀疏注意力算子瓶颈证据：瓶颈在 Vector 核的 gather 与搬运，不在 Cube。原型收益只有 +1.10%，作者也说明需要 A/B 测试；结论对 A5 的 `mixed_quant_sparse_flash_mla` 是否成立，需要在 950DT 上重新剖析。
- **DeepSeek 栈组件**：无

##### EN20. [HiSparse 设计：vLLM 上游设计文档与 SGLang 文档](https://docs.vllm.ai/en/latest/design/hisparse.html)

- **来源**：vLLM 官方设计文档（Status: experimental，核实代理抄录）＋ SGLang 官方文档 HiSparse 页（页面亲读） · 2026-12-10
- **摘要**：vLLM 设计：`HiSparseCoordinator` 管理逻辑 host block 与 host / GPU 驻留切换，`HiSparseConnector` 在调度器与 worker 之间搬运；indexer KV 不保留私有的 CPU 副本，仍是可前缀缓存的 GPU cache group；当 host 前缀长于设备上的 indexer 前缀时，只补齐缺失的 indexer 后缀，拿不到则各组回落到共同前缀；Top-K 解析留在注意力调用内，可被图捕获；纯 decode 批次（含 MTP 验证）为共享 indexer 的层预取历史 KV。SGLang 文档：HiSparse 只在 PD 分离的 decode 实例启用，prefill 实例经 RDMA 把 KV 直接写进 decode 实例的 host 池；对 V4 只有 C4 KV 走 direct-to-host，c4_indexer 与 C128 KV 仍是设备到设备传输。两页都没有吞吐数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。两个引擎都把"全量 KV 放 host、GPU 留热页"做成了实验特性。vLLM-Ascend 有 HiSparse 后端与卸载支持的提交记录（#20926、#22062，页面未打开）；对 V4.1 要先解决 indexer K 与压缩 KV 的分层放置，再谈移植。
- **DeepSeek 栈组件**：无

##### EN21. [SGLang 对 DeepSeek-V3.2（DSA / NSA）的支持：Day-0 博客、PR #11061 与优化路线图 issue #11989](https://www.lmsys.org/blog/2025-09-29-deepseek-V32)

- **来源**：官方工程博客（LMSYS / SGLang，页面亲读）＋ SGLang PR #11061（merged，页面亲读）＋ SGLang issue #11989（页面亲读） · 2025-10-23
- **摘要**：Day-0 博客说明 SGLang 的 NSA 后端用 FlashMLA 与 FlashAttention-3 Sparse 两套 kernel；indexer 的 `key&key_scale` cache 要求 page size 64，而 token 级稀疏算子要求 page size 1，两套分页并存；NPU 路径当时为 `--attention-backend ascend --tp-size 16 --quantization w8a8_int8 --disable-radix-cache`。PR #11061（2025-10-06 合并）引入 `NSATokenToKVPool`（FP8 index key 与 scale buffer）与融合 Top-K，并含昇腾的 MLA 预处理适配。路线图列出：短上下文走 MHA（2K 以下跳过 logits 计算）、B200 上 `flashmla_decode` 优化不足、indexer 侧的小 kernel 开销（`quantize_k_cache_fast` 当前 3 个 kernel 共 6 µs）、MTP 下让 `fp8_paged_mqa_logits` 直接用 nextn=2/4 等待办。三页均无端到端性能数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。是 vLLM 与 vLLM-Ascend 之外的第二份参考实现。短上下文走 MHA、indexer 小算子合并、MTP 下 indexer 批量打分这三项在昇腾上是否有对应优化未核实，可以作为 QLI 路径的对照清单。
- **DeepSeek 栈组件**：无

##### EN22. [FlashMLA README：V4.1 稀疏注意力 kernel 的接口、528 B / 288 B KV 格式与昇腾性能](https://github.com/deepseek-ai/FlashMLA)

- **来源**：官方仓库 README（News 至 2026-11-26；调研中重新抓取复核一次） · 2026-11-26
- **摘要**：2026-09-30 版起放弃 Hopper 与 V3 / V3.2 / V4.0 并更改 KV 格式：decode 只支持 FP8 与 FP4 KV，格式由 `k_cache` 的末维判定，即 528 B/token（512 个 e4m3，每 32 维一个 e8m0 scale，RoPE 维同样量化）或 288 B/token（512 个 e2m1，每 16 维一个 e4m3 scale，仅用于 `extra_k_cache`），每个 token 的数据紧跟自己的 scale。decode 接口带可选的 `extra_k_cache`、`extra_indices_in_kvcache` 与 `extra_topk_length`，一次 kernel 读两路 KV，无效索引置 −1。昇腾 950 上稀疏 prefill 与 decode 分别最高 410 与 360 TFlops（2026-09-30）；融合 norm、RoPE、attention、RoPE、cast 的算子在 B200 上为 1460 与 950 TFlops，在昇腾 950DT 上为 406 与 350 TFlops；2026-11-26 的 News 把昇腾稀疏 kernel 更新为 425 与 372 TFlops（README 的 Performance 一节未同步）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 量化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。这是 528 B / 288 B 布局与昇腾 kernel 性能的权威出处。vLLM-Ascend 的 A5 packed cache 用 BF16 存 scale（544 B / 320 B），与官方的逐 token 格式不同；走原生 FlashMLA 路径（RFC #24599）必须对齐该布局，且该路径目前只支持 TP=PP=PCP=DCP=1。
- **DeepSeek 栈组件**：无

##### EN23. [DeepSelect README 与算法说明：DSA 的 Top-K kernel（阈值过滤加 radix-select）](https://github.com/deepseek-ai/DeepSelect)

- **来源**：官方仓库 README 与仓库内技术说明（README News 至 2026-11-26 的 v1.1.0；以 GitHub 仓库页为准，raw README 为旧缓存） · 2026-11-26
- **摘要**：DeepSeek 官方的 Top-K 与 sampler 算子库，支持 CUDA 与昇腾，相对 `torch.topk` 为 2 到 20 倍；indexer 场景 k 不超过 4096、主要针对 topk=512 优化，输入为 BF16。算法按随机块序扫描，用当前第 k 大值作阈值过滤，候选缓冲变大时用 radix-select 压缩；每个元素只读一次，额外空间为 O(k+B+B2)，k=512 时取 B=B2=1024。使用建议：除非需要按索引有序，否则关闭 `sorted_index`；不需要值时设 `return_value=False`（代码注释给出约快 10%）。昇腾侧 BF16 输入只支持 int32 索引、不按值排序；v1.1.0（2026-11-26）为昇腾增加 float32 TopK。性能以有效带宽度量，各 batch 下的具体倍数在图片中未能获取。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。这是 RFC #24571 第 6 步用 DeepSelect 替换 QLI 的依据。关闭 `sorted_index` 与不返回值两个选项会改变下游对索引顺序的假设，需要与 FlashMLA 的 `topk_length` 语义一起核对。
- **DeepSeek 栈组件**：无

##### EN24. [DeepGEMM README：lightning indexer 的打分算子（fp8_fp4_mqa_logits 及分页版）](https://github.com/deepseek-ai/DeepGEMM)

- **来源**：官方仓库 README（News 至 2026-11-26） · 2026-11-26
- **摘要**：indexer 打分已并入该库：2025-09-28 加入 lightning indexer 的打分 kernel（weighted ReLU MQA logits，PR #200），2026-04-16 加入 FP4 Indexer（PR #304），2026-09-10 加入 Sparse Indexer（PR #432），2026-09-30 DeepGEMM-Ascend 可用。kernel 分非分页（prefill）与分页（decode）两版；以 `fp8_fp4_mqa_logits` 为例，q 为数据与 scale 的二元组，SM100 接受 MXFP4 与 MXFP8 数据及打包的 UE8M0 scale，weights 形状为 [seq_len, num_heads]，打分是各头 ReLU(q·kv) 的加权求和，输出压缩到 [seq_len, max_seqlen_k]。README 对 indexer kernel 没有 TFlops 或带宽数字；平台要求 SM90 或 SM100。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。打分与 Top-K 的分工（DeepGEMM 出 logits、DeepSelect 选 Top-K）是上游的既定接口。Ascend 上 DeepGEMM-Ascend 是否含同一套 indexer kernel 未核实，目前昇腾走的是打分与选择一体的 QLI。
- **DeepSeek 栈组件**：无

##### EN25. [FlashInfer Release Highlights：HCA decode 后端、V4.1 双 cache 稀疏 MLA 与 indexer / Top-K kernel（v0.6.18 至 v0.7.6）](https://flashinfer.ai/releases)

- **来源**：官方发布说明页（v0.6.18 2026-08-29 至 v0.7.6 2026-11-26；页面亲读） · 2026-11-26
- **摘要**：FlashInfer（多后端的注意力 kernel 库，SGLang / vLLM / TensorRT-LLM 均有集成）逐步覆盖 DeepSeek V4 与 V4.1：v0.6.18 为 SM100 / SM103 增加 FP8 的 HCA decode 后端（读分页压缩 cache，支持滑窗行的环形旋转），并给出 `top_k_varlen`（Blackwell radix、以上一步索引热启动的 guess-verify-refine、CUTLASS 回退）；v0.7.1 起 V4.1 稀疏 MLA 以 primary FP8 cache 加可选的 FP4 或 FP8 extra cache 表达，各有页大小与 Top-K；v0.7.4 增加 SDSA indexer 与 prefill 的 Selective TopK，以及 SM120 上的 lightning indexer（打分加精确 Top-K，FP8 或 MXFP4）；v0.7.5 的 V4.1 decode 直接读 E4M3 滑窗与打包 FP4 压缩 cache 并支持 CUDA Graph 回放；v0.7.6 在 SM120 上把 query RoPE、注意力、逆 RoPE 与 FP8 输出量化融成一个 launch。页面没有 kernel 级性能数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。NVIDIA 专用，不能复用。价值在于"双 cache 加各自 Top-K"的抽象与 vLLM-Ascend 的 packed cache 到 `mixed_quant_sparse_flash_mla` 的路径同构，可用来交叉验证 V4.1 两路 KV 的语义。
- **DeepSeek 栈组件**：无

##### EN26. [vLLM-Ascend PR #18742：外部 FlashMLA decode 上 main（MRV2）](https://github.com/vllm-project/vllm-ascend/pull/18742)

- **来源**：vLLM-Ascend PR（页面未能打开；描述取自本机 squash 提交正文） · 2026-10-20
- **摘要**：把 v0.30.0 上已评审的昇腾版外部 FlashMLA（`flash_mla` 与 `flash_mla_metadata`）解码集成移植到 main：符合条件的 MRV2 MLA 解码走外部 FlashMLA，真实 prefill 仍在 FIA；cache 分配与 prolog 读写使用匹配的 token-fused KV 布局；普通 DCP 解码一次读取本 rank 的全量 KV，投机因果解码保留 history / current attention 与 exchange / combine；后端自己负责元数据刷新、捕获 buffer、请求顺序与解码图资格。提交自述没有做任何 NPU 执行、图回放、PD 端到端、GPQA 或性能验证，CPU 侧 684 passed。本机代码在 `vllm_ascend/attention/flashmla.py`（`FlashMLAImpl`、`QuantFlashMLAImpl`、`FlashMLAMetadataBuilder`）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。已合入但没有性能证据。它与 RFC #24599 的 V4.1 原生 FlashMLA 路线是并列的两条线，在 A5 上如何取舍未见文档说明，引用前需要核实。
- **DeepSeek 栈组件**：无

##### EN27. [vLLM-Ascend PR #17615：统一 MLA prolog 并衔接 DCP](https://github.com/vllm-project/vllm-ascend/pull/17615)

- **来源**：vLLM-Ascend PR（页面未能打开；描述取自本机 squash 提交正文） · 2026-10-04
- **摘要**：把 A3 与 A5 的 MLA 解码统一到 CANN `cann_ops_transformer.mla_prolog`（带或不带 RoPE），移除被取代的 AscendC K3 prolog；要求 CANN B080 以上。prolog 的当前 KV 输出接到因果 MLA 的 DCP 解码：prolog 写入每一当前行，DCP 的 split attention 消费它们，同时 rank 拥有的行 scatter 进分页历史 cache。量化方面，A2 与 A3 的 MLAPO 准入 `W8A8_DYNAMIC` INT8 方案（per-token INT8 激活乘 per-channel INT8 权重）。覆盖范围是 A3 INT8 与 A5 BF16 / MXFP8 投影、非 RoPE、非 NZ 的 BF16 KV cache；NZ cache 与 FA-quant 路径保留原回退。提交自述只有路由证据（profiling 记录 102 次 `MlaPrologV3` 与 102 次 history scatter），三个语义冒烟输出不正确，A3 B080 的运行时精度未验证。本机 `vllm_ascend/ascend_config.py` 有 `enable_mlapo`（默认 True）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 量化 / 通信
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。已合入。这是 V3 系 MLA 在昇腾上的预处理融合点，V4.1 的 `dsa_v41` 后端不经过它。合并时精度未验证这一点在升级 CANN 版本时需要重新确认。
- **DeepSeek 栈组件**：无

##### EN28. [vLLM-Ascend PR #17180：A5 上的 C8-MXFP（FP8 KV cache 加 E8M0 scale）](https://github.com/vllm-project/vllm-ascend/pull/17180)

- **来源**：vLLM-Ascend PR（页面未能打开；描述取自本机 squash 提交正文） · 2026-10-07
- **摘要**：在 Ascend A5 上用 QFA（Quant Flash Attention）的双算子接口实现 C8-MXFP：新增 `AscendC8MXFPAttentionBackend`，处理 PA_NZ 布局的 scatter、静态 V scale cache 填充与 ModelSlim 配置映射，并支持混合模型，即按 FP8 字节数正确计算 cache block 与 page 大小；新增 KV cache 类型 `K_DYNAMIC_V_STATIC_MXFP8_PER_CHANNEL`。提交正文没有性能数字；后续的 #18485（v2 worker 支持）与 #22750（面向稀疏注意力 MLA 的 HiF8 C8 KV cache，2026-11-25）见本机提交历史，页面未打开。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：量化 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。已合入。对 V4.1 的意义是它给出了 A5 上 FP8 KV 的格式基础，V4.1 的 544 B / 320 B packed cache 是同一方向上更激进的格式；该格式能否用于 DSA 稀疏路径，PR 正文没有说明。
- **DeepSeek 栈组件**：无

##### EN29. [SGLang 文档 Attention Backend：MLA 后端约束矩阵（含 Ascend MLA 一行）](https://docs.sglang.io/docs/advanced_features/attention_backend)

- **来源**：SGLang 官方文档（页面亲读；页面未标注日期） · 2026-12-10
- **摘要**：汇总各 MLA 后端的硬约束：FlashInfer MLA 页大小 1；FlashMLA 页 64；Cutlass MLA 页 128；TRTLLM MLA 页 32 或 64；CuteDSL MLA 页 32 或 64（仅 decode）；TokenSpeed MLA 仅 Blackwell 且要求 FP8 KV。矩阵中 "Ascend MLA (NPU)" 一行为页 128、不支持 FP8 与 FP4 KV、不支持 chunked prefix cache、不支持投机解码。自动选择规则：Hopper 默认 `fa3`，Blackwell 默认 `flashinfer`（DeepSeek V3 自动选 `trtllm_mla`），其他架构默认 `triton`。DSA 子后端按精度与架构分派：Hopper 上 BF16 的 prefill 默认 `flashmla_sparse`、decode 默认 `fa3`，FP8 用 `flashmla_kv`；Blackwell 上 BF16 的 decode 与 FP8 均默认 `trtllm`；AMD 默认 `tilelang`。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 量化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。属于跨引擎对照表，不是待迁移项。其中 Ascend MLA 一行反映的是 SGLang 在昇腾上稠密 MLA 的能力边界，矩阵未注明版本与验证日期，不能直接套到 vLLM-Ascend 上。
- **DeepSeek 栈组件**：无

##### EN30. [FlashMLA 技术说明：昇腾 950 上的稀疏注意力 forward kernel 设计](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive.md)

- **来源**：官方仓库内技术说明（对应 2026-09-30 的开源发布；另有中文版；调研中重新抓取复核一次） · 2026-09-30
- **摘要**：给出 V4.1 典型负载下昇腾 950 的 kernel 性能：prefill 410 TFlops（理论峰值的 95%）、decode 360 TFlops（83%）。设计要点：每个 AI Core 处理 64 个 query 头并采用 1C2V（1 个 Cube 核加 2 个 Vector 核）；按 Cube 每周期 4096 FMA、L2 带宽 5 TB/s、32 核、1.65 GHz 估算，头数不少于 64 才是 compute-bound，头数为 64 时算力与访存大致平衡；沿 Top-K 方向分块（B_TOPK 通常取 64 或 96）；稀疏读取用 `gather2`（burst_count=2，一次搬两个 token），KV 先进 UB 再由 SIMD VF 做 ND2NZ 转换；KV cache 改为每个 token 的数据与 scale 相邻，避免每个 token 两次 MTE2 拷贝；在线 softmax 采用 skip-scale（RESCALE_THRES 通常取 6）；指令缓存只有 32K、16K、8K，循环用 `VLOOP` 指令而不展开。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。这是昇腾稀疏注意力 kernel 最权威的一手设计说明，可以直接指导 vLLM-Ascend 自研或替换 `mixed_quant_sparse_flash_mla` 时的取舍（头数、UB 预算、数据布局）。文中"典型负载"的形状未公开，TP 切分后的约束也没有说明。
- **DeepSeek 栈组件**：无

##### EN31. [FlashInfer Release Highlights：MLA 的 FP8 KV、统一 planned wrapper、MTP 与 DCP、稀疏 MLA decode（v0.6.14 至 v0.7.6）](https://flashinfer.ai/releases)

- **来源**：官方发布说明页（v0.6.14 2026-07-02 至 v0.7.6 2026-11-26；页面亲读） · 2026-11-26
- **摘要**：Hopper SM90 上的原生 FP8 KV cache（去掉 SGLang 的逐层 cast，每层省一次 HBM 往返，且与 BF16 路径逐位一致）；稀疏 MLA 分页 kernel 扩展到 SM120 与 SM121 上的 DeepSeek-V4（d_qk=512）与 V3.2 / GLM-5.1（d_qk=576）形状族；Blackwell decode 支持 96 个全局 query 头、TP 本地头数低至 6、投机 query 长度到 8 以及上下文并行；v0.7.1 起以 `BatchMLAPagedAttentionWrapper` 统一 TRTLLM-GEN、XQA 与 CuTe DSL 后端的 plan 与 run，并提供 `trtllm_prefill_with_kv_cache_mla` 命名入口；v0.7.3 增加 SM107 上 FP8 absorbed-MLA 的 MTP decode 后端与从 NVFP4 latent cache 解码的实验性 CAKE 后端；v0.7.5 为 MLA decode 加上调用方持有的 LSE 输出与 DCP 的 KV 分片掩码（SM100 与 SM103）；DSA 方面有 Prims-TS 的 V3.2 与 V4.1 稀疏 MLA decode，以及 token-sparse 的 MQA decode（`sparse_top_k=K`，MTP 草稿 token 各自按 indexer 选择）。页面没有 MLA 相关的性能数字。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 通信
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。NVIDIA 专用，不能复用。对 vLLM-Ascend 的参考点是三类形状支持：TP 本地头数不整除、DCP 的 LSE 合并、MTP 多 token verify，这是 MLA 后端在昇腾上需要补齐的能力清单。
- **DeepSeek 栈组件**：无


## 6. 扩展召回池（一行摘要）

只给一行摘要，不立卡。"一句话"末尾括号里是核实方式：仅摘要的条目没有读全文，数字出自 arXiv 摘要；全文笔记的条目有精读笔记，但因与三个主题关系较弱或证据不足而不单独立卡。

### 6.1 Hybrid attention（57 行）

| ID | 标题 | 来源 | 一句话 | 演进 | 价值 | 迁移 |
|---|---|---|---|---|---|---|
| RP-H101 | [Morphing into Hybrid Attention Models](https://arxiv.org/abs/2606.30562) | 论文（arXiv 预印本） | 解决 Transformer 转成“全注意力+线性注意力”混合模型时哪些层保留全注意力的问题：FlashMorph 给每个全注意力层配一条线性注意力分支，冻结权重后在合成长上下文检索数据上联合优化逐层门控，按全注意力预算离散化后再做 logits 蒸馏与长上下文微调。需训练，摘要未给具体数字。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H102 | [On-Policy Morphing into Hybrid Attention Models](https://arxiv.org/abs/2611.24809) | 论文（arXiv 预印本） | 指出 FlashMorph 选层的两处 off-policy 失配（连续分支插值与教师强制隐状态不同于离散混合计算；冻结权重忽略后续恢复训练），改为端到端评估采样出的离散混合架构，并把选层分数与模型权重放在恢复目标下联合优化。Qwen3 0.6B–8B 上选层仅需 0.72–3.57 GPU 小时，RULER 均分比 FlashMorph 高 2.42。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H103 | [Post-Boundary Bridge: Must Local Attention Go Global Between Global Layers?](https://arxiv.org/abs/2606.02680) | 论文（arXiv 预印本） | 局部注意力与周期性全注意力并存的混合模型中，PBB 保留块内因果注意力并在块边界加直接连接，把长程通信留给全注意力层；205M–2.07B 的 dense 与 MoE 模型困惑度接近全注意力。配套解码实现 Flash-PBB 更新 KV cache 时不搬移保留项，相对 Flash-SWA 解码注意力核心吞吐 1.82×，局部 KV cache 只需一半。（仅摘要） | 架构 / 推理系统 | KV / 算子 | 高 |
| RP-H104 | [RATTENTION: Towards the Minimal Sliding Window Size in Local-Global Attention Models](https://arxiv.org/abs/2506.15545) | 论文（arXiv 预印本） | local-global 模型的滑窗大小是性能与效率的 Pareto 权衡；RATTENTION 在滑窗注意力旁并接一个线性注意力分支，专门承接窗外 token。3B 与 12B 预训练下窗口取 512 即与全注意力持平，靠专用 kernel（Pallas kernel 已开源）与更小窗口维持与现有方法相当的训练速度。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 算子 | 高 |
| RP-H105 | [Native Hybrid Attention for Efficient Sequence Modeling](https://arxiv.org/abs/2510.07019) | 论文（arXiv 预印本） | 把层内与层间混合统一为同一种层设计：线性 RNN 更新的 KV slot 保存长期上下文，滑窗 token 提供短期上下文，再对全部 K、V 做一次 softmax 注意力，层间行为只由滑窗大小控制。摘要称在召回类与常识推理任务上超过 Transformer 及混合基线，已预训练 LLM 可结构化改造，未给具体数字。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H106 | [Depth Hybrid Attention](https://arxiv.org/abs/2612.09634) | 论文（arXiv 预印本） | 混合注意力模型在做时间维注意力之前先沿深度维做跨层聚合；为避免异构层间表示失配，按注意力类型把层隔离进不同 depth bank 并各配一套深度路由。摘要称在多种混合架构与长短上下文基准上稳定增益，时间维存储与计算保持紧凑，未给具体数字。（仅摘要） | 架构 | KV | 高 |
| RP-H107 | [Switch Attention: Towards Dynamic and Fine-grained Hybrid Transformers](https://arxiv.org/abs/2603.26380) | 论文（arXiv 预印本） | 现有混合模型多为静态、启发式交错的层排布；Switch Attention 在每个 token、每一层动态路由到全注意力分支或滑窗分支，配自适应正则目标促使模型偏向效率，并用持续预训练把全注意力模型迁成混合模型。在 23 个基准（4K 与 32K 上下文）上验证，摘要未给具体分数。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H108 | [LoGo: Token-Level Dynamic Local-Global Attention](https://arxiv.org/abs/2608.29539) | 论文（arXiv 预印本） | local-global 混合模型通常按层或按头静态分配注意力范围；LoGo 让所有 token 先做局部注意力，由可学习门控只为需要长程信息的 token 触发全局注意力，阈值化预算控制器在无辅助损失下维持目标全局比例，并用 query-sparse Triton kernel 把减少的全局注意力计算变成实际加速。摘要未给具体数字。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 算子 | 高 |
| RP-H109 | [On-Demand Attention: Language Models Know When to Recall](https://arxiv.org/abs/2609.20734) | 论文（arXiv 预印本） | 全注意力解码每步都要读不断增长的历史；作者发现冻结模型做完局部计算后的解码状态已能预测全局注意力的收益，据此提出 On-Demand Attention：先局部解码，再由轻量 recall head 决定是否用全局注意力重算当前步。只训练 recall head，权重不变，保留完整历史 KV cache；vLLM 中实测可得解码加速，未给倍数。（仅摘要） | 架构 / 推理系统 | KV / 算子 | 中 |
| RP-H110 | [Blurry Window Attention](https://arxiv.org/abs/2606.09862) | 论文（arXiv 预印本） | 线性复杂度模型（SSM、线性注意力、ABC）在检索类任务上落后于 Transformer；Blurry Window Attention 存储一个频域窗口，用 Dirichlet 核插值重建模糊的 KV 历史，可视为 SWA 的推广、Gated Slot Attention 的特例。MQAR 合成任务上状态效率是 SWA 的 8 倍。（仅摘要） | 架构 | KV | 高 |
| RP-H111 | [Sliding Window Recurrences for Sequence Models](https://arxiv.org/abs/2512.13921) | 论文（arXiv 预印本） | 多混合（multi-hybrid）模型中线性循环的递推格式不贴合 GPU 存储层次；作者给出线性循环的层级分解框架，把递推截断到天然锯齿状的硬件对齐窗口以减少跨 warp 通信，得到 Sliding Window Recurrences 与可替换滑窗注意力或线性循环的 Phalanx 层。1B 多混合模型在 4K–32K 上下文比优化后的 Transformer 快 10%–40%，困惑度持平。（仅摘要） | 架构 / 推理系统 | 算子 | 高 |
| RP-H112 | [HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving](https://arxiv.org/abs/2607.01299) | 论文（arXiv 预印本） | 位置无关缓存（PIC）逐 token 的 KV 复用原语套不到混合注意力模型逐请求的循环状态上；HYPIC 为线性注意力层缓存每段的 cumulative transition 算子，实现近似的常数时间状态组合，全注意力层靠小段 seam window 重算修复跨段注意力，并做段级并行。四个混合模型、五类负载上 TTFT 平均降 3.25×、QPS 升 1.66×（对 Prefix Cache），与全量重算差 1.71 个点。（仅摘要） | 推理系统 | KV / 服务化 / 调度 | 中 |
| RP-H113 | [Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs](https://arxiv.org/abs/2609.33477) | 论文（arXiv 预印本） | 混合 LLM 的线性注意力循环状态无法回退到任意前缀边界，现有系统只能按检查点复用前缀；SuffixReplay 不落检查点，利用衰减与门控“让线性状态忘掉远处”，只回放留作 anchor 的近期隐状态后缀来近似边界处的状态。接入 SGLang 后分支型负载 TTFT 中位数降 15%–70%，工作集超出 HBM 时吞吐为 SGLang 的 2.3–4.3×。（仅摘要） | 推理系统 | KV / 服务化 | 中 |
| RP-H114 | [CrossReplay: Prefix Caching Across Hybrid Language Models](https://arxiv.org/abs/2612.10955) | 论文（arXiv 预印本） | 多智能体工作流里跨模型传递内部状态可省去接收方的重复 prefill，但混合模型在中间前缀边界没有循环状态；CrossReplay 在匹配的前缀边界按需重建循环 cache，分 Source Replay（源模型上回放 anchor 后映射状态）与 Target Replay（anchor 映射进目标模型隐空间后回放）。Qwen3.5 4B↔9B 上相对目标模型全量 prefill 的中位效用为 98.8%–99.8% 与 94.5%，64K 前缀 cache-ready 延迟加速 91–98× 与 68–73×。（仅摘要） | 推理系统 | KV / 服务化 | 中 |
| RP-H115 | [Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving](https://arxiv.org/abs/2612.07603) | 论文（arXiv 预印本） | 混合模型服务中循环状态稀缺：每请求预留多个全精度状态槽压低并发，压缩运行态最多损失 11 个点推理精度。StateTier 运行态保持单个 fp32，静止副本按需分配 int8 检查点，并与 KV cache 共用弹性内存池；两个架构家族的生产混合模型上保持 fp32 精度，吞吐最高为 SGLang 最优精确配置的 2.2×，免校准数据。（仅摘要） | 推理系统 | 量化 / KV / 服务化 | 中 |
| RP-H116 | [SparseX: Efficient Segment-Level KV Cache Sharing for Interleaved LLM Serving](https://arxiv.org/abs/2606.01751) | 论文（arXiv 预印本） | 实际服务中重复内容常是非前缀、跨请求、跨轮次的片段，Prefix Cache 难以复用；SparseX 以连续 token 段为复用单元，用复用负载中自然产生的 Sparse-Q 索引估计需校正的 key token，在单次前向内做 Sparse-KV 重算，并按层阈值切换“full+sparse”注意力模式。基于 vLLM 实现，模型无关、training-free、兼容 Prefix Cache，摘要未给具体数字。（仅摘要） | 推理系统 | KV / 算子 / 服务化 | 中 |
| RP-H117 | [Reconstructing KV Caches with Cross-layer Fusion For Enhanced Transformers](https://arxiv.org/abs/2512.03870) | 论文（arXiv 预印本） | 跨层 KV 共享（YOCO、CLA）通常不如 GQA 等层内方法；作者分析发现上层 value 主要来自底层、key 同时取自底层与中层，据此提出 FusedKV：上层 KV cache 由底层与中层最有信息的 KV 做可学习融合，且直接作用于 post-RoPE 的 key。332M–4B 模型上 cache 内存减半，验证困惑度低于标准 Transformer decoder。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H118 | [DepthGraft: Structural Regularization through Hierarchical Cross-Layer KV Reconstruction](https://arxiv.org/abs/2611.03142) | 论文（arXiv 预印本） | Pre-LN 加深时信息沿深度被稀释；DepthGraft 把跨层 KV 共享当作一种结构正则，提出分层 KV 共享架构：深层 KV 由步长对齐的“浅层–中层”来源对重建，从而分散非局部梯度流。0.5B–16B 的 dense 与 MoE 模型上在 GQA 与 MLA 下均有下游提升，KV cache 约减三分之一；16B MoE 上 MMLU-Pro 绝对提升 7.0%。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H119 | [Stochastic KV Routing: Enabling Adaptive Depth-Wise Cache Sharing](https://arxiv.org/abs/2604.22782) | 论文（arXiv 预印本） | KV cache 压缩多沿时间轴做，作者改沿深度轴：训练时每层随机选择注意自己的 KV 或前一层的 KV（random cross-layer attention），使模型对各种深度向缓存共享策略保持鲁棒，部署时可按硬件约束丢弃部分层的 cache。在预训练或微调阶段施加即可，摘要称显著减少 cache 内存且常保持或提升性能，未给具体数字。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H120 | [KVPath: Connecting Key-Value Representations Across Transformer Layers](https://arxiv.org/abs/2611.16072) | 论文（arXiv 预印本） | 相邻层的 KV 表示高度相关，可视为增量变化；KVPath 在第一层建立全维 base KV，后续各层只生成低维 delta KV 去更新前一层的 KV，无需每层存完整 KV，分 Residual（残差加）与 Rolling（滚动更新特征维）两种变体。参数量相同时 GQA 的 KV cache 存储最多减 68%，MLA 减 55%。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H121 | [KV-Pipe: On the Relation Between KV Sharing and Pipeline Parallel Efficiency in LLMs](https://arxiv.org/abs/2608.15943) | 论文（arXiv 预印本） | 流水线并行训练受 stage 不均衡与 pipeline bubble 限制；KV-Pipe 从尾部 stage 起按 tail-first 顺序把选定注意力层改为跨层 KV 共享，把 KV 复用当作流水线均衡的调节手段，离线执行，只需流水划分与逐层 FLOPs 估计。训练 MFU 最多提高 9.2%、迭代时间最多降 9.8%，并附带 KV cache 减少与解码吞吐提升的推理侧收益。（仅摘要） | 训练 / 推理系统 / 架构 | 调度 / KV | 不适用 |
| RP-H122 | [CacheWeave: Learning to Recompute for Efficient Position-Independent KV Caching](https://arxiv.org/abs/2611.01735) | 论文（arXiv 预印本） | 位置无关缓存（PIC）独立编码会丢失跨 chunk 交互，PIC 训练或规则重算都不能稳定恢复全量 prefill 精度；CacheWeave 先让 backbone 适配 PIC 后冻结，再在其 oracle 指导下训练模型原生的 block 选择器（用缓存 chunk 特征与问题隐状态，不取 backbone 注意力分数），运行时 CacheWeave-Serve 把选择与重算留在 GPU。5% 重算预算下比 CacheBlend、ProphetKV 平均高 7.2 与 3.5 个点，32-token block 下单请求 TTFT 相对全量 prefill 最多降 16.1×。（仅摘要） | 训练 / 推理系统 | KV / 服务化 / 算子 | 中 |
| RP-H123 | [SiblingAttention: Efficient Prefill-Decode Attention Parallelism via Tensor-Vector Specialization](https://arxiv.org/abs/2612.05716) | 论文（arXiv 预印本） | POD-Attention 在同一 SM 内并发执行 prefill 与 decode 注意力，但两者争抢 Tensor Core 会串行化，CUDA Core 又闲置；SiblingAttention 让持久 CTA 内的 warpgroup 分工，prefill 主要走张量单元、decode 走向量单元，并做片上存储的非对称分配与自适应 work-tile 调度。Hopper 上 prefill-decode 注意力相对 POD-Attention 平均最高加速 2.07×，接入 vLLM 后服务吞吐最高升 15.4%、P95 TTFT 最多降 27.7%。（仅摘要） | 推理系统 | 算子 / 调度 | 中 |
| RP-H124 | [Understanding the Energy Scaling of Large Language Model Inference Across Context Lengths and Attention Architectures](https://arxiv.org/abs/2608.25096) | 论文（arXiv 预印本） | 用 NVIDIA 硬件计数器测量 MHA、GQA、GQA+SWA 三类架构的开源模型（四个模型）解码能耗随上下文长度、batch 与负载的变化：注意力机制决定能耗随上下文增长的斜率，MHA 明显最陡，GQA+SWA 几乎恒定；模型规模决定绝对能耗，batching 最多把每 token 能耗与请求延迟降 87%。纯实测研究。（仅摘要） | 架构 | 无 | 不适用 |
| RP-H125 | [Distilling to Hybrid Attention Models via KL-Guided Layer Selection](https://arxiv.org/abs/2512.20569) | 论文（arXiv 预印本） | 把预训练 Transformer 蒸馏成 softmax 与线性注意力交错的混合模型时，关键是选哪些层转成线性注意力；用少量通用文本训练得到的层重要性分数选层，再套用 RADLADS 流程（权重迁移、隐状态对齐、KL 匹配、少量微调）蒸馏。称优于按固定比例均匀交错及依赖专用诊断集的方法，摘要未给具体数字。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H126 | [Shared Global KV with Layer-Specific Local History](https://arxiv.org/abs/2609.28006) | 论文（arXiv 预印本） | 跨层共享全局 KV 省存储但降低各层表示多样性，研究局部记忆除当前 token 外是否还应保留历史内容：126M 参数、2K 上下文的八种子实验中，带局部历史的 held-out 测试困惑度低约 1.4%，并给出减少上层构造工作且保持完整 cache 的充分后缀调度。外部书籍上的历史效应仍不确定，下游结果因任务而异。（仅摘要） | 架构 | KV | 高 |
| RP-H127 | [KV Packet: Recomputation-Free Context-Independent KV Caching for LLMs](https://arxiv.org/abs/2604.13226) | 论文（arXiv 预印本） | 标准 KV cache 依赖上下文，换上下文复用需重算，CacheBlend、EPIC、SAM-KV 等选择性重算仍有额外 FLOPs 与 TTFT 开销；KV Packet 把缓存文档当作不可变“packet”，外包轻量可训练 soft-token adapter，用自监督蒸馏弥合上下文断裂，做到免重算。Llama-3.1 与 Qwen2.5 上 FLOPs 近零、TTFT 更低，F1 与全量重算基线相当（未给具体数值）。（仅摘要） | 训练 / 推理系统 | KV / 服务化 | 中 |
| RP-H128 | [Nebula: Distributed Position-Independent Caching for LLM Serving](https://arxiv.org/abs/2611.09474) | 论文（arXiv 预印本） | 分布式缓存系统只做前缀缓存（PC），PIC 方法缺少集群级资源管理；Nebula 把 PIC 段当作一等公民，用乐观记账加事件驱动更新维护集群视图，用集群级 ghost-hit 反馈在 PC 与 PIC 间调配共享缓存容量，并以统一 prefill 完成时间模型指导弹性并行与亲和放置。四个模型、四类 RAG 与 agentic 负载 TTFT 中位数相对最强基线平均降 61.4%。（仅摘要） | 推理系统 | KV / 调度 / 服务化 | 中 |
| RP-H129 | [Rearchitecting the KV Cache for On-CPU LLM Serving](https://arxiv.org/abs/2612.12029) | 论文（arXiv 预印本） | CPU 读缓存 KV 的速率远低于 GPU：命中请求因注意力 kernel 反复读前缀而昂贵，量化格式又因每次读取都要类型转换而不一定更快；TileKV 让同一命中请求的注意力计算共享每次前缀读取，以 INT8 存缓存 KV 供矩阵引擎直接相乘，并按预测的读 KV 时间组步以守住 TPOT SLO。在带 Intel AMX 的 CPU 上接入 vLLM，goodput 相对 vLLM 最多提升 48.3×。（仅摘要） | 推理系统 | KV / 量化 / 算子 | 中 |
| RP-H130 | [AllMem: A Memory-centric Recipe for Efficient Long-context Modeling](https://arxiv.org/abs/2602.13680) | 论文（arXiv 预印本） | 全注意力的计算与显存开销制约长序列任务；AllMem 把滑窗注意力（SWA）与非线性 test-time training（TTT）记忆网络结合，用参数化记忆缓解长上下文中的噪声与遗忘，并用 Memory-Efficient Fine-Tuning 把现成预训练 LLM 的标准注意力层替换为记忆增强的滑窗层。4k 窗口模型在 37k LongBench 上仅比全注意力低 0.83，128k InfiniteBench 上 8k 窗口变体超过全注意力。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H131 | [Self-Pruned Key-Value Attention: Learning When to Write by Predicting Future Utility](https://arxiv.org/abs/2605.14037) | 论文（arXiv 预印本） | KV cache 的显存与带宽制约长序列生成；SP-KV 用轻量 utility predictor 给每个 KV 对打分，近期 KV 留在局部窗口，较旧的只有预测效用超过阈值才写入 cache 并参与全局注意力，LLM 与 predictor 仅用下一 token 预测损失端到端联合训练、可从预训练 checkpoint 适配。按输入动态稀疏，KV cache 通常缩小 3–10 倍，验证损失与下游任务基本不变。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H132 | [HyLRA: Hybrid Layer Reuse Attention for Efficient Long-Context Inference](https://arxiv.org/abs/2602.00777) | 论文（arXiv 预印本） | 稀疏注意力多依赖固定模式或激进剪枝；HyLRA 先做逐层稀疏性剖析，发现部分层必须保留全注意力（intra-layer sensitivity）、相邻层的关键 token 高度重合（inter-layer similarity），用离线动态规划得到逐层策略：敏感层保留全注意力，其余层直接复用前一层的 top-k 索引。推理吞吐提升 6%–46%，精度下降小于 1%。（仅摘要） | 推理系统 | KV / 算子 | 中 |
| RP-H133 | [Universal YOCO for Efficient Depth Scaling](https://arxiv.org/abs/2604.01220) | 论文（arXiv 预印本） | 常规循环（looping）策略计算开销高，且 KV cache 随模型深度膨胀；Universal YOCO 把 YOCO 的 decoder-decoder 结构与递归计算结合，让 Universal Self-Decoder 通过参数共享做多次迭代，并把迭代限制在浅层的高效注意力层中，兼得 YOCO 的常数级全局 KV cache、线性 prefill 与递归带来的表示深度。摘要只给定性结论，未给具体数字。（仅摘要） | 架构 | KV | 高 |
| RP-H134 | [YOCO++: Enhancing YOCO with KV Residual Connections for Efficient LLM Inference](https://arxiv.org/abs/2604.13556) | 论文（arXiv 预印本） | YOCO 让上半层共享中间层 KV，但跨层 KV 压缩方法通常有明显性能损失；YOCO++ 在下半各层 KV 与底层 KV 之间加入加权残差连接以增大模型容量，训练与推理效率不变。在 50% KV cache 压缩率下的跨层 KV 压缩方法中取得最好成绩，并超过标准 Transformer。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H135 | [Mechanics of Long-Context Hybrid Models Part 1.1: From Hybrid Attention to Hybrid Position](https://arxiv.org/abs/2610.10114) | 论文（arXiv 预印本） | 解释全注意力与 SWA 或门控线性注意力（GLA、GDN）的混合模型为何有效：观察到上下文扩展的“跷跷板效应”——线性注意力混合更受益于长上下文持续预训练，SWA 混合在长度外推上更好，源于两种机制的位置归纳偏置不同。据此提出 Sliding-Window Linear Attention，实现 16× 的 training-free 长度外推，64k 上下文 NIAH-SK1 保持 100% 准确率。（仅摘要） | 架构 / 训练 | 算子 | 中 |
| RP-H136 | [Rethinking the Role of Efficient Attention in Hybrid Architectures](https://arxiv.org/abs/2606.15378) | 论文（arXiv 预印本） | 混合架构中，高效注意力主要影响长上下文能力出现快慢，充分训练后各混合架构性能相近；长程检索靠全注意力，高效注意力只塑造优化轨迹，更大 SWA 窗口反而推迟全注意力层检索头形成（Large-Window Laziness）。只给小窗口 SWA 混合模型的全注意力层加 NoPE，长上下文明显改善、短上下文几乎无损。（仅摘要） | 架构 / 训练 | 无 | 不适用 |
| RP-H137 | [FlashLoop: Fast and Memory-Efficient Looped Transformers via Lazy Updates](https://arxiv.org/abs/2609.29812) | 论文（arXiv 预印本） | Looped Transformer 每多一次循环就多一遍前向和一组 KV cache；FlashLoop 是 training-free 推理框架，利用跨循环冗余做 token 稀疏更新、稀疏注意力与 KV 残差量化，精度无损，端到端最高加速 1.64×，KV cache 显存最多降 6×。对象是共享层循环的 Looped Transformer，摘要未提具体模型与硬件。（仅摘要） | 推理系统 | KV / 量化 / 算子 | 不适用 |
| RP-H138 | [Thinking Outside the Box: Retention and Transmission of Information in Sliding-Window KV Inference](https://arxiv.org/abs/2609.34049) | 论文（arXiv 预印本） | 研究仅保留固定大小滑窗 KV cache 的增量推理（无需训练即可用于预训练因果 Transformer）中，窗外信息能否经滚动 cache 潜伏并传给后续状态：在 Qwen、Llama、Mistral、Muse Glimmer 五个开源模型上，保留已算状态比重算最终窗口更利于检索；Muse Glimmer 与 Mistral 7B 在源 token 离开 cache 后仍能恢复信息，二者架构均带滑窗注意力。（仅摘要） | 推理系统 | KV | 不适用 |
| RP-H139 | [Olmo Hybrid: From Theory to Practice and Back](https://arxiv.org/abs/2604.03444) | 论文（arXiv 预印本） | 混合模型（注意力与循环层交错）相对纯 Transformer 的优势是否值得放大规模尚无共识；作者从理论上论证混合模型能表达代码执行等超出 Transformer 与线性 RNN 各自能力的任务，并训练 Olmo Hybrid——把 Olmo 3 7B 的滑窗层换成 Gated DeltaNet 层的 7B 模型。结果表明其在预训练与 mid-training 评测上超过 Olmo 3，scaling 效率显著更高。（仅摘要） | 架构 / 训练 | KV | 不适用 |
| RP-H140 | [LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2611.24301) | 论文（arXiv 预印本） | 面向 Looped Transformer 的 wave 式自投机解码（WFD、LoopSpec）只在固定循环起草，且每步批量加载最多 R× 的 KV cache；LoopCache 依据预测切换与输出置信度的关系在所有中间循环动态更新草稿，并用循环轮转的 loop KV cache 把每步 KV 流量限制在单个循环，另为少数循环敏感的浅层保留独立 KV cache。相对 WFD 与 LoopSpec 平均加速 10.25× 与 14.56×。（仅摘要） | 推理系统 | KV / 调度 | 不适用 |
| RP-H141 | [ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals](https://arxiv.org/abs/2610.10381) | 论文（arXiv 预印本） | Looped Transformer 的 KV cache 随循环数增长；ResidualQuant 以最后一次循环的 KV 为基准，其余循环只存低精度残差，配合最小二乘缩放、旋转与逐循环混合精度量化到 INT2。理论 KV 存储减少 80.7%，同内存预算下比基于旋转的 KV 量化基线精度最高高 13.0%；RTX 5090 上固定 batch 解码吞吐最高 2.73×，峰值吞吐最高 4.15×。（仅摘要） | 推理系统 | 量化 / KV | 不适用 |
| RP-H142 | [Component-Aware Self-Speculative Decoding in Hybrid Language Models](https://arxiv.org/abs/2605.01106) | 论文（arXiv 预印本） | 自投机解码此前只研究同构 Transformer；作者利用混合模型的内部异构性，把 SSM/线性注意力子图当作零成本的内部草稿。并行式混合（Falcon-H1，Mamba-2 与注意力并联）在贪心解码、草稿长度 k=2 时接受率 α=0.68，串联式（Qwen3.5）仅 0.038，相差 18 倍；串联式混合上通用 LayerSkip 的接受率比该策略高 12 倍。（仅摘要） | 架构 / 推理系统 | 调度 / 算子 | 中 |
| RP-H143 | [KVBuffer: IO-aware Serving for Linear Attention](https://arxiv.org/abs/2605.19049) | 论文（arXiv 预印本） | 线性注意力逐 token 循环更新的状态远大于单 token 的 K、V，访存开销高；KVBuffer 缓存近期 K、V：解码改分块计算，推迟并批量更新状态，投机解码可并行验证草稿、不存临时状态，短上下文直接用缓冲 K、V 算注意力，不建状态。SGLang 中面向 Qwen3-Next 实现，解码延迟最多降 45.17%，验证 4 个草稿 token 时最大并发请求数升 5 倍。（仅摘要） | 推理系统 | KV / 算子 / 服务化 | 中 |
| RP-H201 | [Native Dual Pools or Shared Paging? Memory Organization for Concurrent Hybrid LLM Serving](https://arxiv.org/abs/2610.15755) | 论文（arXiv 预印本） | 混合 attention-SSM 服务的内存组织：在改造的 vLLM 中比较共享页基线、循环状态分页、卷积槽打包与原生双池四种方案。共享前缀负载下逐级改进提升吞吐，双池优劣随内存预算与负载而变，状态续用的正确性尚未解决。（仅摘要） | 推理系统 | KV / 调度 / 服务化 | 中 |
| RP-H202 | [Towards Looped Models Done Right, Part II: Rethinking at Fixed Points](https://arxiv.org/abs/2610.06833) | 论文（arXiv 预印本） | 循环语言模型每轮迭代都推高成本；利用状态趋近不动点实现截断反传、解码端 KV 共享与快 2 倍的 RL 更新。100M–1.6B 困惑度逐规模下降，1.6B 时 KV 缓存缩至 1/3 仍持平。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-H203 | [Hybrid Latent Attention for Looped Language Models](https://arxiv.org/abs/2610.07940) | 论文（arXiv 预印本） | 循环语言模型的 KV 缓存随循环次数成倍增长；HLA 对最近 W 个 token 保留精确 KV，更早的存成各循环直接读取的 latent。Ouro（T=4，1.4B/2.6B）上缓存缩小 10.7 倍，16K 解码吞吐最高 7.4 倍，精度保留 97% 以上。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 算子 | 高 |
| RP-H204 | [Runtime Observability for Heterogeneous Attention Memory](https://arxiv.org/abs/2608.05863) | 论文（arXiv 预印本） | 为 latent 缓存、稀疏选择器、循环状态等四类注意力内存提出运行时可观测性契约，组成请求级风险账本，结论由机器判为认证、部分认证或经验。在 DeepSeek-V4 栈的 packed 压缩 KV 原型上定位一处静默损坏。（仅摘要） | 推理系统 | 服务化 / KV | 中 |
| RP-H205 | [You Need an Encoder for Native Position-Independent Caching](https://arxiv.org/abs/2602.01519) | 论文（arXiv 预印本） | LLM 的 KV 缓存基于前缀，检索到的上下文无法任意复用；给 decoder-only 模型重新引入 encoder 并训练以支持位置无关缓存，配套 COMB 缓存系统。TTFT 降低 51%–94%、吞吐 3 倍，并在 DeepSeek-V2-Lite-Chat 上验证。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 服务化 | 高 |
| RP-H206 | [Efficient Context Scaling with LongCat ZigZag Attention](https://arxiv.org/abs/2512.23966) | 论文（arXiv 预印本） | LongCat ZigZag Attention 以有限算力把现有全注意力模型改造成稀疏模型，在 mid-training 阶段用于 LongCat-Flash，得到可处理最高 100 万 token 的 LongCat-Flash-Exp；摘要未给具体倍数。（仅摘要） | 架构 / 训练 | KV / 算子 | 高 |
| RP-H207 | [Ling and Ring 2.6 Technical Report: Efficient and Instant Agentic Intelligence at Trillion-Parameter Scale](https://arxiv.org/abs/2606.15079) | 论文（arXiv 预印本） | 万亿参数模型技术报告：由 Ling-2.0 基座经架构迁移预训练升级，架构上采用 Lightning Attention 与 MLA 结合的混合线性注意力，并与推理系统协同设计。摘要未给注意力效率数字，检查点全部开源。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 服务化 | 低 |
| RP-H208 | [Attention Editing: A Versatile Framework for Cross-Architecture Attention Conversion](https://arxiv.org/abs/2604.05688) | 论文（arXiv 预印本） | 把已训练 LLM 的注意力替换为可学习目标模块（MLA 或门控混合滑窗 GateSWA），用渐进式蒸馏训练，无需重新预训练；应用于 Qwen3-8B 与 Qwen3-30B-A3B，精度保持且有实质效率收益，实验在昇腾 910B 集群完成。（仅摘要） | 架构 / 训练 | 无 | 高 |
| RP-H209 | [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692) | 论文（arXiv 预印本） | 提出 Kimi Delta Attention（门控更细的线性注意力）并与 MLA 逐层混合，预训练 3B 激活/48B 总参数模型。相同配方下全面超过纯 MLA，KV 缓存最多减少 75%，100 万上下文解码吞吐最高 6 倍；开源 kernel 与 vLLM 实现。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 算子 | 低 |
| RP-H901 | [GLIDE: Guided Layerwise Hybrid Attention for Efficient LLM Inference](https://arxiv.org/abs/2607.24788) | 论文（arXiv 预印本） | GLIDE 按层间线性化敏感度把稠密模型改成"滑窗 softmax 加线性循环"的混合（浅层全 softmax、中层部分线性、深层全线性），需 LoRA 微调；Llama-3-8B 上每 token 的 KV 读取量明显下降。论文内部数字不自洽（如"最高 62×"与同表 43 MB/token 并存），未给代码，不建议采信其倍数（全文笔记） | 架构 / 训练 | KV | 不适用 |
| RP-H902 | [ConSA: Controllable Sparsity in Hybrid Attention via Learnable Allocation](https://arxiv.org/abs/2606.18056) | 论文（arXiv 预印本） | ConSA 给每层或每个 KV 头一个可学习的全/滑窗二值掩码，用 L0 正则加增广拉格朗日约束按目标稀疏度学习分配，学到"底层滑窗、全注意力集中在中层连续块"。只在 0.6B 与 1.7B 自训模型上验证，没有任何推理实测（全文笔记） | 架构 / 训练 | KV | 高 |
| RP-H903 | [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](https://arxiv.org/abs/2605.05219) | 论文（arXiv 预印本） | 在混合或循环模型的一条缓存前缀内，按重叠深度的分布用 O(NM) 的动态规划放置少量精确的循环状态检查点，命中后从最深的检查点重算尾部，输出与全量 prefill 一致。只在 RTX 2080 Super 上用一个 0.8B 模型的层组做了原型验证，收益只以图给出（全文笔记） | 推理系统 | KV / 调度 | 中 |
| RP-H905 | [Architectures and KV Replay for Depth-Recurrent Language Models](https://arxiv.org/abs/2611.19446) | 论文（arXiv 预印本） | 在循环与深度循环小模型（406M 参数、24 层乘 6 次迭代）上，把"解码时跨循环迭代复用 KV"的缓存路由放进训练：步长 3（KV 组由 6 降到 2）下训练并解码的困惑度 31.10，与逐迭代缓存的 31.20 相当，推理期才压缩则崩到 180.07。文中的 KV replay 指循环迭代之间复用 K/V，与 V4.1 的滑窗回放只是同名；需重训，自研训练栈未开源（全文笔记） | 架构 / 训练 | KV | 不适用 |
| RP-H909 | [SLAI T-Rex: Full-Parameter Post-training of the DeepSeek-V4 Family on Ascend SuperPOD](https://arxiv.org/abs/2607.20145) | 论文（arXiv 预印本） | 与注意力无关、但与"昇腾加 DeepSeek-V4"直接相关的训练侧报告：在昇腾 NPU SuperPOD 上对 DeepSeek-V4 家族做全参数后训练，从模型级并行、计算与通信编排、底层 kernel 三层优化；摘要称 MFU 34.22%，相对开源基线配方提高 2.93×（仅摘要） | 训练 | 无 | 不适用 |

### 6.2 Indexer Top-K（83 行）

| ID | 标题 | 来源 | 一句话 | 演进 | 价值 | 迁移 |
|---|---|---|---|---|---|---|
| RP-I101 | [SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](https://arxiv.org/abs/2606.19746) | 论文（arXiv 预印本） | 稀疏注意力模型解码时只有少量 KV 条目活跃，而基于 RDMA 的分离式内存池仍把整个前缀 KV cache 拉到本地；SAC 利用 CXL 低延迟、cache-line 粒度的 load/store 按需只取 top-k KV 条目。以 DeepSeek-V3.2 为对象、在 SGLang 中评估，相对 RDMA 基线吞吐 2.1×、TTFT 低 9.7×、TBT 低 1.8×。（仅摘要） | 推理系统 | 通信 / KV / 服务化 | 高 |
| RP-I102 | [Sparser Block-Sparse Attention via Token Permutation](https://arxiv.org/abs/2510.21270) | 论文（arXiv 预印本） | block-sparse 注意力的块级稀疏度受注意力分布制约，同一 query 块的重要 key token 可能散落在很多块里；PBS-Attn 利用注意力的置换性质重排 token 以提高块级稀疏度，配自研 permuted-FlashAttention kernel 加速长上下文 prefill。即插即用，端到端 prefill 最高加速 2.75×，精度接近全注意力基线。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I103 | [Block Sparse Flash Attention](https://arxiv.org/abs/2512.07011) | 论文（arXiv 预印本） | 在算分数前预测重要性的稀疏方法不够准；Block Sparse Flash Attention 先算精确 query-key 相似度，再按块最大分数与校准阈值比较选出 top-k value 块，跳过约 50% 被剪枝块的计算与访存。training-free，只需一次逐层逐头阈值校准，提供可替换 FlashAttention 的 CUDA kernel；Llama-3.1-8B 上 LongBench 端到端最高 1.13×（精度降 1.1%），NIAH 1.24×。（仅摘要） | 推理系统 | 算子 / KV | 中 |
| RP-I104 | [PADE: A Predictor-Free Sparse Attention Accelerator via Unified Execution and Stage Fusion](https://arxiv.org/abs/2512.14322) | 论文（arXiv 预印本） | 动态稀疏注意力通常要外挂稀疏预测器，硬件效率很低；PADE 是无预测器的算法-硬件协同设计，用 bit-serial 的 stage fusion 在逐 bit 计算中完成剪枝，配位级不确定区间过滤、双向乱序执行与交错分块，并做了定制加速器。22 个基准上相对 Nvidia H100 GPU 加速 7.43×、能效高 31.1×；相对 Sanger、DOTA、SOFA 省能 5.1×、4.3×、3.4×。（仅摘要） | 推理系统 | 算子 | 不适用 |
| RP-I105 | [AB-Sparse: Sparse Attention with Adaptive Block Size for Accurate and Efficient Long-Context Inference](https://arxiv.org/abs/2605.12110) | 论文（arXiv 预印本） | block-sparse 注意力对所有头用统一块大小，隐含假设各头行为同质；作者发现各头对块粒度的敏感度差异很大。AB-Sparse 是 training-free 的算法-系统协同框架：按头轻量自适应分配块大小，用无损块质心量化抵消额外访存，配可变块大小的 GPU kernel；相对现有 block-sparse 基线精度最高提升 5.43% 且吞吐不降。（仅摘要） | 推理系统 | 算子 / 量化 | 中 |
| RP-I106 | [LycheeDecode: Accelerating Long-Context LLM Inference via Hybrid-Head Sparse Decoding](https://arxiv.org/abs/2602.04541) | 论文（arXiv 预印本） | 跨层共享同一组关键 token 的做法忽视了注意力头的功能差异；LycheeDecode 用基于 HardKuma 的细粒度 hybrid-head 机制，把头分成少量动态挑出关键 token 的 retrieval head 与复用其结果的大多数 sparse head。Llama3、Qwen3 上在 LongBench、RULER、AIME24 等基准上质量接近乃至超过全注意力，128K 上下文最高加速 2.7×；摘要未说明是否需要训练。（仅摘要） | 架构 / 推理系统 | 算子 / KV | 中 |
| RP-I107 | [Token Sparse Attention: Efficient Long-Context Inference with Interleaved Token Selection](https://arxiv.org/abs/2602.03216) | 论文（arXiv 预印本） | 已有加速方法要么用结构化模式稀疏化注意力图，要么在某些层永久逐出 token，依赖不可逆的早期决策；Token Sparse Attention 在注意力计算时把每个头的 Q、K、V 压缩到缩减的 token 集、算完再解压回原序列，使 token 信息可在后续层被重新考虑。与 FlashAttention 等稠密实现兼容，128K 上下文注意力最高加速 3.23×，精度下降小于 1%。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I108 | [RRAttention: Dynamic Block Sparse Attention via Per-Head Round-Robin Shifts for Long-Context Inference](https://arxiv.org/abs/2602.05853) | 论文（arXiv 预印本） | 动态稀疏注意力常需预处理、缺乏全局评估或破坏 query 独立性；RRAttention 用逐头 round-robin 采样，在每个 stride 内轮转各头的 query 采样位置，在保持 query 独立性的同时以 stride 级聚合发现全局模式，复杂度从 O(L²) 降到 O(L²/S²)，并做自适应 Top-τ 选择。只算一半注意力块即恢复全注意力 99% 以上的性能，128K 上下文加速 2.4×（HELMET、Video-MME）。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I109 | [Kascade: A Practical Sparse Attention Method for Long-Context LLM Inference](https://arxiv.org/abs/2512.16391) | 论文（arXiv 预印本） | post-softmax 注意力天然稀疏，且高权重 key 在相邻层间稳定；Kascade 是 training-free 稀疏注意力：在少数 anchor 层算精确 Top-k 索引，中间的 reuse 层直接复用，anchor 层由动态规划按跨层相似度在开发集上选出，Top-k 选择与复用均按头进行并覆盖 prefill 与 decode。H100 上相对 FlashAttention-3，decode 注意力最高 4.1×、prefill 2.2×，LongBench、AIME-24 上接近稠密注意力精度。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I110 | [A Unified Sparse Attention via Multi-Granularity Compression](https://arxiv.org/abs/2512.14082) | 论文（arXiv 预印本） | 训练式稀疏注意力成本高、不能直接当加速插件，推理期方法又常在效率或通用性上妥协；UniSparse 提出 composite token（聚合多粒度上下文的紧凑表示），据此做多粒度压缩与块级选择动态构建稀疏注意力。精度与效率优于 MInference、XAttention、FlexPrefill 等方法，保持不低于 99% 的全注意力精度，注意力计算相对 FlashAttention 最高快 2.61×。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I111 | [Tessera: Composing Structured Sparse Attention with Calibrated Coverage for Long-Context Prefilling](https://arxiv.org/abs/2612.10092) | 论文（arXiv 预印本） | 动态稀疏注意力每头只配一种结构化模式，启发式预算不控制丢失的注意力质量；Tessera 把稀疏掩码表示为结构化原语（sink、局部带、竖线、对角线、key 块）按头、按 chunk 组合，用共享 probe 估计各原语的注意力覆盖，把掩码构造变成预算化覆盖问题，并以 conformal risk control 校准停止阈值。RULER 与 LongBench-64K 上为 85.8 与 44.3（最强稀疏基线 85.0、44.0），TTFT 加速 2.10×。（仅摘要） | 推理系统 | 算子 / 调度 | 中 |
| RP-I112 | [Attention in Constant Time: Vashista Sparse Attention for Long-Context Decoding with Exponential Guarantees](https://arxiv.org/abs/2602.13804) | 论文（arXiv 预印本） | 把注意力建模为 key 向量凸包上的投影并分析其熵正则松弛，给出 face-stability 定理：在 KKT 乘子认证的支持间隙 Δ 下，熵注意力集中在常数规模的活跃面上，非活跃 token 的质量按 exp(−Ω(Δ/ε)) 指数衰减。据此提出 Vashista Sparse Attention，以分页式上下文选择为每个 query 维护小候选集，可嵌入现有推理栈；摘要只给定性结果，无具体数字。（仅摘要） | 架构 / 推理系统 | 算子 | 中 |
| RP-I113 | [S2O: Early Stopping for Sparse Attention via Online Permutation](https://arxiv.org/abs/2602.22575) | 论文（arXiv 预印本） | 块粒度稀疏化有稀疏度上限；S2O 借鉴虚拟到物理地址映射，重排并分解 FlashAttention 的执行，使推理不必按原顺序连续加载，而按在线、索引引导的离散加载集中到少数高优先级块，并在块分数低于阈值时提前停止、跳过其余块。Llama-3.1-8B、128K 上下文下注意力加速 7.51×、端到端 3.81×，稀疏度相同时单算子 MSE 降为 1/3.82。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I114 | [Stochastic Sparse Attention for Memory-Bound Inference](https://arxiv.org/abs/2605.01910) | 论文（arXiv 预印本） | 长上下文解码受带宽限制，每生成一个 token 要读全部 n_k 个 KV 向量；Stochastic Additive No-mulT Attention（SANTA）从 post-softmax 分布采样 S≪n_k 个下标，只聚合这些 value 行，得到 post-softmax value 聚合的无偏估计，用分层与系统采样降方差，并把 value 阶段的乘加换成 gather-and-add。Llama-3.1-8B-Instruct、32k 上下文下在 RTX 6000 Ada 上注意力 kernel 相对 FlashInfer 与 FlashDecoding 最高 1.5×，端到端解码 1.25×。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I115 | [More Value per Key: Asymmetric Sparse Attention for Faster LLM Decoding](https://arxiv.org/abs/2610.04753) | 论文（arXiv 预印本） | 稀疏注意力只选高概率项后，概率与 value 的乘法已可忽略，瓶颈转到 query-key 一步；据此提出 Sparse Asymmetric Group-Query Attention（SAGA），解耦 key 与 value 的头数——减少 key 头、保留更多 value 头，并配简单的 approximate top-N（Atop-N）注意力。相对全注意力 GQA 基线，长上下文端到端解码加速超过 2×（模型不超过 1.5B）；另给出把预训练模型微调成 SAGA 的方法。（仅摘要） | 架构 / 训练 | 算子 / KV | 高 |
| RP-I116 | [Elastic Threshold Attention: Learned Contextual Sparsity for Long-Context Decoding](https://arxiv.org/abs/2609.20888) | 论文（arXiv 预印本） | 稀疏注意力常丢掉必要上下文；Elastic Threshold Attention 是端到端可训练架构，直接从 query 表示预测上下文相关的动态阈值，训练时用平移的 SiLU 门过滤注意力 logits，形成平滑近均匀的注意力底板并消除起始 token 的 attention sink，推理时即可近无损剪枝 KV cache。配 Triton 融合 kernel 以缓存的几何-概率界 O(1) 筛选 KV 块；1.45B 模型在 512K 上下文下端到端相对 FlashAttention-2 最高 2.15×。（仅摘要） | 架构 / 训练 / 推理系统 | 算子 / KV | 高 |
| RP-I117 | [Attend at the Right Resolution: Head-Adaptive Sparse Attention via Query-Key Interaction Structure](https://arxiv.org/abs/2611.09700) | 论文（arXiv 预印本） | training-free 稀疏注意力多靠运行时相关性估计，选择维度、粒度靠固定启发式；HASA 由各预训练头 query-key 算子的奇异谱得有效秩，构成逐头紧凑响应空间，再按 token 响应方向一致性合并相邻区域，选中区域用原始全维 KV 算精确注意力。捕获 88.1% 稠密注意力质量，较 UNIQUE 在 RULER、LongBench-Pro 上最高提升 3.47、2.57 分，较稠密注意力最高快 14.07×。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I118 | [Making Every Head Count: Sparse Attention Without the Speed-Performance Trade-off](https://arxiv.org/abs/2511.09596) | 论文（arXiv 预印本） | 多头注意力是 H 个头各自独立做 O(N²) 计算，存在大量冗余；SPAttention 提出 Principled Structural Sparsity，把总注意力负载切分成均衡、不重叠的距离带，每个头只负责一段，把 H 个独立的 O(N²) 计算变成一次协作的 O(N²) 计算，复杂度降低 H 倍，并以结构归纳偏置促使头间功能分工。摘要未给实验数字。（仅摘要） | 架构 / 训练 | 算子 / KV | 高 |
| RP-I119 | [Gated Sparse Attention: Combining Computational Efficiency with Training Stability for Long-Context Language Models](https://arxiv.org/abs/2601.15305) | 论文（arXiv 预印本） | 稀疏注意力降复杂度、门控注意力稳训练（缓解 attention sink）；Gated Sparse Attention 把二者结合：门控 lightning indexer（sigmoid 激活）给出有界、可解释的选择分数，自适应稀疏控制器按局部不确定性调节参与注意力的 token 数，并在 value 与输出阶段双重门控。1.7B 模型、400B token 训练下效率与纯稀疏基线相当（128K 上下文加速 12–16×），困惑度从 6.03 降到 5.70，RULER 128K 分数接近翻倍，loss spike 减少 98%。（仅摘要） | 架构 / 训练 | 算子 / KV | 高 |
| RP-I120 | [SPLA: Block Sparse Plus Linear Attention for Long Context Modeling](https://arxiv.org/abs/2601.22379) | 论文（arXiv 预印本） | block-sparse 注意力选择保真度低，且完全丢弃未选块造成累积上下文损失；SPLA 以二阶 Taylor 展开度量选块算精确注意力，其余“长尾”经残差线性注意力（RLA）压成紧凑循环状态，按“全局线性注意力减已选部分”计算，推理不读未选块。持续预训练下 RULER 等长上下文基准超过稠密注意力模型，未给数字。（仅摘要） | 架构 / 训练 / 推理系统 | 算子 / KV | 高 |
| RP-I121 | [MiniCPM-SALA: Hybridizing Sparse and Linear Attention for Efficient Long-Context Modeling](https://arxiv.org/abs/2602.11761) | 论文（arXiv 预印本） | 稀疏与线性注意力各有内存与性能取舍；MiniCPM-SALA 是 9B 参数混合架构，把 InfLLM-V2 的稀疏注意力与 Lightning Attention 的线性注意力按层选择算法以 1:3 集成，并采用混合位置编码 HyPE；用持续训练把预训练 Transformer 改造成混合模型，训练成本比从头训练约省 75%。单张 A6000D 上 256K 长度推理速度最高为全注意力模型的 3.5×，支持最长 1M token 上下文。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-I122 | [Block-Sparse Attention with Semantic-Geometric Decoupled Routing](https://arxiv.org/abs/2609.22884) | 论文（arXiv 预印本） | training-free 块稀疏路由多池化 post-RoPE 表示，语义聚合与 RoPE 几何纠缠，高频相位相消又削弱局部位置线索；作者把语义聚合移到 pre-RoPE 空间，用离线结构先验与块间距离重建几何偏置，得到免搜索与校准的闭式块路由分数。4K–128K 的长文本与视频任务接近全注意力精度，路由开销低于 3.4 ms，128K 时相对 FlashAttn 加速 5.03×。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I123 | [INTRA: Interleaved Non-contiguous Token spaRse Attention](https://arxiv.org/abs/2610.34056) | 论文（arXiv 预印本） | 稀疏模式须兼顾长程通信与 GPU 适配；INTRA 是硬件感知的静态稀疏注意力，用互补稀疏组跨层提供短的“接力”通信路径：Scatter 组在局部邻域广泛采样，后续层 Gather 组再将其连通，配 CQS 感知的 FlashAttention 式 kernel 运行时生成索引、加载非连续 token。LLaMA-3.1-8B 经 LoRA 适配后 prefill 效率改善，注意力基准相对 MoBA、密度受限 NSA 最高 8.4×、10.4×；A100 上 2K FLUX.1-dev 图像生成加速 1.53×。（仅摘要） | 架构 / 推理系统 | 算子 | 中 |
| RP-I124 | [RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention](https://arxiv.org/abs/2607.21927) | 论文（arXiv 预印本） | 全注意力 O(N²) 使 65,536 token 的文档分析只能依赖昂贵 GPU 集群；Reduced Interaction Sampling（RIS）是不改权重的模型无关推理引擎，把成对交互剪到 1% 密度。评估全部在无 GPU 加速的通用 CPU 服务器（16–128 GB 内存）上：Qwen2-1.5B-Instruct、32,768 token 时原生稠密注意力准确率 71.88%，RIS-Stochastic 1% 密度、70 个种子为 75.00%；65,536 token 处稠密注意力 OOM，RIS 比零上下文下限最多高 14.06 个百分点。（仅摘要） | 推理系统 | 算子 | 不适用 |
| RP-I125 | [PickPack: Scaling Context Extension To Millions Of Tokens With Sparse Attention](https://arxiv.org/abs/2612.01902) | 论文（arXiv 预印本） | agent 负载要处理远超训练窗口（32K–256K）的百万 token 级上下文，training-free 上下文扩展面临分布外位置嵌入与二次复杂度两个难题；PickPack 在单次 FlashAttention pass 中组合两个算子：Pack 把每个 query-key 对映射到训练窗口内的相对位置，Pick 用 pre-softmax logits 动态决定跳过哪些 key 块。50% 稀疏度下比 Qwen2.5、Qwen3.5、Qwen3.8 的发布配方在 128K 至一百万 token 上准确率高 1.0–11.0 分且最高快 1.2×，四百万 token 时高 11.6 分。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I126 | [L2C2: Enhancing Large-scale Chiplets for Agent Long-Context LLM Inference with Sparse and Distributed Attention](https://arxiv.org/abs/2611.33691) | 论文（arXiv 预印本） | 把稀疏注意力部署到大规模 chiplet 上需用上下文并行切分负载，从而引入复杂的分布式注意力；L2C2 在 partial-prefill 阶段提出 Split-Comm Attention，利用 chiplet 间高带宽互连以通信换访存下降，并与 Ring Attention 组成按序列长度自适应的 Bi-Mode，解码阶段用静态交错 token 分配与动态 cache 均衡解决访存不均。大规模 chiplet 上 partial-prefill 与解码分别加速 1.45× 与 1.53×。（仅摘要） | 推理系统 | 通信 / 算子 / 调度 | 不适用 |
| RP-I127 | [Accelerating Prefilling via Decoding-time Contribution Sparsity](https://arxiv.org/abs/2507.21526) | 论文（arXiv 预印本） | prefill 加速多利用注意力分数稀疏，作者指出另一种“解码期贡献稀疏”——许多块在 prefill 时分数不低，但对后续解码贡献极小（梯度分析）；TriangleMix 是 training-free 的静态注意力模式，部分层保持稠密注意力，其余层切换为 Triangle attention。128K 输入下 Triangle 层注意力计算加速 15.3×，远高于典型动态稀疏方法的 1.9–3.4×，与动态稀疏叠加可再降 6%–19% TTFT。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I128 | [Understanding and Improving Length Generalization in Hierarchical Sparse Attention Models](https://arxiv.org/abs/2510.17196) | 论文（arXiv 预印本） | chunk-based 稀疏注意力能做极致长度外推，但背后的架构原则不清楚；作者通过统一框架与消融找出三条关键设计：带专用 CLS token 的非线性 chunk encoder、让检索到的全局信息不被局部残差流覆盖的旁路残差路径、预训练时强制的选择稀疏性。据此把 4K 上下文训练的模型 training-free 地外推到 RULER 与 BABILong 上的 3200 万 token。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-I129 | [HieraSparse: Hierarchical Semi-Structured Sparse KV Attention](https://arxiv.org/abs/2604.16864) | 论文（arXiv 预印本） | 长上下文推理中注意力计算与 KV cache 显存开销大；HieraSparse 是分层 KV cache 压缩框架，配利用 GPU 稀疏张量核心的加速 kernel，对 prefill 与 decode 两阶段的半结构化 KV cache 注意力加速，分层设计可灵活权衡质量与稀疏度。相同稀疏度下相对用非结构化稀疏的 SOTA decode 方法，KV 压缩比 1.2×、注意力加速 4.57×；最高稀疏度下 prefill 注意力加速 1.85×。（仅摘要） | 推理系统 | KV / 算子 | 中 |
| RP-I130 | [Low-Rank Key Value Attention](https://arxiv.org/abs/2601.11471) | 论文（arXiv 预印本） | KV cache 是 Transformer 的主要显存瓶颈；Low-Rank Key-Value（LRKV）注意力利用头间冗余：每层用共享的全秩 KV 投影加上低秩、逐头的残差，在完全共享与完全独立之间连续取舍。128M–6.3B 预训练模型上，LRKV 在 MHA、MQA/GQA、MLA 中测试损失最低，只用 MHA 45%–53% 的 KV cache，达到同等质量快 18%–25%（按训练步数）。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-I131 | [OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching](https://arxiv.org/abs/2608.08097) | 论文（arXiv 预印本） | HBM 容量限制解码 batch 与吞吐；OasisKV 基于 vLLM，解码时 HBM 只保留最相关 token 的 KV，利用投机解码起草的 lookahead token 预测未来重要 token，经后台注意力流水识别重要 KV 块并从 host 或远端内存预取到 HBM。2,048-token KV 预算下精度与全注意力相差 0.7 分以内；推理负载吞吐为稠密 vLLM 的 1.69×（精度差 0.1 分），多 GPU 长上下文最高 2.1×。（仅摘要） | 推理系统 | KV / 调度 / 服务化 | 中 |
| RP-I132 | [CoWindow Attention: Full Causal Coverage Is a Collective Property](https://arxiv.org/abs/2609.32704) | 论文（arXiv 预印本） | FullAttn 让每个头都重复看完整因果历史；CoWA 是结构化注意力架构，把因果历史访问分散到各 KV 头：各头共享近对角与 prefix-sink 窗口，互补长程窗口划分其余历史，并集覆盖完整因果范围，无需学习式 router 或 indexer，训练推理一致，并对齐 KV 头张量并行。0.6B–14B scaling-law 训练困惑度紧随 FullAttn，128K token 算子基准下训练前反向延迟降 7.4×/8.6×、解码 3.0×。（仅摘要） | 架构 / 训练 / 推理系统 | 算子 / KV | 高 |
| RP-I201 | [SANTA++: Sampling Attention through Representative Keys](https://arxiv.org/abs/2609.35629) | 论文（arXiv 预印本） | 免训练的随机稀疏注意力：缓存 key 分组，query 只对每组一个代表 key 打分以抽样组，组内精确计算并按入选概率的倒数重加权。Qwen2.5-7B-Instruct、32K 下 KV 读取量为稠密的 16%–22%，LongBench v2 与 HELMET 上保留 94%–99% 分数。（仅摘要） | 推理系统 | KV / 算子 | 中 |
| RP-I202 | [Approaching I/O-optimality for Approximate Attention](https://arxiv.org/abs/2605.23751) | 论文（arXiv 预印本） | 理论工作：FlashAttention 类方法的 I/O 代价随序列长度 n 二次增长，而读入并写出只需 Ω(nd)；借鉴 Alman 与 Song 的近似注意力框架，给出几乎线性于 n 的 I/O 算法并证明相近下界。摘要无实验数字。（仅摘要） | 无 | 算子 | 不适用 |
| RP-I203 | [IndexMem: Learned KV-Cache Eviction with Latent Memory for Long-Context LLM Inference](https://arxiv.org/abs/2605.25475) | 论文（arXiv 预印本） | 长上下文 KV 缓存线性增长：用可学习 indexer 预测 KV 重要性以做驱逐，并用轻量 latent memory 把被驱逐 token 压成在线更新的状态、以残差读出补偿注意力。RULER（4K/16K）上在 Qwen、Mistral、Llama 上一致提升，最高 25 分。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-I204 | [PackInfer: Compute- and I/O-Efficient Attention for Batched LLM Inference](https://arxiv.org/abs/2602.06072) | 论文（arXiv 预印本） | 面向序列长度异构的批处理推理：把请求编成负载均衡的执行组并打包进统一 kernel 启动，直接在打包的 query–key 区域上构造注意力 kernel，并按共享前缀分组。较 FlashAttention 延迟降 13.0%–20.1%，吞吐提升 20%。（仅摘要） | 推理系统 | 算子 / 调度 | 中 |
| RP-I205 | [LycheeCluster: Efficient Long-Context Inference with Structure-Aware Chunking and Hierarchical KV Indexing](https://arxiv.org/abs/2603.08453) | 论文（arXiv 预印本） | KV 缓存检索：边界感知分块保持局部语义完整，基于三角不等式建递归层次索引，把线性扫描变成对数时间剪枝，并以惰性更新支持流式生成。端到端推理最高 3.6 倍加速、几乎无损，优于 Quest、ClusterKV。（仅摘要） | 推理系统 | KV / 算子 | 中 |
| RP-I206 | [COBS: Cumulant Order Block Sparse Attention](https://arxiv.org/abs/2607.09052) | 论文（arXiv 预印本） | 以 DeepSeek 的 NSA 为对象分析块选择，指出其本质是按注意力质量（块内分数之和）排序，现有方法只是一阶近似；COBS 加入存储二阶统计量的选择器。32k RULER 上均值由 0.2999 升至 0.8195，稠密为 0.9040。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 算子 | 高 |
| RP-I207 | [Prism: Spectral-Aware Block-Sparse Attention](https://arxiv.org/abs/2602.08426) | 论文（arXiv 预印本） | 免训练的块稀疏注意力：证明均值池化与 RoPE 的交互相当于低通滤波，使高频维度的局部位置信息被抵消；据此把块选择拆成高频与低频两条支路并做能量温度校准，只用块级操作估计重要性。精度与全注意力持平，最高 5.1 倍加速。（仅摘要） | 推理系统 | 算子 / KV | 中 |
| RP-I208 | [SOCKET: SOft Collision Kernel EsTimator for Sparse Attention](https://arxiv.org/abs/2602.06283) | 论文（arXiv 预印本） | 把局部敏感哈希（LSH）从候选生成改造成稀疏注意力的打分 kernel：跨哈希表累积分级的软碰撞证据，以少得多的内存保持真实 top-k 排序。配 CUDA/Triton kernel，吞吐最高约 1.5 倍于 FlashAttention。（仅摘要） | 推理系统 | 算子 / KV | 中 |
| RP-I209 | [SparseBalance: Load-Balanced Long Context Training with Dynamic Sparse Attention](https://arxiv.org/abs/2604.13847) | 论文（arXiv 预印本） | 长上下文稀疏注意力训练中，序列长度与稀疏敏感度的异构性造成严重负载不均；SparseBalance 用双向动态稀疏调整消除 straggler，用稀疏感知批处理做粗粒度均衡。端到端最高 1.33 倍加速，LongBench 同时提升 0.46%。（仅摘要） | 训练 | 调度 | 不适用 |
| RP-I210 | [Full Attention Strikes Back: Transferring Full Attention into Sparse within Hundred Training Steps](https://arxiv.org/abs/2605.16928) | 论文（arXiv 预印本） | 发现全注意力 LLM 本身即稀疏：仅少数头需要全长上下文，长程检索由低维子空间主导。RTPurbo 只为检索头保留完整 KV，用 16 维 indexer 加动态 top-p 选 token，仅需几百步训练；100 万上下文 prefill 最高快 9.36 倍。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 算子 | 高 |
| RP-I211 | [Autonomy-of-Heads: Data-Free Sparse Attention from Frozen Query-Key Geometry](https://arxiv.org/abs/2608.06849) | 论文（arXiv 预印本） | 数据无关的稀疏注意力：按 W_K 转置乘 W_Q 的有效秩判定头功能，谱集中为检索头、分散为流式头，无需运行时分数或校准数据。50% 稀疏下平均保留全注意力 96.5% 的性能，decode 延迟最多降 66.0%。（仅摘要） | 架构 / 推理系统 | KV | 中 |
| RP-I212 | [Uncertainty-gated selection for block-sparse attention](https://arxiv.org/abs/2607.07724) | 论文（arXiv 预印本） | 块稀疏注意力的 top-k 截断在相邻块分数接近时过于武断；提出信息价值路由器，对截断差距最小的 query 把保留集翻倍，可叠加在 Quest 等打分上。LongBench-v2 medium 上 router-on-Quest 召回 0.75 对 top-k 的 0.47。（仅摘要） | 推理系统 | 算子 / KV | 中 |
| RP-I213 | [Depth-Staggered Fibonacci Spacing for Sparse Attention: Static Schedules Beat Learned Dilation and Extrapolate Where Dense Attention Fails](https://arxiv.org/abs/2606.28560) | 论文（arXiv 预印本） | 研究局部窗口加斐波那契间隔的稀疏注意力，在 21 个同配方训练的 60M 模型上比较四种逐层间隔设定：静态逐层错开优于固定与可学习方案。稀疏变体外推到 4 倍训练长度基本无损，稠密基线困惑度上升 201%。（仅摘要） | 架构 / 训练 | 无 | 高 |
| RP-I214 | [BLASST: Dynamic BLocked Attention Sparsity via Softmax Thresholding](https://arxiv.org/abs/2512.12087) | 论文（arXiv 预印本） | 即插即用的动态块稀疏注意力：复用 online softmax 统计量，按单个标量阈值跳过可忽略的块，免训练、无预计算，覆盖 MHA/GQA/MQA/MLA。GPU 上 prefill 71.9% 稀疏度时加速 1.52 倍，decode 73.2% 时 1.48 倍。（仅摘要） | 推理系统 | 算子 / KV | 中 |
| RP-I215 | [Scout Before You Attend: Sketch-and-Walk Sparse Attention for Efficient LLM Inference](https://arxiv.org/abs/2602.07397) | 论文（arXiv 预印本） | 免训练稀疏注意力：用 Hadamard sketch 低成本近似注意力分数，再经 walk 机制跨层累积分数以捕捉间接影响，按累积分数选 top-k 块，prefill 与 decode 统一处理。20% 密度下近乎无损，推理最高 6 倍加速。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I216 | [Designing Spatial Architectures for Sparse Attention: STAR Accelerator via Cross-Stage Tiling](https://arxiv.org/abs/2512.20198) | 论文（arXiv 预印本） | 面向大规模 token 并行推理的稀疏注意力加速器（算法硬件协同设计）：前导零稀疏预测、分布式排序加排序更新的 FlashAttention、跨阶段协同 tiling。相对 A100 最高 9.2 倍加速、71.2 倍能效。（仅摘要） | 无 | 算子 | 不适用 |
| RP-I217 | [Self-Tuning Sparse Attention: Multi-Fidelity Hyperparameter Optimization for Transformer Acceleration](https://arxiv.org/abs/2603.18417) | 论文（arXiv 预印本） | 稀疏注意力的最优超参随层与模型差异很大，现有方法靠人工网格搜索；AFBS-BO 用贝叶斯优化加二分搜索自动逐层逐头调参。Llama-2-7B 上调参快 3.4 倍、评估次数少 8.8 倍，高稀疏配置接近稠密质量。（仅摘要） | 推理系统 | 无 | 中 |
| RP-I218 | [AdaSplash-2: Faster Differentiable Sparse Attention](https://arxiv.org/abs/2604.15180) | 论文（arXiv 预印本） | α-entmax 是可微的稀疏 softmax 替代，但归一化因子 τ 求解开销大；AdaSplash-2 用片上直方图做初始化，把迭代降到通常 1–2 次，并跳过零块。块稀疏度大于 60% 时每步训练时间不劣于 FlashAttention-2。（仅摘要） | 训练 / 架构 | 算子 | 不适用 |
| RP-I219 | [SpotAttention: Plug-In Block-Sparse Routing for Pretrained Long-Context Transformers](https://arxiv.org/abs/2606.22874) | 论文（arXiv 预印本） | 轻量选择器挂到冻结的预训练 transformer 上，用 KL 蒸馏学习其注意力分布，按 top-K 选 key，并由对偶 top-p 规则读出预算。Qwen3 与 Qwen3.5 上在 128K 保持稠密精度，decode 比 FlashAttention 快 3.9 倍。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 量化 / 算子 | 中 |
| RP-I220 | [MosaicKV: Serving Long-Context LLMs with Dynamic Two-D KV Cache Compression](https://arxiv.org/abs/2607.00760) | 论文（arXiv 预印本） | 面向超长上下文服务，在序列与通道两维同时做动态 KV 稀疏（逐向量通道选择加 query 相关 token 选择），并按 KV 段自适应策略；重压缩卸载到 CPU。平均精度损失 2.3%，云端吞吐最高为 vLLM 的 7.8 倍。（仅摘要） | 推理系统 | KV / 算子 / 服务化 | 中 |
| RP-I221 | [Understanding Sparse Attention Selectivity in Long-Context Foundation Models via Counterfactual Evaluation](https://arxiv.org/abs/2608.01676) | 论文（arXiv 预印本） | 审计框架：用 Gold、Poison、Benign 探针卡与反事实评估，量化块稀疏注意力丢弃块如何改变特定内容对输出的影响。BSFA 路由回放在 16 个格中有 13 个改变输出决策；压缩比 0.25 到 0.75 时多数模型–任务对稀疏放大更强。（仅摘要） | 无 | 无 | 不适用 |
| RP-I222 | [From Interpretability to Performance: Optimizing Retrieval Heads for Long-Context Language Models](https://arxiv.org/abs/2601.11020) | 论文（arXiv 预印本） | 利用检索头提升长上下文能力：RetMask 以屏蔽检索头后的模型输出作对照来生成训练信号，属训练方法。Llama-3.1 在 HELMET 128K 上提升 2.28 分，引用生成提升 70%；检索分数分布越稀疏的模型收益越大。（仅摘要） | 训练 | 无 | 不适用 |
| RP-I223 | [ProxyAttn: Guided Sparse Attention via Representative Heads](https://arxiv.org/abs/2509.24745) | 论文（arXiv 预印本） | 免训练的块稀疏注意力：利用多头之间分数的相似性，用池化后的代表头的分数近似全部头的块重要性，并按各头稀疏度差异做块感知的动态预算。最高 10.3 倍注意力加速、2.4 倍 prefill 加速，性能无显著损失。（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I224 | [H2EAL: Hybrid-Bonding Architecture with Hybrid Sparse Attention for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2508.16653) | 论文（arXiv 预印本） | 面向边缘部署的混合键合加速器与稀疏注意力协同设计：不同头分别用静态与动态稀疏，硬件上存算共置，并配负载均衡调度器。相对混合键合基线 5.20–48.21 倍加速、6.22–73.48 倍能效提升。（仅摘要） | 无 | 算子 / 调度 | 不适用 |
| RP-I225 | [Rectified Sparse Attention](https://arxiv.org/abs/2506.04108) | 论文（arXiv 预印本） | 稀疏解码存在 KV 缓存失配、近似误差会累积；ReSA 把块稀疏注意力与周期性稠密纠正结合，按固定间隔用稠密前向刷新 KV 缓存。多项任务上近乎无损，256K 序列解码端到端最高 2.42 倍加速。（仅摘要） | 推理系统 | KV / 算子 | 中 |
| RP-I226 | [MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](https://arxiv.org/abs/2603.23516) | 论文（arXiv 预印本） | 端到端可训练的记忆模型框架：可扩展稀疏注意力加文档级 RoPE，使训练与推理均为线性复杂度；配合 KV 压缩与 Memory Parallel，在 2 张 A800 上推理 1 亿 token，16K 到 100M token 性能退化小于 9%。（仅摘要） | 架构 / 训练 / 推理系统 | KV | 高 |
| RP-I227 | [Sparse Attention across Multiple-context KV Cache](https://arxiv.org/abs/2508.11661) | 论文（arXiv 预印本） | RAG 中各文档的 KV 缓存独立计算、缺少跨上下文注意力，已有稀疏注意力无法直接使用；SamKV 稀疏化某个上下文时利用其他上下文的互补信息，再局部重算。序列长度压到 15%，相对全量重算无精度损失。（仅摘要） | 推理系统 | KV | 中 |
| RP-I228 | [Less Is More: Fast and Accurate Reasoning with Cross-Head Unified Sparse Attention](https://arxiv.org/abs/2508.07101) | 论文（arXiv 预印本） | 面向长程推理的免训练稀疏注意力：基于关键 token 跨头共享且随解码步稳定这一观察，做跨头统一的 token 选择并保留最近的稳定窗口，token 集可跨层复用。端到端解码最高 1.6 倍加速，精度持平或更好。（仅摘要） | 推理系统 | KV / 算子 | 中 |
| RP-I229 | [Adamas: Hadamard Sparse Attention for Efficient Long-Context Inference](https://arxiv.org/abs/2510.18413) | 论文（arXiv 预印本） | token 级稀疏注意力：对 key 做 Hadamard 变换、分桶与 2-bit 压缩，用轻量距离估计选 top-k 候选，再取原始 KV 做稀疏注意力。Llama-3.1-8B-Instruct、32K 下自注意力最高快 6.5 倍，端到端解码 1.7 倍。（仅摘要） | 推理系统 | 算子 / 量化 / KV | 中 |
| RP-I230 | [Simplified Sparse Attention via Gist Tokens](https://arxiv.org/abs/2604.20920) | 论文（arXiv 预印本） | 用插入 gist token 的序列做继续预训练，让模型把每个 chunk 的要点压入 gist token；推理时 query 只对 gist token 打分并展开 top-k chunk。LongBench 优于同压缩比基线，RAG 上比全注意力高 5.7 分以上。（仅摘要） | 架构 / 训练 | KV / 算子 | 高 |
| RP-I231 | [Hierarchical Sparse Attention Done Right: Toward Infinite Context Modeling](https://arxiv.org/abs/2607.02980) | 论文（arXiv 预印本） | 块级稀疏注意力 HiLS 把 chunk 检索分数纳入前向注意力计算，使 chunk 选择在语言建模损失下端到端学习、支持原生稀疏训练。域内与全注意力相当，外推超过训练长度 64 倍且检索准确率 90%。（仅摘要） | 架构 / 训练 | KV / 算子 | 高 |
| RP-I232 | [Stream: Scaling up Mechanistic Interpretability to Long Context in LLMs via Sparse Attention](https://arxiv.org/abs/2510.19875) | 论文（arXiv 预印本） | 把动态稀疏注意力用于长上下文可解释性：Sparse Tracing 以 O(T log T) 时间、O(T) 空间估计逐头的 top-k 注意力掩码。长思维链轨迹中剪掉 97%–99% 的 token 交互仍能定位 thought anchors。（仅摘要） | 无 | 算子 | 不适用 |
| RP-I233 | [Native Position Reindexing for Sparse Attention](https://arxiv.org/abs/2611.37952) | 论文（arXiv 预印本） | 稀疏注意力沿用了为稠密注意力设计的位置编码；提出训练时原生重索引，让每个 query 选中的 token 按原顺序获得连续位置，得到 RiRoPE。OLMo-3-7B 同等继续预训练下，64K 的 RULER 比 RoPE 加 YaRN 高 6.14 分。（仅摘要） | 架构 / 训练 / 推理系统 | 算子 / KV | 高 |
| RP-I234 | [Recursive Sparse Attention: Million-Token Length Extrapolation at Logarithmic Cost](https://arxiv.org/abs/2611.07232) | 论文（arXiv 预印本） | 在 KV 缓存上建树，节点用一把 key 与一个均值池化 value 概括子树，逐层至多选 k 个候选，每个 query 的选择代价与读取量为 O(log L)。Qwen3-4B 初始化、0.62B token 训练，1M 上下文 RULER 60.5 对最佳基线 40.0。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 算子 | 高 |
| RP-I235 | [Sparse Attention with Entropy-Triggered KV Refresh](https://arxiv.org/abs/2611.38285) | 论文（arXiv 预印本） | 发现稀疏注意力的误差在高熵步骤危害最大，主因是此前累积进 KV 缓存的误差；SparseRepairer 用稀疏的 next-token 熵触发 KV 刷新（稠密前向重算并替换缓存）。较 Quest 精度最高提升 18.0 个百分点，生成长度最多减 49.1%。（仅摘要） | 推理系统 | KV / 算子 | 中 |
| RP-I236 | [A Preliminary Study on the Promises and Challenges of Native Top-$k$ Sparse Attention](https://arxiv.org/abs/2512.03494) | 论文（arXiv 预印本） | 初步研究：精确 Top-k Decoding（只保留与 query 相似度最高的 key）在 HELMET、LongBench v2 上可比甚至超过全注意力；训练与推理保持 Top-k 一致可进一步提升。并统计了 DeepSeek-V3.2-Exp 中 Lightning Indexer 的精度。（仅摘要） | 架构 / 训练 / 推理系统 | 算子 | 不适用 |
| RP-I237 | [Lil: Less is Less When Applying Post-Training Sparse-Attention Algorithms in Long-Decode Stage](https://arxiv.org/abs/2601.03043) | 论文（arXiv 预印本） | 指出稀疏注意力可能反而增加端到端复杂度：信息丢失会诱导生成显著变长（Less is Less）。提出早停算法，检测信息损失超过信息增益的阈值点；token 消耗最多减少 90%，精度损失小于 2%。（仅摘要） | 推理系统 | 无 | 中 |
| RP-I238 | [Sparse Attention as a Range Searching Problem: Towards an Inference-Efficient Index for KV Cache](https://arxiv.org/abs/2605.06763) | 论文（arXiv 预印本） | 漏掉哪怕一个关键 key 就会引起误差尖峰，据此把稀疏注意力表述为半空间范围查询问题；Louver 索引对给定阈值保证零假阴性，含 CPU 与 GPU 优化。精度与运行时间优于已有稀疏注意力，快于 FlashAttention。（仅摘要） | 推理系统 | 算子 / KV | 中 |
| RP-I239 | [Long-Context Modeling with Dynamic Hierarchical Sparse Attention for Memory-Constrained LLM Inference](https://arxiv.org/abs/2510.24606) | 论文（arXiv 预印本） | 数据驱动的动态层次稀疏注意力：骨干冻结，在线预测稀疏模式，先在 chunk 级估计重要性再传到 token 级。较块稀疏注意力精度相对提升 12%–20%，128K 下 prefill 最高 10 倍加速。（仅摘要） | 推理系统 | 算子 / KV | 中 |
| RP-I240 | [SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2606.04511) | 论文（arXiv 预印本） | 解耦的稀疏注意力架构：新增第四个逐层投影 Forecast 预测下一层所需的 KV 块，使 CPU 到 GPU 的预取与当前层计算重叠；只训练 Forecast，8B 模型增加不到 0.5% 参数。较稀疏卸载基线 decode 1.7 倍加速。（仅摘要） | 架构 / 训练 / 推理系统 | 调度 / KV / 算子 | 高 |
| RP-I241 | [Accelerate Speculative Decoding with Sparse Computation in Verification](https://arxiv.org/abs/2512.21911) | 论文（arXiv 预印本） | 投机解码的验证阶段成为计算瓶颈，长上下文与 MoE 模型尤甚；在验证阶段联合稀疏化注意力、FFN 与 MoE，并复用草稿 token 间、层间的检索，无需额外训练。效率与精度折中较好，接受长度稳定；摘要未给倍数。（仅摘要） | 推理系统 | 算子 / 调度 | 中 |
| RP-I242 | [FSA: An Alternative Efficient Implementation of Native Sparse Attention Kernel](https://arxiv.org/abs/2508.18224) | 论文（arXiv 预印本） | NSA 的 kernel 只在 GQA 组内 query 头数较多时高效，与主流 LLM 的小组头数不匹配；FSA 是另一种 kernel 实现，使 NSA 在各种 GQA 组头数下都能高效执行。kernel 级延迟最高降 3.5 倍（平均 1.6 倍），训练最高 1.25 倍。（仅摘要） | 训练 / 推理系统 | 算子 | 中 |
| RP-I901 | [Double-P: Hierarchical Top-P Sparse Attention for Long-Context LLMs](https://arxiv.org/abs/2602.05191) | 论文（arXiv 预印本） | Double-P 做分层的 Top-p 稀疏注意力，先选簇再在簇内选 token，以适配各头各层的分布差异。依赖 prompt 级的全局 k-means 与簇 value 聚合，与分页 KV、chunked prefill、前缀缓存不兼容；效率数字全在图里，只在 8B GQA 模型上验证，未开源（全文笔记） | 推理系统 | 算子 | 高 |
| RP-I902 | [QASparse: Query-Adaptive Sparse Attention with Tailored Budgets and Tokens](https://arxiv.org/abs/2611.29280) | 论文（arXiv 预印本） | QASparse 利用 query 间的相似度做层级预算分配与 token 共享，只优化 prefill，decode 回到稠密注意力；未开源。与 V4.1 训练得到的 indexer 距离较远，至多作为 prefill 侧自适应预算的旁证（全文笔记） | 推理系统 | 算子 | 中 |
| RP-I903 | [Self-Indexing KVCache: Predicting Sparse Attention from Compressed Keys](https://arxiv.org/abs/2603.14224) | 论文（arXiv 预印本） | Self-Indexing KVCache 把 key 的 1-bit 符号码兼作量化表示与 Top-K 索引：查表式矩阵向量乘在压缩域打分，配 2-bit KV 量化与融合反量化的稀疏 FlashAttention；Llama3.1-8B 上 KV cache 省约 78%。是 Self-Indexing Attention 的同组前作，细节已并入该卡（全文笔记） | 推理系统 | 量化 / 算子 / KV | 中 |
| RP-I904 | [Position-Skipped Distillation of Sparse-Attention Indexers: Train Short, Serve Long](https://arxiv.org/abs/2611.29664) | 论文（arXiv 预印本） | Position-Skipped Distillation 让 indexer 与冻结的 teacher 看带随机位置缺口的短序列做蒸馏；摘要称 DeepSeek-V2-Lite 上 8K 蒸馏在 32K 内与 32K 蒸馏的困惑度差约 0.5、64K 处训练算力约少 6×。另把 indexer key 量化到 3–4 bit 并用融合整数 kernel 打分，扫描快 1.6–2.2×。全文未能获取，数字无法定位到表图；蒸馏需训练，对已发布权重不适用（仅摘要（arXiv 元数据，无 HTML 全文）） | 训练 / 推理系统 | 量化 / 算子 | 高 |
| RP-I905 | [Average-Case Lower Bounds For Sparse-Attention LLMs (Or: Why Open-Source LLMs Are Falling Behind?)](https://arxiv.org/abs/2611.39147) | 论文（arXiv 预印本） | 纯理论、无实验：证明常数深度、polylog 位容量的 Top-k 稀疏 Transformer 在 Andreev 函数（先全局聚合、再按内容取回）上无法超过 1/2 加 N 的负幂次的精度，而 2 层全注意力可以 100% 算出。文中把 DeepSeek-V4.1-Flash 列为 DSA 加 CSA2 的代表模型但没有做实验；定理区间远离真实 LLM，对工程决策没有可采用的结论（全文笔记） | 架构 | 无 | 不适用 |
| RP-I906 | [FlashPrefill: Instantaneous Pattern Discovery and Thresholding for Ultra-Fast Long-Context Prefilling](https://arxiv.org/abs/2603.06199) | 论文（arXiv 预印本） | FlashPrefill 用快速的块搜索同时定位动态的竖线、斜线与块稀疏注意力模式，并用动态阈值省掉排序或累加注意力分数的开销；摘要称 256K 序列上加速 27.78×，4K 上下文仍有 1.71×。硬件口径摘要未给，其 V2 版本已在主雷达 L15（仅摘要） | 推理系统 | 算子 | 中 |
| RP-I907 | [Vortex: Efficient and Programmable Sparse Attention Serving for AI Agents](https://arxiv.org/abs/2606.06453) | 论文（arXiv 预印本） | Vortex 用 Python 内嵌语言 vFlow 与分页张量抽象 vTensor 编写稀疏注意力算法，后端集成在 SGLang 里复用现成的 decode kernel，让训练无关的稀疏注意力（块 Top-K、Quest）在 serving 中端到端跑出加速；实验在稠密 Qwen3 上做，decode-only、仅 NVIDIA。与 Indexer 相关的只有有损 radix Top-K、MLA decode kernel 的块粒度几何、派生缓存与前缀缓存兼容三点（全文笔记） | 推理系统 | 算子 / KV / 服务化 | 高 |
| RP-I908 | [Dynamic Sparse Attention: Access Patterns and Architecture](https://arxiv.org/abs/2603.13430) | 论文（arXiv 预印本） | Intel 的短文：在 Llama 3 系列上外挂 DSA 式 indexer 并记录 decode 时的 KV 访问轨迹，指出 Top-K 跨步、跨层几乎不复用，稀疏 gather 使 HBM 带宽利用率从 36% 降到 7.3%；建议在 GPU 的 L2 里划一块按 token 粒度做 LRU 的 KV 保留区。核心建议是硬件方向，软件侧无法落地，价值在那组反例数据（全文笔记） | 推理系统 | 算子 / KV | 不适用 |
| RP-I909 | [SpecAttn: Speculating Sparse Attention](https://arxiv.org/abs/2510.27641) | 论文（arXiv 预印本） | SpecAttn 让投机解码的草稿模型顺带为验证模型选 token：离线用注意力分布的 KL 散度做层映射，在线对草稿各层注意力做无排序的 top-p，各投机步的选中集取并集后交给块稀疏 kernel。验证规模很小（单张 RTX 4090、7B 目标模型、2048 token）：p=0.95 时 KV 读取减少 78.4%，但端到端吞吐低于全注意力的投机解码；对 V4.1-Flash 不适用（全文笔记） | 推理系统 | 算子 | 不适用 |

### 6.3 MLA（28 行）

| ID | 标题 | 来源 | 一句话 | 演进 | 价值 | 迁移 |
|---|---|---|---|---|---|---|
| RP-M201 | [TransMLA: Multi-Head Latent Attention Is All You Need](https://arxiv.org/abs/2502.07864) | 论文（arXiv 预印本） | 把任意 GQA 预训练模型转换为 MLA，可直接兼容 DeepSeek 代码库以复用 vLLM、SGLang 等优化。LLaMA-2-7B 上压缩 93% 的 KV 缓存，8K 上下文推理加速 10.6 倍，60 亿 token 微调即可恢复。（仅摘要） | 架构 / 训练 / 推理系统 | KV | 高 |
| RP-M202 | [CARE: Covariance-Aware and Rank-Enhanced Decomposition for Enabling Multi-Head Latent Attention](https://arxiv.org/abs/2603.17946) | 论文（arXiv 预印本） | GQA 转 MLA 时，仅权重低秩近似与均匀秩分配会造成激活漂移；CARE 做激活保持的因子分解、调整的秩分配与 KV 对等映射。Qwen3、Llama-3.1 系列上一次性困惑度最多降低 215 倍，修复微调后完全恢复精度。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-M203 | [X-EcoMLA: Upcycling Pre-Trained Attention into MLA for Efficient and Extreme KV Compression](https://arxiv.org/abs/2503.11132) | 论文（arXiv 预印本） | 用后训练蒸馏把已预训练的 Transformer 注意力升级为混合 MLA 变体，无需从头预训练。Llama3.2-1B-Instruct 上 6.4 倍 KV 压缩平均分持平（3.6B token、AMD MI300 上 70 GPU 小时），10.6 倍压缩下降不到 0.1%。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-M204 | [EG-MLA: Embedding-Gated Multi-head Latent Attention for Scalable and Efficient LLMs](https://arxiv.org/abs/2509.16686) | 论文（arXiv 预印本） | 在 MLA 的 latent 空间加入 token 级的嵌入门控，以极小的额外计算进一步压缩 KV 并增强表达能力。较 MHA 减少 91.6% 以上的 KV 缓存，较 MLA 额外节省最高 59.9% 内存且推理基准精度更高。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-M205 | [GTA: Grouped-head latenT Attention](https://arxiv.org/abs/2506.17286) | 论文（arXiv 预印本） | 利用注意力图跨头相似与 KV 冗余：跨头共享注意力图以缩小 key 缓存，用非线性 value 解码器把 value 缓存压入 latent 空间。较 GQA 注意力计算 FLOPs 最多减少 62.5%、KV 缓存最多缩小 70%，端到端推理快 2 倍。（仅摘要） | 架构 / 训练 | KV / 算子 | 高 |
| RP-M206 | [Multi-head Temporal Latent Attention](https://arxiv.org/abs/2505.13544) | 论文（arXiv 预印本） | 在 MLA 的低秩 latent 基础上沿时间维进一步压缩 KV：用超网络动态合并时间相邻的 KV 向量，并用步长感知的因果掩码保证训练与推理一致。英德语音翻译上较 MHA 推理加速 5.3 倍、GPU 内存降为 1/8.3。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-M207 | [Unifying Mixture of Experts and Multi-Head Latent Attention for Efficient Language Models](https://arxiv.org/abs/2508.01261) | 论文（arXiv 预印本） | 把 MoE 与 MLA、RoPE 组合：64 个微专家加 top-k 路由、2 个常开共享专家、无梯度冲突的负载均衡。17M–202M 参数模型上，压缩比 r=d/2 时 KV 缓存减少 68%、推理加速 3.2 倍，困惑度仅退化 0.8%。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-M208 | [Kronecker Product Attention: Memory-Efficient KV Compression via Structured Factorization](https://arxiv.org/abs/2610.12657) | 论文（arXiv 预印本） | 用随 token 变化的小矩阵因子的 Kronecker 积之和表示 key 与 value，是 TPA 的严格推广，配结构化旋转嵌入保留 RoPE 性质、无需解耦分支。四个模型规模上持平或超过 MLA 等，KV 缓存最高压缩 10 倍。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-M209 | [Attentions Under the Microscope: A Comparative Study of Resource Utilization for Variants of Self-Attention](https://arxiv.org/abs/2507.07247) | 论文（arXiv 预印本） | 基准测试：在 GPT-2 架构训练中比较八种注意力机制的训练时间、GPU 内存、FLOPS、CPU 占用与功耗。带优化 kernel 的 Flash Attention、LSH Attention 与 MLA 能效最好；GPU 功率更低不等于能耗更低。（仅摘要） | 无 | 无 | 不适用 |
| RP-M210 | [BELT : BEhavior-Aligned Low-Rank KV Cache Compression with Learned Top-k Rank Allocation](https://arxiv.org/abs/2610.17966) | 论文（arXiv 预印本） | 低秩 KV 缓存压缩：key 侧以注意力分布为目标得到闭式低秩解，可学习的全局秩分配器在给定分量预算下逐层选秩。低秩压缩最高 70%，LongBench 较最强基线最高高 23.3 分，解码吞吐最高 3.3 倍。（仅摘要） | 架构 / 训练 / 推理系统 | KV / 算子 / 量化 | 高 |
| RP-M211 | [Don't be so Stief! Learning KV Cache low-rank approximation over the Stiefel manifold](https://arxiv.org/abs/2601.21686) | 论文（arXiv 预印本） | 训练后的 KV 缓存低秩压缩：在 Stiefel 流形上学习正交投影基，直接最小化解码层输出的重构误差，并按逐层误差与秩剖面在预算下分配秩。Llama3-8B 上同等压缩下较 EigenAttention 在 C4 困惑度好 4.2 分、0-shot MMLU 高 8.9 分。（仅摘要） | 推理系统 | KV | 高 |
| RP-M212 | [Block-GTQ: RoPE-Block Rate Allocation for KV-Cache Quantization](https://arxiv.org/abs/2606.24033) | 论文（arXiv 预印本） | 按 RoPE 的二维频率块给缓存 key 分配量化精度。Llama-3.1-8B-Instruct 在 K2V2 下 NIAH 均值由 70.6 升至 97.4；DeepSeek-R1-Distill-Qwen-7B 在 K3V2 下 AIME 2024/2025 avg@8 为 49.6/38.8%。（仅摘要） | 推理系统 | 量化 / KV / 算子 | 中 |
| RP-M213 | [MultiAlloc: Budget-Aware Precision Allocation for KV Cache Quantization](https://arxiv.org/abs/2610.18642) | 论文（arXiv 预印本） | 固定 KV 内存预算下，把量化资源分配给逐层精度提升与逐 token 保留两类策略；MultiAlloc 用轻量离线 profiling 自动导出分配策略，无需在线搜索。在 Mistral、Llama、DeepSeek-Qwen、QwQ 等模型上稳定优于已有量化方法。（仅摘要） | 推理系统 | 量化 | 中 |
| RP-M214 | [XQuant: Achieving Ultra-Low Bit KV Cache Quantization with Cross-Layer Compression](https://arxiv.org/abs/2510.11236) | 论文（arXiv 预印本） | 免训练、即插即用的超低比特 KV 缓存量化：数据无关的校准加跨层 KV 压缩，把等效位宽降到 1.4 bit 以下。TruthfulQA 与 LongBench 上位宽更低且优于 KIVI-2bit、AsymKV-1.5bit。（仅摘要） | 推理系统 | 量化 | 中 |
| RP-M215 | [Whisper-MLA: Reducing GPU Memory Consumption of ASR Models based on MHA2MLA Conversion](https://arxiv.org/abs/2603.00563) | 论文（arXiv 预印本） | 把 MHA2MLA 转换用于语音识别模型 Whisper：使 MLA 适配其绝对位置编码，仅在解码器自注意力上应用时性能与内存最平衡。少量微调即可转换，LibriSpeech 上 KV 缓存最多减少 87.5%。（仅摘要） | 架构 / 训练 | KV | 高 |
| RP-M216 | [ZipFusion: Fusing Lossless KV Decompression with Attention for Efficient LLM Decoding](https://arxiv.org/abs/2610.33719) | 论文（arXiv 预印本） | 已有的无损 KV 压缩方法要先解压回 GPU 内存再做注意力；ZipFusion 协同设计压缩格式与注意力 kernel，在寄存器中直接重建数值，省出的显存再分配给更多请求。H100 上 decode 注意力约 1.25 倍加速，8K 时解码吞吐最多提升 26.3%。（仅摘要） | 推理系统 | KV / 算子 / 服务化 | 中 |
| RP-M217 | [FlashMask-3: Efficient and Expressive Mask-Aware Distributed Attention](https://arxiv.org/abs/2610.17901) | 论文（arXiv 预印本） | 面向长上下文训练的掩码感知分布式注意力：在 FlashAttention-3 的流水线上做掩码感知的 Hopper kernel，并扩展到多机上下文并行（零通信掩码定位、稀疏感知负载均衡、通信裁剪）。单张 H100 上 TFLOPs 较 FlashMask 高 45%–141%。（仅摘要） | 训练 | 算子 / 通信 / 调度 | 不适用 |
| RP-M218 | [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451) | 论文（arXiv 预印本） | 针对 B200/GB200 的非对称硬件扩展重新设计注意力流水线：全异步 MMA 与更大 tile、软件模拟的指数与条件 softmax 重缩放、利用 tensor memory 与 2-CTA MMA。BF16 下较 cuDNN 9.13 最高 1.3 倍加速，最高 1613 TFLOPs/s。（仅摘要） | 推理系统 / 训练 | 算子 | 中 |
| RP-M219 | [QuantMLA: Function-Aligned Dual-Path Quantization for Low-Bit MLA KV Caching](https://arxiv.org/abs/2609.36760) | 论文（arXiv 预印本） | 建立 MLA 内容路径与 RoPE 路径的双路径量化误差模型，据此按注意力输出重构与位置 QK 重构学习可离线融入参数的路径专属变换。四个 MLA 模型族上首次实现内容与 RoPE 缓存同时 INT4，128K 下物理缓存 3.59 倍压缩。（仅摘要） | 推理系统 | 量化 / 算子 | 高 |
| RP-M220 | [Beyond KV Reconstruction: Functional Reconstruction for MLA Draft Models in Speculative Decoding](https://arxiv.org/abs/2607.27269) | 论文（arXiv 预印本） | 投机解码中，直接把 MHA/GQA 草稿模型转成 MLA 会因低秩分解与 RoPE 处理的误差显著降低接受率；提出函数重构，让转换后的模块在校准隐状态上复现原注意力的响应。64 个匹配任务格中 37 个接受率实质提升。（仅摘要） | 推理系统 | KV | 中 |
| RP-M221 | [Predictive Multi-Tier Memory Management for KV Cache in Large-Scale GPU Inference](https://arxiv.org/abs/2604.26968) | 论文（arXiv 预印本） | GPU 推理服务的 KV 内存管理：按注意力类型精确计算缓存大小（通用框架不支持 MLA，DeepSeek-V3 上过量预留最高 57 倍，修正后 batch 提升 7.4 倍），并以六层存储层级与贝叶斯复用预测扩展容量。（仅摘要） | 推理系统 | KV / 服务化 / 调度 | 高 |
| RP-M222 | [Through the Bottleneck: How Multi-head Latent Attention Separates Content from Position in Language Models](https://arxiv.org/abs/2607.23054) | 论文（arXiv 预印本） | 对 MLA（DeepSeek-V2 引入）的可解释性研究：训练 114M 参数 transformer 分析，发现 cKV 瓶颈学到纯内容表示（实体身份保留 98%）而丢弃位置信息，归纳头集中在单层，瓶颈仅用 46% 容量。（仅摘要） | 架构 | 无 | 不适用 |
| RP-M223 | [Multi-Head Low-Rank Attention](https://arxiv.org/abs/2603.02188) | 论文（arXiv 预印本） | MLA 的单一 latent 头在张量并行下无法切分，每张卡都要加载完整 KV 缓存；MLRA 让 latent 状态可切分，以支持 4 路 TP 解码，困惑度与下游性能保持先进，解码较 MLA 加速 2.8 倍。（仅摘要） | 架构 / 训练 / 推理系统 | 通信 / KV / 算子 | 高 |
| RP-M224 | [QK-Normed MLA: QK normalization without full key caching](https://arxiv.org/abs/2606.16310) | 论文（arXiv 预印本） | QK 归一化与 MLA 看似不兼容（MLA 只缓存 latent 而非完整 key）；证明这只是实现假象：静态权重并入 query 侧投影，动态统计量归约为每 token、每 KV 组一个标量，与显式 QK RMSNorm 严格等价。H800 上 256K 内延迟开销不到 2%。（仅摘要） | 架构 / 训练 | 无 | 高 |
| RP-M901 | [Hardware-Centric Analysis of DeepSeek's Multi-Head Latent Attention](https://arxiv.org/abs/2506.02523) | 论文（arXiv 预印本） | 用加速器建模框架解析 DeepSeek-V3 的 MLA 解码，比较"每步重算吸收权重"与"预存复用"两种等价执行序的算力与访存取舍。纯建模、无实测，结论全在图中，且一处图注与论文自己给的不等式对不上（存疑）（全文笔记） | 推理系统 | 算子 / KV | 不适用 |
| RP-M902 | [FlashMLA-ETAP: Efficient Transpose Attention Pipeline for Accelerating MLA Inference on NVIDIA H20 GPUs](https://arxiv.org/abs/2506.01969) | 论文（arXiv 预印本） | FlashMLA-ETAP 在 H20 上把 MLA 计算转置，让 KV 长度对齐 WGMMA 的 M 维、消除小头数下的 padding；batch 16、64K 时为 FlashMLA 的 2.78×。只测了每卡 16 头这一种情形与合成 kernel，未跑端到端模型（全文笔记） | 推理系统 | 算子 | 中 |
| RP-M903 | [Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures](https://arxiv.org/abs/2505.09343) | 论文（arXiv 预印本） | DeepSeek-AI 作者对 V3/R1 硬件协同设计的复盘：MLA 把每 token 的 KV 缓存降到 70.272 KB（Qwen-2.5 72B 的 1/4.66）；按每卡 32 token、400G IB 估算，61 层的 all-to-all 给出约 14.76 ms 的 TPOT 下限，并指出长上下文下 MLA 的计算通常主导执行时间。MLA 部分是对 V2 结论的重述，没有新的 kernel 或系统实现（全文笔记） | 架构 / 推理系统 | 无 | 不适用 |
| RP-M904 | [A Training-Memory Regression in MLA Sequence Parallelism: Why Megatron-Core Forbids Absorption, and LAGA -- a Communication-Efficient Fix](https://arxiv.org/abs/2607.17644) | 论文（arXiv 预印本） | 解释 Megatron-Core 为什么在训练时禁止 MLA 的吸收式路径（中间量按头数乘 latent 维存放，DeepSeek-V3 维度下峰值激活多 9.2 GB），并提出 Laga：all-gather latent 之后各 rank 只对本 rank 的头做上投影。8 张 Ascend 910B 上集合通信降为 50.5%，注意力块吞吐 1.04–1.24×。面向训练，对推理栈不适用（全文笔记） | 训练 | 通信 / 算子 | 不适用 |

## 7. 三维汇总与落点地图

### 7.1 高预研价值：下一代模型会往哪走

| 方向 | 代表工作 | 关键证据 | 对下一代与引擎的含义 |
|---|---|---|---|
| CED 的深化：解码器循环与"浅 prefill、深 decode" | HA10、HA11、HA12、HA16；主雷达 P1 Looped CED | CED-Loop 参数 1.72B→1.37B、4K 时解析 KV −45%，但相对稠密 Base 单步更慢，KV 数字全是解析值；SPEED 只用 75% 的层做 prefill，128K 时 TTFT 快 33%（Llama-3.1-8B）；HySparse2 在 1M token 下 prefill FLOPs 相对 HySparse 降 2.92× | prefill 与 decode 的层集合、KV 可见性要按阶段建模；CED-Loop 每个逻辑步仍要一份窗口 KV，与上游"滑窗不持久化"相反 |
| 压缩层设计（CSA 与 HCA 的同类） | HA13、HA14、HA15 | NCA 在 4–8× 压缩下持平、256K 时低 5.1 分；KSA2 把远处历史压缩 1024×，RULER 持平 | 压缩在 chunk 完成时触发并原地合并；NCA 给每个 head 按敏感度校准容量预算；现有规格能表达固定压缩比与压缩中的缓冲，按现有接口判断，表达不了合并后原地释放槽位与各 head 容量不同 |
| hybrid SWA 加 sink 或门控 | HA02、HA03、HA06 | 窗口 128–512，比例 3:1 到 5:1；MiMo-V2-Flash 在 250B token 的对照模型上消融，去掉 sink bias 就掉点；Step 3.5 Flash 用门控代替 sink；免训练的带 sink 纯滑窗在长上下文远不及全注意力 | 两篇生产模型都保留了全局层，没有采用纯滑窗；sink 掩码要在昇腾各后端确认 |
| MLA latent 的分组与切分 | ML03、ML04、ML05 | GQLA 在 H20-3e 上吞吐高 22.42–34.97%；TPLA decode 1.79–1.93×；GLA 的 kernel 在投机解码场景下比 FlashMLA 最高快 2× | TP 下 latent 复制是结构性问题；V4.1 需要重训，只作架构预研 |
| Indexer 摆脱穷举 | IX01、IX02、IX05、IX06、IX14 | Top-K 单算子平均快 1.88×（相对 TensorRT-LLM）；1M token 下 TTFT 1.94×（相对 SGLang）；1M prefill 1.3–1.8×；HyScale 让复现的 V4-Flash CSA 层在 1M token 下快 2.01×（相对 Megatron-LM）；1-bit index 让 decode 池容量 +34.0%（替换原生 FP8 indexer cache） | V4.1 的候选块是训练得到的；更激进的索引要训练进模型 |
| 草稿器与目标共享选择结果 | HA20、HA21、IX15；主雷达 P23 | 草稿加窗 1.28–1.44×；DSpark 在 256K 下解码快 45%（仅据摘要）；STS 用草稿模型的注意力提前生成掩码 | 选择结果提前已知，可用于预取；草稿 KV 的环形缓冲 |
| 位置无关缓存 | ML13 | agent_meta 负载下比精确前缀多回收的 token 在 V2-Lite 上为 77.2%、JoyAI-Flash 上为 82.7%（sysvar、compact、rerank、tool_variants 四种负载下精确前缀已覆盖 74–100%，只多回收 26.3%、0.4%、0.04%、0.04%）；每次命中省 63% 的 prefill 能耗（序列长 4096） | 收益取决于 prompt 的变化位置，变化越靠前收益越大；不适用于压缩 KV；NoPE 分量可复用、RoPE 分量须修正的判据可用 |
| 把现有模型转换成 MLA | ML15、ML16 | 见卡片 | 只对非 DeepSeek 模型有意义，属于迁移路线而非 V4.1 的优化项 |

### 7.2 高框架优化价值：可以排期的候选

| 优化点 | 证据 | 已测收益 | vLLM 与 vLLM-Ascend 的落点 |
|---|---|---|---|
| 滑窗 KV 持久化，加窗口安全的前缀命中 | HA01 | 命中率 93%；prefill 的专家并行减半带来端到端 +40% | 上游混合 KV 管理器已有；V4.1 现为不持久化加回放 |
| 解码器回放扩到两个 runner、PCP、DP | EN01、EN02、EN03 | 没有吞吐对比 | 已合入；缺性能数据与图模式 |
| 稀疏注意力 prefill kernel 的 query 间共享 | IX09 | 910C 上 kernel 时延 −53.8% / −28.7% | A5 的 `mixed_quant_sparse_flash_mla` 内部 |
| 精确 Top-K 的预测与证书 | IX01、IX02 | 1.88×；TTFT 1.94× | RFC #24571 第 6 步换 DeepSelect（EN23；步骤内容见主雷达 S1） |
| indexer 打分免物化 | EN12 | 665 个形状几何均值 1.39× | QLI 已是一体算子；上游 RFC 未落地 |
| 共享前缀走非吸收式路径 | ML02 | 昇腾 NPU 上注意力吞吐最高 3× | vLLM-Ascend 需要前缀段的展开副本 |
| MLA KV 低比特 | ML07、ML09、ML10、ML08 | 长输出解码的端到端吞吐 1.91×；相对 FP8 MLA 的 kernel 最高 2.82×；相对 TRT-LLM FP8 的几何均值 1.35×；5% 的块用 FP16 即恢复 89.1% 的差距（最后一个是通用 FP4 注意力的结果，对象不是 MLA） | A5 packed cache 推算为 544 B 与 320 B |
| index 与 KV 卸载的传输路径 | IX22、IX27、IX28 | 1.59×（相对 HiSparse；TP、8×H200、开 MTP 投机）；3.14×（相对 vLLM）；4.52×（相对 HiSparse） | 前缀 KV 池已有教程配方；未被选中 KV 的容量卸载要改 block pool，按层存取在 V4.1 上能否使用取决于后端、硬件与角色 |
| 远程 KV 层的盈亏平衡 | ML14 | p99 从 83.32 s 降到 0.67 s | LMCache 与调度器；依赖 PCP |
| 按负载切换并行布局 | HA22 | 吞吐 1.3–1.73×（只见于摘要与结论，正文没有对应的动态负载实验） | 每种布局各捕获一份图 |
| 混合模型的前缀缓存：回放与分层管理 | HA16、HA18 | goodput 1.11–4.26×（相对 vLLM，单卡 A800）；p99 TTFT 5.73×（相对 vLLM-Marconi，单卡 H100） | 回放式的对象是循环层状态，V4.1 没有循环层；分层管理只部分适用：上游卸载管理器不卸载走回放的滑窗层，可分层的对象只剩压缩 KV 与 indexer K |

### 7.3 Ascend 迁移优先：P0 / P1 / P2

| 优先级 | 项目 | 依据 | 当前状态 | 风险与备注 |
|---|---|---|---|---|
| P0 | 回放加图模式的性能闭环 | EN01、EN02、EN03、EN04 | 相关 PR 均已合入，都没有吞吐数据；裁剪只在 eager 步生效 | 先在 950DT 上量出回放前后的 TTFT 与吞吐，再决定是否做 PIECEWISE 图下的回放（#19286 未核实） |
| P0 | 稀疏注意力 kernel 的 gather 瓶颈 | EN19、IX09、EN30 | A2 上有剖析，A5 上没有 | 先复现 #22898 的剖析方法；按 query 分组共享 gather 需要改 CANN 算子 |
| P0 | QLI 换 DeepSelect | EN16、EN23、EN24 | 主雷达 S1 所述 RFC #24571 的第 6 步 | `sorted_index` 关掉后索引不再按 token 位置有序，`return_value=False` 后不返回分值；对 vLLM-Ascend 下游的影响是据 README 与 FlashMLA 接口做的推断，没有在代码里核实 |
| P1 | MLA 选路：共享前缀的非吸收式路径 | ML01、ML02 | 昇腾侧未见等价的阈值调优表（未核实是否存在） | 先补 A3 与 A5 的算力带宽比表 |
| P1 | packed cache 的 scale 格式 | EN22、EN30 | 推算 544 B 与 320 B，FlashMLA README 的 decode kernel 格式为 528 B 与 288 B | 走原生 FlashMLA 必须对齐 README 的格式，且该路径只支持 TP=PP=PCP=DCP=1 |
| P1 | 压缩状态池精度与 FP4 indexer 开关 | EN08、EN09 | SGLang 有运行期开关（V4 Cookbook 页的压缩状态池 dtype 与 FP4 indexer；昇腾文档的融合压缩器开关）；vLLM-Ascend 是否有等价开关未核实 | 落点在 `cache_config.py` 的规格分组 |
| P1 | prefill indexer 的免物化打分 | EN12 | 上游 RFC 提案是 SM90 的 CUDA kernel，未核实是否已落地 | 昇腾需在 Ascend C 或 CANN 算子内实现 |
| P1 | DSpark 草稿器的 KV | HA20、HA21 | HA21 仅据摘要 | 拿到全文后再评估 |
| P2 | index 与 KV 卸载 | IX22、IX24、IX27、IX28 | 论文与原型 | 按层存取在 V4.1 上能否使用取决于后端、硬件与角色（A2 的 Mooncake 池不支持）；需要昇腾侧的直读与散写算子 |
| P2 | FP4 与 2-bit 的注意力 kernel | ML09、ML10、ML08、ML11、ML12 | FP4 路线依赖 Blackwell / Rubin 的块缩放矩阵乘指令；2-bit 路线按所用硬件（A100、H20）与做法推断不依赖新指令，但需要新的 cache dtype 与 kernel；ML08 的对象是 MHA / GQA 模型的 FP4 注意力，不是 MLA 的 KV cache | 昇腾需 CANN 提供块缩放 FP4 矩阵乘 |
| P2 | 并行布局切换与内存池 | HA22、IX28、HA19 | 论文 | 分别依赖每种布局各一份图、NVLink 直连的内存池、CUDA 虚拟内存 |
| P2 | 模型侧架构 | HA10、HA11、HA13、HA14 | 需要重训 | 只作预研，不进入排期 |

### 7.4 落点地图

路径前缀：`U/` 指 `vllm/vllm/`，`UD/` 指 `vllm/docs/`，`A/` 指 `vllm-ascend/vllm_ascend/`，`AD/` 指 `vllm-ascend/docs/`，均相对项目根目录。快照为 vLLM 62d4bc3（2026-11-14）与 vLLM-Ascend f6be13ce9（2026-11-29）。表里的 `文件:行号` 属于一份 532 处锚点的本机代码地图，由脚本核对过文件存在与行号范围；完整版见 `papers/attn-scan/notes/local_code_map.md` 的 D 节。

| 主题 | 上游 vLLM 已有 | vLLM-Ascend 已有 | 昇腾缺口与约束 |
|---|---|---|---|
| MLA 稠密 decode | 6 个后端加 SM 优先级链：`U/platforms/cuda.py:81-152` | 单一后端 `ASCEND_MLA`，查表选择：`A/platform.py:478-483`、`A/attention/mla_v1.py:123-166` | 没有按头数或 dtype 的自动择优；头数须补到 2 的幂：`A/attention/mla_v1.py:1179-1183` |
| MLA decode 算子 | FlashMLA、FlashInfer、CUTLASS、TRTLLM 等：`U/v1/attention/backends/registry.py:59-96` | FIA v2：`A/attention/mla_v1.py:3222`；原生 FlashMLA 仅 A5、头数属于 {8, 12, 64, 96}、PCP=1：`A/attention/mla_v1.py:1215-1225` | FlashMLA 只在 dspark、dflash 投机下可用：`A/attention/mla_v1.py:1241-1245` |
| MLA prefill | 独立的 prefill backend，SM100 默认 MegaAttention：`U/platforms/interface.py:468-492` | FIA 加分块加载：`A/attention/mla_v1.py:1640-1806`、`:1865` | 每次 attention_update 最多 16 对：`A/attention/mla_v1.py:1789-1792`；prefill backend 为空实现：`A/attention/mla_prefill.py:23-51` |
| MQA 与 MHA 的切换 | 按头维、后端、TP 规模查的阈值表：`U/model_executor/layers/attention/mla_attention.py:1987-2103` | 不走 `forward_mha` 与 `forward_mqa`，统一 `impl.forward`：`A/attention/mla_v1.py:3609-3627` | 未见等价的 masked-MHA 阈值调优表 |
| FP8 KV（MLA） | `fp8_ds_mla` 656 B、`nvfp4_ds_mla` 352 B：`U/v1/attention/backends/mla/flashmla_sparse.py:83-128` | FA FP8 量化层加 FIA FP8：`A/attention/mla_v1.py:3178-3187` | `FP8_ATTENTION` 仅 A5：`A/device/hardware_profile.py:539`；`kv_b_proj` 不可量化：`A/attention/mla_v1.py:1321-1322` |
| 并行 | PCP 与 DCP，PCP 加 DCP 由子类显式开启：`U/model_executor/layers/attention/mla_attention.py:449-450` | DCP：`A/attention/context_parallel/mla_cp.py:330`；PCP 加 DCP：`A/attention/mla_v1.py:180` | V4.1 的 `supports_dcp=False`：`A/attention/dsa_v41.py:1943`；TP 不超过 8 或 16：`A/platform.py:2434-2442` |
| DP attention | 每个 DP rank 独立引擎加独立 KV cache：`UD/serving/data_parallel_deployment.md:7-9` | 没有 MLA 专属分支 | 两份快照里都没有 `enable_dp_attention` 符号 |
| V3.2 的 indexer 打分 | DeepGEMM 的稠密与分页 MQA logits：`U/model_executor/layers/sparse_attn_indexer.py:895-929` | QLI，打分与 Top-K 一体：`A/device/device_op.py:576-634` | 打分与 Top-K 不能分开调度；A2 与 A3 的 QLI 只有 INT8 量化模式：`AD/source/developer_guide/deepseek_v41_qli_candidate.md:93-98` |
| indexer Top-K | cooperative、persistent、per_row 的自动链，DeepSelect、FlashInfer、AITER 可选：`U/model_executor/layers/indexer_topk.py:264-281` | 在 QLI 内部完成；DCP 走 `distributed_topk`：`A/attention/indexer.py:1110-1186` | 没有独立的 Top-K 后端选择；A3 不返回分值 |
| V4.1 主 KV 记录 | SWA 528 或 584 B、压缩 288 B：`U/models/deepseek_v41/attention.py:576-591` | SWA 544 B、长 KV 320 B：`A/models/deepseek_v41/cache_config.py:45-85` | 字节口径不同，昇腾用 BF16 存 scale；packed cache 仅 A5：`A/device/hardware_profile.py:531-532` |
| 候选块打分 | `DeepseekV41SparseIndexerBackend`（SM100，DeepGEMM 2.8 以上）：`U/v1/attention/backends/mla/sparse_indexer.py:73-120` | A5 的 `_qsli`：`A/models/deepseek_v41/mixed_quant_attention.py:106-175` | A3 仍是稠密打分后掩码：`A/models/deepseek_v41/indexer.py:312-377` |
| 融合注意力 | MegaAttention（SM100）：`U/models/deepseek_v41/sparse_mla.py:285-337` | QSMLA（A5）：`A/models/deepseek_v41/mixed_quant_attention.py:246-293`；A3 的 `npu_sparse_flash_mla`：`A/attention/dsa_v41.py:773` | A3 没有与 MegaAttention 对应的融合 Q RoPE 与 FP8 cast 算子 |
| 滑窗回放 | 调度器回退到 `min(window, hit)`：`U/v1/core/sched/scheduler.py:3596-3614` | 同语义的 `AscendSlidingWindowMLASpec`：`A/core/kv_cache_interface.py:413-429`；可见长度掩码：`A/attention/dsa_v41.py:136-178` | 三种调度模式无法回放即降级：`A/platform.py:1814-1845` |
| hybrid KV cache manager | spec 族、管理器注册、页对齐与回退：`U/v1/kv_cache_interface.py:172-1346`、`U/v1/core/kv_cache_planning.py:392-920` | 插件 builder 与层元组共享槽位：`A/core/kv_cache_config_builder.py:83-147`、`:272-364` | recompute 失败策略不支持混合模型：`A/platform.py:1491-1497`；KVPP 仅非混合 MLA：`A/ascend_config.py:116-117`；A2 的 Mooncake 池不支持 V4.1 的 layerwise 访问：`AD/source/tutorials/models/DeepSeek-V4.1-Flash.md:2410-2412`；950DT 与 A3 的 Memcache 池在 Prefill 侧 `use_layerwise` 为 true：`AD/source/tutorials/models/DeepSeek-V4.1-Flash.md:1684-1685`、`:1977`、`:2252`；950DT 实验性 PCP Prefill 两侧为 false：`:851` |

## 8. 信息缺口与下一步追踪

### 8.1 信息缺口

- **昇腾上没有任何 V4.1-Flash 的注意力分项性能数据。** 回放相关的四个 PR（EN01、EN02、EN03 的 #19321 与 #20210）都没有给出回放前后的吞吐对比：#18936 与 #19321 的描述里写明尚未测量，#17496 的测试一节只写了 "Waiting to be tested."，#20210 的记录里没有性能数字，且有一条用例的回放输出与全量路径不一致、原因未查；本轮在昇腾上实测的 6 篇论文没有一篇以 V4.1-Flash 为对象。
- **回放与图模式的关系没有证据。** 裁剪只在 eager 步发生；PIECEWISE 图下的回放（vLLM-Ascend #19286）只见到标题，状态与内容未核实。
- **8 个 vLLM-Ascend 的 PR 只有提交正文（涉及 6 张卡）。** EN05、EN17（两个 PR）、EN18（两个 PR）、EN26、EN27、EN28 的页面在检索当天被限流，描述与数字取自本机仓库的 squash 提交；其中 EN26、EN27、EN28 三条 MLA 相关的 PR，提交正文的测试一节都没有 NPU 上的精度或性能验证（EN26 自述没有跑 NPU 执行，EN27 的三个语义冒烟输出不正确，EN28 只有单测覆盖范围）。
- **NVIDIA、AMD 与华为官方的注意力专页未能获取。** NVIDIA 侧只通过 FlashInfer 的发布说明间接覆盖；AMD 侧只有第三方基准；华为侧用本机安装的 CANN 9.3.0 算子包源码代替。
- **CSA 与 HCA 没有独立的优化论文。** 只能用 V4 / V4.1 的工程实现与同类的压缩注意力工作对照，两者的可比性有限。
- **上游 vLLM 的若干 PR 没有定位到。** V3.2 支持的主 PR，以及 prefix caching、chunked prefill、MTP 与稀疏注意力交互的修复 PR；上游 MLA 的 weight absorption、FP8 KV 与 RoPE 相关的 PR 与调优博客。
- **DP attention 的演进没有核实。** 两份本机快照里都没有 `enable_dp_attention` 符号，现行文档把它表述为"每个 DP rank 独立引擎加独立 KV cache"；旧机制的来龙去脉没有查。
- **论文内部的数字不一致。** CED-Loop 的训练步数前后矛盾，KV 数字全是解析值；KSA 的缓存压缩比正文写 2.8× 而图注写 2.5×；SCALE 的召回增益只有 0.32–2.37 个百分点而 RULER 从 65.6 变到 83.5；HA07 摘要的 2.8× 来自图片，可核对的表是 1.77×。引用时以卡片里写明的口径为准。
- **HA21 的全文未能获取。** 它是本轮立卡的论文里唯一给出 DSpark 长上下文解码收益的，数字只有摘要口径。两个候选池合计（去重）另有 8 篇摘要提到 DSpark 的论文：DSpark 与 DFly2 已在主雷达，其余 6 篇是投机解码方法本身的工作，不属于本增补的三个主题，没有立卡，也没有进扩展池。
- **与主雷达有一处说法相反。** 主雷达"信息缺口"一节写"528 / 288 字节 KV 布局不是官方规范：来自 SGLang 文档与 vllm-ascend RFC #24571"；本增补的依据是 DeepSeek 官方 FlashMLA 仓库 README（decode kernel 以每 token 528 与 288 字节识别两种 KV 格式），因此称它为 README 写明的 kernel 格式。引用时以 FlashMLA README 为出处，主雷达那一句需要同步修订。
- **引用图谱不可达。** Semantic Scholar、OpenAlex 等接口在本机被拦截，"被引文献"这条线只覆盖了主雷达已经做过的 V4.1 技术报告 99 条引用。
- **节流模式下精读的 32 篇读得更浅。** 数字同样经过回查，但对论文局限的判断不如 12 月 10 日读了全文的 36 篇细。

### 8.2 下一步追踪

**仓库与 issue**

- vLLM-Ascend：#19286（PIECEWISE 图下的解码器回放）、#24321（长上下文路线 RFC）、#24599 与 #24482（RFC #24571 的 FlashMLA 与 DeepSelect 两步）、#22898（稀疏 KV gather 的双核组并行）
- vLLM：#53563（SM90 融合 DSA prefill indexer 的 RFC）、#31473（V3.2 性能跟踪）、#30055（Sharded CP）
- DeepSeek：FlashMLA（昇腾稀疏 kernel 的更新）、DeepSelect（昇腾 float32 TopK 之后的版本）、DeepGEMM（sparse indexer）
- SGLang：#23602 路线图里未逐一核对的 V4 PR（#24704、#24691、#26915、#25195）

**团队**

- 华为（ML02）、美团 LongCat 团队（IX04、ML07）、小米（HA01 的 MiMo Team，HA02 与 HA12 的 LLM-Core Xiaomi）、Step 系列（HA03）、快手 OneRec 团队（HA14）、Moonshot AI（HA25）、北京大学（IX30）、阿里巴巴（IX29）、Netpreme、HKUST 与新加坡国立大学（IX28）、清华大学（ML07、HA25）、大连理工大学与 Amazon（IX29）
- vLLM 与 vLLM-Ascend：#17496、#18936、#19321 的作者；RFC #53563 的作者
- 值得拿到全文再读的：HA13、HA21（Native Compressed Attention）

**会议**

- MLSys、OSDI、ISCA、ASPLOS 2027：稀疏注意力 kernel、index 缓存卸载、混合模型的前缀缓存
- 关注每日的 arXiv cs.LG 与 cs.DC；arXiv 候选池里约三成是 2026 年 9 月之后提交的

## 9. 方法与口径

- **检索**：arXiv API 137 条检索式（hybrid attention 42 条、Indexer Top-K 47 条、MLA 44 条，另有 4 条通用或邻近主题的；123 条按相关度排序、14 条按提交日期排序），HF 论文搜索 24 条；去重后 arXiv 候选池 2030 条、HF 候选池 1290 条。去重基准是主雷达已有的 104 个 arXiv 编号。
- **筛选**：由作者逐条阅读标题与摘要做人工筛选，再按"是否直接优化注意力或 KV、是否有带口径的数字、能否映射到 vLLM 或昇腾"分级（筛选由作者完成，没有留下独立的分级记录）；尝试下载 206 篇，其中 202 篇拿到可用全文（3 篇没有 HTML 版本，1 篇只取到页面外壳）；为本增补写了 85 篇精读笔记（节流模式之前 49 篇，之后 36 篇）；立卡的论文里另有 3 篇直接复用上一轮的笔记。
- **核实**：卡片数字由脚本回查（`build_attention.py numbers`，论文卡的 787 个数字全部命中）；工程卡的数字回查到两份网页笔记与本机代码地图；本机代码地图里的 532 处 `文件:行号` 由脚本核对过文件存在与行号范围（`papers/attn-scan/_scripts/codeanchors.py`）。
- **结构检查**：`build_attention.py lint` 检查代码围栏成对、表格各行列数一致、每张卡六个字段齐全、卡片引用可解析。
- **独立核对**：结论与三张汇总表拆成 66 条论断，交给一个没有参与写作的代理逐条回到论文原文与本机代码地图核对（记录在 `papers/attn-scan/notes/verify/claims_verdict.md`）。它查出 11 处不一致（指标口径、卡片与贡献的对应顺序、对 vLLM 现有 KV 规格的过度陈述、一处没有出处的机构归属），已全部修订。另有 13 个事实点在它拿到的证据里找不到出处，处理结果分三类：4 个是同一个数字（HiDraft 让 DSpark 在 256K 下解码快 45%），arXiv 摘要可查，但全文未能获取，摘要是唯一来源；4 个经回到原始出处确认无误（RAQ-MLA 的数字核对时给错了目录，LISA 的硬件型号在论文正文里，RFC #24571 第 6 步改引主雷达 S1）；其余 5 个是表述本身站不住，已改写。
- **独立核对的第二轮**：把改写过的 57 条（11 条结论、31 行汇总表、5 条说明、10 段卡片文字）交给另外两个没有参与写作的代理复核。它们查出 4 处仍然有误：layerwise 一句以偏概全（"V4.1 不支持"只针对 A2 的 Mooncake 池）、KSA2 卡里"V4.1 CSA2 的块级索引"的描述不准、与 DSpark 相关的论文计数没有写明是两个候选池合计、"37 篇读了全文"多算了一篇；均已改正。另有 14 处是作者的判断或过程性陈述，证据无法核对，已逐处标明是推论、待办或出处；37 处建议补限定的（基线、负载模式、硬件与并行配置）已补上。记录在 `papers/attn-scan/notes/verify/` 下的 `claims_verdict_r2_a.md`、`claims_verdict_r2_b.md` 与 `claims_fixes.md`。
- **可信度分级**：官方技术报告与代码为一手；vLLM 的 PR 与 issue 是工程事实但需要核对合并状态；论文为未经同行评审的预印本；扩展召回池的"仅摘要"条目最弱。
- **没有做的事**：没有上真机；没有独立复现任何论文或厂商的数字；没有重新打开主雷达已经收录的网页条目。
- **已知偏差**：检索只覆盖 arXiv 与 HF 的论文搜索，非 arXiv 的技术博客覆盖不全；账户的 5 小时用量上限在 2026-12-10 中断过一次，之后的精读改为节流模式；工程条目受网页读取限流影响，vLLM 上游的条目少于 vLLM-Ascend。
