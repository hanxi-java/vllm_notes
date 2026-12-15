# DeepSeek V4.1 技术雷达 · 专题补充：记忆与连接机制（Engram 条件记忆 + mHC）

> 面向 vLLM / vLLM-Ascend 的模型演进与推理系统优化 · 专题：记忆与连接机制
> 检索截止 2026-12-10，成文 2026-12-11 · 60 张论文卡（Engram 28 + mHC 32，其中本次新发现并精读 19 张）+ 18 条工程条目 + 45 条扩展召回

## 0. 阅读指南

**这份补充回答什么问题。** 围绕 V4.1-Flash 的两个新模块——Engram 条件记忆与 mHC 残差连接——把全网可检索到的论文、官方资料与工程条目收在一起，逐条回答三件事：它对下一代模型架构意味着什么；它对推理框架的优化价值在哪；落到 vLLM / vLLM-Ascend（尤其是昇腾）要付出多少代价。

**与既有材料的关系。** 本补充站在两份已有材料之上，不重复它们的内容：(1)《DeepSeek V4.1 技术雷达》（`reports/deepseek-v41-radar.md`），已有 O4、O5、P16–P21、A07–A13 等条目；(2)《DeepSeek-V4.1-Flash 优化文献扫描报告》（`papers/DeepSeekV4.1优化文献扫描报告.md`），上午已精读 108 篇，其中 Engram 相关 18 篇、mHC 相关 23 篇有笔记但大多没进雷达。本补充把这两部分按本主题重排、升为完整卡，再加上本次新检索并精读的 19 张卡。每一张卡末尾的“与前作的关系”写明它属于哪一类。

**怎么读。** 先看第 1 章的总览与第 2 章的基线；第 3、4 章是论文卡（第 3 章 Engram，第 4 章 mHC 与残差连接），第 5 章是工程条目，第 6 章是只有摘要的扩展召回；第 7 章按“高预研价值 / 高框架优化价值 / Ascend 迁移优先”三个维度汇总，第 8、9 章是信息缺口与下一步追踪。工程条目的末尾一行是核实方式。

**口径。** “迁移成本”指把这条工作落到 vLLM 上游或 vLLM-Ascend 所需的改动：高 = 需要新 kernel 或新硬件能力；中 = 需要改调度、内存管理或做模型侧评估；低 = 只改配置或元数据；不适用 = 需要重训、依赖昇腾没有的硬件，或与 V4.1-Flash 的现有权重不兼容。“实验对象”一栏区分三类：真实的 DeepSeek 权重、别家的公开模型、自训小模型——这直接决定结论能不能搬到 V4.1-Flash 上。

**核实状态。**

| 级别 | 含义 | 本补充里的范围 |
|---|---|---|
| A | 本会话亲眼读到原始文本 | 官方技术报告的本地全文；本次新读的 22 篇论文（精读笔记在 `papers/mem-scan/notes/read/`）；本机 vLLM / vLLM-Ascend 源码的行号；vLLM 的六个 mHC PR 页面（W06–W08） |
| B | 前序会话当天核实并留有笔记，本会话沿用 | 上午 108 篇扫描的 41 篇笔记（卡片摘要直接取自笔记，数字由脚本回查）；雷达与扫描报告里的网页条目 |
| C | 只有摘要，或只见于别的页面的交叉引用 | 第 6 章扩展召回池；第 5 章里标注“正文未打开”的 PR |

所有数字都是 NVIDIA、AMD、CXL 原型或昇腾 910C 上别人测得的；**没有任何公开工作给出 V4.1-Flash 在昇腾上的 mHC / Engram 性能分解**，本补充也没有上真机。

## 1. 一页总览

**一句话。** V4.1-Flash 的两个新模块，在 NVIDIA 上已经由 vLLM 做完主要工程：mHC 交给一个融合 kernel，Engram 表放 host 并异步预取。昇腾一侧，Engram 已有可用实现，mHC 仍是未融合的 torch 回退。本轮在既有材料之外新精读 22 篇论文，写成 19 张新卡（另 3 篇关系偏弱，只进了扩展池），对 V4.1-Flash 最有用的三件是：表的 2-bit 训练后压缩（202.7 GB → 50.7 GB，质量基本持平）、按站点削减 Sinkhorn 迭代的几何依据、以及“往表里写知识”一线偏否定的结论。

### 1.1 Engram：五条结论

1. **瓶颈是时延窗口，不是带宽。** 官方报告写明第 1 个模块的预取与第 1 个 block 的计算重叠；SlackTier 在发布版权重上实测的窗口是第 1 层约 0.3 ms、第 14 层约 9.3 ms（E04）。每 token 的表流量只有约 12 KB（按 config 推算，见第 2 章）。
2. **表的字节表示是当下最值得做的优化。** 三篇训练后压缩都不需要重训：GateRQ 把 V4.1-Flash 的表显存从 23.6 GiB/卡降到 3.04 GiB/卡（E05）；Low-Bit N-Gram 省 46.7% 表内存、WikiText-2 PPL +1.11%（E06）；本轮新读的 Two-Bit CP 把整张表从 202.7 GB 降到 50.7 GB，输出 KL 0.0401，8×4k prefill 从 64.66 s 降到 13.27 s（E26）。代价都是新的行格式与解码 kernel。
3. **放置规则已经清楚，硬件方案不能照搬。** CXL 池化（E02）、CXL 分层（E03）、SSD 分层（E07）对昇腾不适用。可迁移的是 SlackTier 的“按每层预取窗口决定表放哪一层内存”（host 内存 212 → 34 GiB，TPOT 最多慢 1.4%）与 STAPLE 的取数工程形态（分组预取、热行缓存、与图捕获一起执行；E24）。
4. **“往表里写知识”是新出现的一线，结论偏否定。** E12、E19–E21 显示：行能写入、能复现，但换问法后严格 EM 为 0，覆盖率随事实数从 98.0% 掉到 12.7%，双跳不优于独立单跳；在 V4.1-Flash 上一阶写入没有打通。User as Engram 的每用户行覆盖（88 KB / 用户，间接问答 41% 对 7%）是唯一带服务数字的方案，但它靠串行改写常驻小表，与连续批处理和共享 host 表不兼容。
5. **架构侧的证据几乎都来自自训小模型。** 十余篇变体需要重训。与下一代最相关的两条：把 Engram 铺到更多层（E10、E18，每 token 读表量高一个量级）；把地址源换成隐状态或字节（E15、E17、E27，表可以跨 tokenizer / 跨模态复用，但不能再按 token 预取）。Youtu-VL 2.0 是检索到的第一个在技术报告里写明沿用 V4.1-Flash Engram 做法的第三方模型（E28）。

### 1.2 mHC：四条结论

1. **成本在访存，融合 kernel 是唯一的大头。** V4 的三 kernel 实现访存为 (4n+4)d，V4.1 的 Single-Pass Mega-mHC 降到 (2n+2)d（W01）。上游的 kernel 收益是 1.14–1.51×，端到端在 C32 下输出吞吐 +3.7–5.0%（W06）。昇腾仍是 torch 回退，每个站点的 20 次 Sinkhorn 是 Python 循环（W14）。一个量级参照：AMD 上把已是 Triton 融合的 mHC 接缝再换成单次 launch 的 HIP kernel，decode 每步只省约 1%（W08）；融合的收益上限取决于 mHC 在步长里的占比，昇腾上应先量这个占比。
2. **免重训的近似有两条线索，都还没在 V4.1-Flash 上验证。** 华为在 V4-Flash（0731）上把第 22–42 层的混合矩阵换成单位阵，C4 PPL +1.9%、六项均分不变（H05）；Birkhoff 几何给出迭代预算：20 次 Sinkhorn 只够约 7 层的视野（H24）。下一步是在 V4.1-Flash 权重上按站点统计单位阵偏差与 σ₂。
3. **参数化研究密集，方向一致：Sinkhorn 可以去掉，残差混合可能也能去掉。** 闭式双随机有 mHC-lite、KromHC、TBP-mHC、go-mHC、oHC、s²HC 等多种（H03、H12–H18）；SimpleHC、mHC-PEFT、Objective-Specialized 三篇发现把混合矩阵固定为单位阵后质量不降（H07、H20、H26）。它们全部需要重训，对现有权重不适用，决定的是下一代 mHC 站点的 kernel 长什么样。DepthBench 在 400M 自训模型上没有看到 mHC 随深度的一致收益（H31），是这一线里少见的负面证据。
4. **昇腾上的融合算子有三处来源可对照。** CANN 自带的 `mega_mhc`（按 Single-Pass 设计，Sinkhorn 仍是保留项）、DeepGEMM-Ascend（PR #24151）、cmHC 论文的 Ascend C Pre / Post 算子。最后一处给出了目前唯一一组昇腾上 mHC 算子的绝对延迟：910C 上 CANN 融合 mHC Pre 算子在 D = 2048 / 3584 / 7168、4096 token 时为 1,017.50 / 1,217.54 / 2,255.84 µs（H06）。

### 1.3 昇腾侧现在能排的六件事

| 顺序 | 事情 | 依据 |
|---|---|---|
| 1 | 把 MegaMHC 融合落地（RFC 第 1 步，PR #24151） | W13、W14：现状是 torch 回退，差距最大的一项 |
| 2 | 在 V4.1-Flash 权重上按站点统计 mHC 混合矩阵（单位阵偏差、σ₂），再决定是否做迭代削减或单位阵跳过 | H05、H24：免重训，但结论必须在本模型权重上重做 |
| 3 | 实测昇腾上第 1、14 层的预取窗口与大页 / RDMA 条件，对照 SlackTier 规则调整预取 | E04、W15 |
| 4 | 离线评估表的三种训练后量化（GateRQ、Low-Bit、Two-Bit CP），收益明确后再写 Ascend C 解码 kernel | E05、E06、E26 |
| 5 | 对照 STAPLE 检查 Engram 取数路径：分组预取、热行缓存、与 ACL Graph 的关系 | E24 |
| 6 | 把 mHC 的 post 乘子等硬编码常量参数化 | H25：Motif 3 一类模型会改它，只需常量参数化 |


## 2. 基线：V4.1-Flash 里的 Engram 与 mHC

两个模块在 V4.1-Flash 里的规格是后面所有卡片的参照。下表只列能在官方技术报告全文（arXiv:2609.19969 本地抽取，第 238–270、372–380 行）或 `config.json` 里找到的内容。

| 项目 | mHC（Single-Pass） | Engram 条件记忆 |
|---|---|---|
| 作用 | 取代残差连接：每个 token 维护 n 条残差流，读出混合 A、流间混合 B、写回 C 三个系数由当前残差预测 | 在 MoE 之外加第二条稀疏轴：N-gram 哈希查表读出向量，经门控注入残差流 |
| 规模 | n = 4（`hc_mult = 4`），Sinkhorn 20 次（`hc_sinkhorn_iters = 20`），`hc_eps = 1e-06`；每层两个站点（注意力后、FFN 后），目标模型一次前向 80 处，另有 3 个 DSpark 草稿块 | 196B 参数平分到第 1、14 层（从 0 计）两个模块；阶数 {2,3,4}，8 个哈希头，每阶总嵌入维度 2048；每头一张约 16M 行、大小互异的素数表 |
| 与前代的差别 | V4 是三个串行 kernel，访存 (4n+4)d；V4.1 把输入混合系数移位一个 block（改用 A_{l-1}），使每个 tile 可以立即同时做输入混合与系数预测，报告称质量下降可以忽略 | 沿用原论文设计，但**去掉了短因果卷积**；训练时不用 Adam，改用动量更新加 Sinkhorn 平衡 |
| 推理实现 | Mega-mHC：残差更新、输入混合、系数预测、pre-norm 与 FP8 转换融成一个 kernel；mHC 为 (3n+2)d，Single-Pass 为 (2n+2)d，达到 (n+1)d 读加 (n+1)d 写的理论下界 | 表与 K/V 投影都是 FP8；寻址只依赖输入 token，推理时从 host 内存经后台 RDMA 预取，第 1 个模块的预取与第 1 个 Transformer block 的计算重叠 |
| 训练实现 | 预训练仍用多 kernel 实现（移位只改变每个 block 用哪组系数） | 表按行切到专门的 Engram 并行组；取回的值与 scale 直接交给后面的 GEMM；RL rollout 时表常驻 GPU |
| 表的体量 | — | config 推算：768,022,850 行 × 256 维 = 196.6B 参数；FP8 数据 183.1 GiB，每行另带 8 个 E8M0 scale（264 B/行）时 188.8 GiB（与 vLLM-Ascend 文档 FAQ 一致） |

三点读表提示：

1. **mHC 的成本在访存，不在算力。** 融合与否相差的是残差状态被读写几遍；昇腾上目前是未融合的 torch 级实现（见 W14），这一项的差距比任何算法层面的改进都大。
2. **Engram 的瓶颈是时延窗口，不是容量。** 第 1 个模块的预取只能与第 1 个 block 的计算重叠；第 14 层的模块则有第 1 到第 13 层的计算时间可用。SlackTier 在发布版权重上实测的窗口是第 1 层约 0.3 ms、第 14 层约 9.3 ms（E04）。
3. **两个模块的“每 token 额外流量”都很小。** 按 config 推算，一个 token 两个模块共查 2 × 3 阶 × 8 头 = 48 行、每行 256 维，FP8 下约 12 KB（本报告推算）；对照全局 KV 的 890 B/token，表流量不是带宽问题，问题是几百微秒内能不能取到。


## 3. Engram 条件记忆：论文卡

Engram 卡按“离 V4.1-Flash 的距离”排列：E01–E05、E10 是雷达的主卡，E06–E09 在雷达里只是扩展池的一行，E11–E18 是上午扫描精读过但没进雷达的工作，E19 起是本次新读的。直接在真实 V4.1-Flash 权重上做实验的只有 E01（吞吐探针）、E04、E05、E06、E26，以及只复核了旧写入记录的 E19、E20；其余都是自训小模型或别家模型。


**速查表**

| ID | 标题 | 演进 | 价值 | 迁移 | 出处 |
|---|---|---|---|---|---|
| E01 | [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372) | 架构 / 训练 / 推理系统 | 算子 / 调度 / 量化 | 中 | 雷达 |
| E02 | [Pooling Engram Conditional Memory in Large Language Models using CXL](https://arxiv.org/abs/2603.10087) | 推理系统 | 通信 / 调度 / 服务化 | 不适用 | 雷达 |
| E03 | [Scaling Engram Inference with Tiered CXL Memory and Cross-Block Execution](https://arxiv.org/abs/2611.37738) | 推理系统 | 调度 / 算子 | 不适用 | 雷达 |
| E04 | [Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines](https://arxiv.org/abs/2611.13413) | 推理系统 | 调度 / 服务化 | 中 | 雷达 |
| E05 | [Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory in LLMs](https://arxiv.org/abs/2610.35985) | 推理系统 | 量化 / 调度 | 中 | 雷达 |
| E06 | [Low-Bit N-Gram Embeddings for Language Models](https://arxiv.org/abs/2610.31646) | 推理系统 | 量化 | 中 | 雷达扩展池 |
| E07 | [TF-Engram: A Train-Free Engram with SSD-Backed Memory for Large Language Models](https://arxiv.org/abs/2607.07388) | 架构 / 推理系统 | 调度 / 服务化 | 不适用 | 雷达扩展池 |
| E08 | [DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop](https://arxiv.org/abs/2610.36564) | 推理系统 | 量化 / 调度 | 不适用 | 雷达扩展池 |
| E09 | [Exploiting Native Hardware Heterogeneity: Custom GPSIMD Operators for Accelerating Emerging LLM Memory on AWS Trainium](https://arxiv.org/abs/2611.11820) | 推理系统 | 算子 | 不适用 | 雷达扩展池 |
| E10 | [Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings](https://arxiv.org/abs/2612.13575) | 架构 / 推理系统 | 调度 / 算子 | 高 | 雷达 |
| E11 | [Memory Grafting: Scaling Language Model Pre-training via Offline Conditional Memory](https://arxiv.org/abs/2605.20948) | 架构 / 训练 | 无 | 不适用 | 108 篇扫描 |
| E12 | [EngramEdit: Decoupled Knowledge Updates in LLMs through Conditional Memory](https://arxiv.org/abs/2610.10533) | 架构 / 推理系统 | 服务化 | 不适用 | 108 篇扫描 |
| E13 | [Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs](https://arxiv.org/abs/2606.08347) | 架构 / 训练 | 无 | 不适用 | 108 篇扫描 |
| E14 | [FactorEngram: Factorized N-gram Memory with Basis-Level Gating for Language Models](https://arxiv.org/abs/2609.35578) | 架构 / 训练 | 无 | 不适用 | 108 篇扫描 |
| E15 | [Tokenizer-Agnostic Engram Module](https://arxiv.org/abs/2607.29065) | 架构 / 训练 | 无 | 不适用 | 108 篇扫描 |
| E16 | [A Collision-Free Hot-Tier Extension for Engram-Style Conditional Memory: A Controlled Study of Training Dynamics](https://arxiv.org/abs/2601.16531) | 架构 / 训练 | 无 | 不适用 | 雷达扩展池 |
| E17 | [Lngram: N-gram Conditional Memory in Latent Space](https://arxiv.org/abs/2605.24869) | 架构 | 调度 / 算子 | 不适用 | 雷达扩展池 |
| E18 | [Chorus: Shared N-gram Embeddings with Layer-wise Adaptation](https://arxiv.org/abs/2611.23386) | 架构 | 无 | 不适用 | 108 篇扫描 |
| E19 | [Writability and the Pathway: A Controlled Study of Knowledge Injection into Addressed Memory](https://arxiv.org/abs/2610.21553) | 架构 / 训练 | 服务化 / 量化 | 不适用 | 本次新增 |
| E20 | [Atoms, Not Knowledge: What Production-Scale Addressed-Memory Writes Deposit](https://arxiv.org/abs/2610.25317) | 架构 / 训练 | 服务化 / 量化 | 不适用 | 本次新增 |
| E21 | [User as Engram: Internalizing Per-User Memory as Local Parametric Edits](https://arxiv.org/abs/2606.19172) | 架构 / 训练 / 推理系统 | 调度 / 服务化 | 高 | 本次新增 |
| E22 | [When to Adapt: Conditional Memory Adapters for Retention-Preserving Domain Specialization](https://arxiv.org/abs/2608.29327) | 架构 / 训练 | 算子 / 调度 | 不适用 | 本次新增 |
| E23 | [Memory Is Not Always Needed: Characterizing Conditional Memory in Scientific Reasoning](https://arxiv.org/abs/2608.23982) | 架构 / 训练 | 调度 | 不适用 | 本次新增 |
| E24 | [STAPLE: Static Sparse Upcycling of Pretrained Checkpoints via Embedding Modules](https://arxiv.org/abs/2610.12599) | 架构 / 训练 / 推理系统 | 调度 / 算子 / 服务化 | 中 | 本次新增 |
| E25 | [Does Engram Do Memory Retrieval in Autoregressive Image Generation?](https://arxiv.org/abs/2605.13179) | 架构 | 无 | 不适用 | 本次新增 |
| E26 | [N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language Models](https://arxiv.org/abs/2610.21810) | 架构 / 推理系统 | 量化 / 调度 / 算子 | 中 | 本次新增 |
| E27 | [Lngram v2: Latent N-Gram Memory with Balanced Binary Routing](https://arxiv.org/abs/2609.03426) | 架构 / 训练 / 推理系统 | 算子 / KV / 调度 | 高 | 本次新增 |
| E28 | [Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory](https://arxiv.org/abs/2611.40926) | 架构 / 训练 | 算子 / 通信 / 量化 | 不适用 | 本次新增 |

### MC-E01. [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372)
- **来源 / 日期**：论文（DeepSeek-AI 一手） · 2026-01-12 · Engram 原始论文
- **实验对象 / 平台**：自训 Dense 4B / 8B 骨干加 100B 参数的 Engram 层（未训练，只做吞吐探针）；推理实验在 NVIDIA H800 上用 nano-vLLM；训练与精度实验为 DeepSeek 内部栈。
- **摘要**：提出 conditional memory(条件记忆)作为 MoE 条件计算之外的"第二条稀疏轴", 用带 tokenizer 压缩、多头哈希、上下文门控、mHC 多分支融合的 N-gram 嵌入表(Engram)以 O(1) 查表替代早期层对静态模式的重建; 因寻址只依赖 token ID, 100B 参数的表可放主机内存经 PCIe 预取, 端到端吞吐损失 <3%。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子 / 调度 / 量化
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：中**。vLLM 已按这篇论文的设计接入 host 表与异步预取，模型侧不需要再改；vLLM-Ascend 的难点在大页、跨节点分片与第 1 层极短的预取窗口，而不是模型结构。
- **与前作的关系**：雷达已有（O4）；后面的 Engram 卡都以它为参照。

### MC-E02. [Pooling Engram Conditional Memory in Large Language Models using CXL](https://arxiv.org/abs/2603.10087)
- **来源 / 日期**：论文（预印本） · 2026-03-10
- **实验对象 / 平台**：两台服务器（每台 2× Xeon 6766E、2× NVIDIA L20、1 TiB 本地内存）加 XConn XC50256 CXL 交换机与 256 GB Samsung CXL 内存卡；软件为 SGLang。
- **摘要**：把 Engram 嵌入表从每机一份的 host DRAM 搬到由 CXL 交换机管理的共享内存池, 多机共享一份表; 由于 Engram 访问是 KB 级、细粒度、可预取的只读读取, CXL 的 load/store 语义比 RDMA(消息语义、小包低效)合适得多, 在 SGLang 中端到端吞吐接近 DRAM。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：通信 / 调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。昇腾平台没有 CXL load/store 语义，这套池化方案不能照搬。可借鉴的只有放置原则：表是只读、KB 级细粒度的访问，多实例共享一份即可，对应昇腾上的 host 共享表加 RDMA 路径。
- **与前作的关系**：雷达已有（P16）；上午扫描笔记 “ + SCAN + ”engram/2603.10087.md

### MC-E03. [Scaling Engram Inference with Tiered CXL Memory and Cross-Block Execution](https://arxiv.org/abs/2611.37738)
- **来源 / 日期**：论文（预印本） · 2026-11-27
- **实验对象 / 平台**：2× Xeon Platinum 8468V 加 1× A100-SXM4 80 GB，CXL 侧走 28 GB/s 的 ASIC 链路原型； decode 场景。
- **摘要**：FlexEngram 面向 decode, 把 Engram 嵌入按"所在 block 的访问窗口"分层放置(早的 Engram block 放 CXL-DRAM, 其余放更便宜的 CXL-PCM, 多实例共享一份), 并用**更早一层的隐状态**提前执行依赖隐状态的 Gate(与 Conv), 让它们与 backbone 后续 block 并行, 再把 delta 加回目标 block。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：调度 / 算子
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。CXL-PCM 分层介质不在昇腾路线图内。与硬件无关的两点是“按 block 的访问窗口分层放表”和“用更早一层的隐状态提前算 gate”，可映射到昇腾的 host / SSD 分层与多流预取。
- **与前作的关系**：雷达已有（P17）；上午扫描笔记 “ + SCAN + ”engram/2611.37738.md

### MC-E04. [Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines](https://arxiv.org/abs/2611.13413)
- **来源 / 日期**：论文（预印本，作者单位 Microsoft） · 2026-11-10
- **实验对象 / 平台**：发布版 DeepSeek-V4.1-Flash（1017 checkpoint）；一台 8× H200 节点用 4 张卡，1.8 TiB host 内存，最多 4 块 3.5 TB NVMe；SGLang 0.5.22。
- **摘要**：在发布版 V4.1-Flash 上实测两张 Engram 表的每层预取窗口(第 1 层约 0.3 ms, 第 14 层约 9.3 ms, 相差 30 倍), 提出"表可以放在任何读时延塞得进其消费层窗口的层级, 缓存只给窗口不够的层"这一放置规则, 并实现为 SGLang 的 SlackTier: 所有查找在 step 开始时发出, 第 1 层优先、GPU 行缓存在两层间平分, 路径全部包在 decode CUDA graph 内且与原 gather bit-exact; 第 14 层的表可无缓存放 NVMe, 两张表放 4 块 NVMe 时 TPOT 最多比原版 SGLang 慢 1.4%, host 内存从 212 GiB 降到 34 GiB。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。论文给出的是调度规则：表可以放在任何读时延塞得进其消费层窗口的层级。规则不依赖特定硬件，vLLM-Ascend 可先实测第 1 层与第 14 层的窗口，再对照改造 Engram 的多流预取。
- **与前作的关系**：雷达已有（P18）；上午扫描笔记 “ + SCAN + ”engram/2611.13413.md。这是在真实 V4.1-Flash 权重上做实验的少数几篇之一。

### MC-E05. [Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory in LLMs](https://arxiv.org/abs/2610.35985)
- **来源 / 日期**：论文（预印本） · 2026-10-26
- **实验对象 / 平台**：DeepSeek-V4.1-Flash（vLLM 服务，8 卡 TP8，eager 模式）与 Qwen（4 卡 TP4）；精度用 LM Evaluation Harness 测。
- **摘要**：Engram 的量化误差按门控(gate)加权, 而门控在频繁 n-gram 上小、在长尾实体的稀有 n-gram 上大, 所以"给高频行更多比特"的推荐系统惯例会适得其反; GateRQ 把每行存成最多 3 级 1-bit 残差码(TCQ), 第 1 级留在 GPU 用来算门控, 只对门控排名最高的查找再去 host 内存读更深的一级, 免训练地把 V4.1-Flash 的表显存从 23.6 GiB/卡降到 3.04 GiB/卡, vLLM 吞吐比 FP8 常驻高 11%–31%, PopQA 在 1.50 / 2.10 bits per lookup 下只掉约 1 / 0.2 个点。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：量化 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。结论与硬件无关：给高频行更多比特会适得其反，应按门控加权。上线需要自定义的多级残差码解码 kernel 和按排名分级的取数路径，vLLM 与 vLLM-Ascend 都没有现成实现；昇腾上可先做离线量化评估。
- **与前作的关系**：雷达已有（P19）；上午扫描笔记 “ + SCAN + ”engram/2610.35985.md

### MC-E06. [Low-Bit N-Gram Embeddings for Language Models](https://arxiv.org/abs/2610.31646)
- **来源 / 日期**：论文（预印本） · 2026-10-22
- **实验对象 / 平台**：已训练好的 DeepSeek-V4.1-Flash 做训练后量化，评测 WikiText-2 / PTB / C4 困惑度；硬件未说明；从零训练的小模型实验在 RTX 5090 上。
- **摘要**：把 n-gram embedding table 的每个分量换成"每表共享 codebook 中的 b-bit 索引 + 每行一个 16-bit scale"（b=1…5，Lloyd–Max codebook + error-fitted scale），对已训练好的模型做 post-training 量化：DeepSeek-V4.1-Flash 用 4/5/4-bit（bigram / trigram / four-gram）省 46.7% 表内存，WikiText-2 困惑度 +1.11%，PTB、C4 困惑度变化在 ±0.12% 内。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：量化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。训练后量化、不改模型结构，收益直接落在 host 内存与传输量上。需要共享 codebook 的解码 kernel，vLLM / vLLM-Ascend 目前都没有对应实现，属于“先评估收益、再决定是否写 kernel”的项。
- **与前作的关系**：雷达扩展池已有（A07，仅一行）；上午扫描笔记 “ + SCAN + ”engram_variants/2610.31646.md，本卡升为完整卡

### MC-E07. [TF-Engram: A Train-Free Engram with SSD-Backed Memory for Large Language Models](https://arxiv.org/abs/2607.07388)
- **来源 / 日期**：论文（预印本） · 2026-07-08
- **实验对象 / 平台**：单节点工作站（RTX 5090 32 GB、64 GB host 内存、516 GB SSD）；自研实现；对比参数量匹配的 LoRA。
- **摘要**：不用哈希压缩、不训练 backbone, 离线从语料挖掘短语、用冻结的语义编码器(Qwen3-Embedding)给每个短语生成独立向量, 表放在 GPU–DRAM–SSD 三级层次上, 解码时用倒数第 r 层的 early-exit 头预测下一 token 的候选短语并提前预取, 以掩盖 SSD 时延。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。它解决的是给现成模型外挂记忆，与 V4.1-Flash 已训练好的 Engram 表不是一回事。SSD 三级层次加 early-exit 预取的思路可参考，但不构成对 V4.1-Flash 的优化项。
- **与前作的关系**：雷达扩展池已有（A08）；上午扫描笔记 “ + SCAN + ”engram/2607.07388.md

### MC-E08. [DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop](https://arxiv.org/abs/2610.36564)
- **来源 / 日期**：论文（预印本） · 2026-10-27
- **实验对象 / 平台**：MacBook Air M4 / M3（24 GB 统一内存、1 TB 内置 SSD），MLX / Metal；把 748.5B 参数的 V4.1-Flash 转成 337.6 GiB 的混合低比特 checkpoint。
- **摘要**：把 748.5B 参数的 V4.1-Flash 转成 337.6 GiB 的混合低比特 checkpoint 放在 MacBook Air(24 GB 统一内存)的内置 SSD 上, 常驻权重只留 7.6 GiB, 路由专家与 Engram 行按需从 SSD 读进可复用的 GPU buffer, 单序列解码 0.21–0.72 tok/s(M4, 共享桌面)或 1.17–1.37 tok/s(M3)。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：量化 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。端侧单序列场景，目标是能跑而不是吞吐，对昇腾服务器路径没有可直接移植的代码。可作为“Engram 行按需从 SSD 读入”这种极端分层方式的参考上界。
- **与前作的关系**：雷达扩展池已有（A09）；上午扫描笔记 “ + SCAN + ”engram/2610.36564.md

### MC-E09. [Exploiting Native Hardware Heterogeneity: Custom GPSIMD Operators for Accelerating Emerging LLM Memory on AWS Trainium](https://arxiv.org/abs/2611.11820)
- **来源 / 日期**：论文（预印本） · 2026-11-09
- **实验对象 / 平台**：AWS Trainium 3 的 NeuronCore，把哈希与稀疏表检索写成 GPSIMD Engine 上的 C++ 算子；数字是单个 NeuronCore 的 kernel 级计时。
- **摘要**：在 AWS Trainium 3 上，把 Engram 里"不规则整数"的两步——64 位 n-gram 哈希与稀疏表检索——从 NKI 的内置路径（32 位分段模拟取模、"全部取回再乘掩码"的 gather）搬到 NeuronCore 自带的 GPSIMD Engine（8 个通用 SIMD 核）上的两个自定义 C++ 算子里：相对手写优化的 NKI 基线，decode 时哈希 1.79×、表检索最高 4.95×、整个 Engram 模块 prefill 1.14×、decode 1.05×（单个 NeuronCore 的 kernel 级计时）。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。可迁移的是方法而不是代码：Engram 的 n-gram 哈希与稀疏 gather 属于不规则整数操作，通用加速器的内置算子不擅长，需要写到向量单元上。昇腾上对应的是在 Vector Core 上写自定义算子。
- **与前作的关系**：雷达扩展池已有（A10）；上午扫描笔记 “ + SCAN + ”engram_variants/2611.11820.md

### MC-E10. [Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings](https://arxiv.org/abs/2612.13575)
- **来源 / 日期**：论文（预印本） · 2026-12-08
- **实验对象 / 平台**：质量实验在自训的 1B dense 等小模型上；效率原型在 vLLM 里，单张 H100，108B 的 FP8 表放 SSD、前面挂 26 GB DRAM page cache。
- **摘要**：N-gram PLE 把 Gemma 3n 的 Per-Layer Embedding 读出方式（每层用本层隐状态逐通道 gate）搬到几乎所有层，键改为"精确 unigram 槽 + 哈希 bigram / trigram"，并让所有层共用同一组哈希，使一个键在所有层的行连成一条记录；等参数下验证损失低于 Engram（1B dense：1.4760 对 1.4920），代价是每 token 读表量是 Engram 的十几倍（7.3 KB 对 0.5 KB）。作者在 vLLM 里做的原型表明：把 108B 的 FP8 表放在 SSD 上、前面挂 26 GB 的 DRAM page cache，单张 H100 上 prefill 吞吐只降 3.0%，decode 每步多 1.25–1.32 ms，而且这多出的时间几乎全是 62 个未融合读出层的 GPU 计算，I/O 被前两层完全遮住。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：调度 / 算子
- **DeepSeek 栈组件**：Engram
- **迁移成本：高**。需要重训，对现有 V4.1-Flash 权重不适用。它的意义在下一代：若 Engram 铺到几乎所有层，每 token 读表量高一个量级，引擎要提前留出 per-layer 表的抽象和相应的预取带宽。
- **与前作的关系**：雷达已有（P20，与 Chorus 合为一卡）；上午扫描笔记 “ + SCAN + ”engram_variants/2612.13575.md

### MC-E11. [Memory Grafting: Scaling Language Model Pre-training via Offline Conditional Memory](https://arxiv.org/abs/2605.20948)
- **来源 / 日期**：论文（预印本） · 2026-05-20 · NeurIPS 2026 poster
- **实验对象 / 平台**：0.92B / 2.8B 的 MoE 受体模型；训练在 A100 集群加 DeepSpeed；推理效率只有相对比值，硬件与 batch 未说明。
- **摘要**：不再让 Engram 表从零学, 而是离线跑一个大的"grafting model", 把高频 2/3/4-gram 的最后一个 token 的隐状态存成冻结的 bf16 精确匹配表(每层 3M 行 × 2048 维 ≈ 12 GB), 受体模型按 token id 做最长后缀精确查找 + 未命中时回落到哈希 Engram; 在 0.92B / 2.8B 的 MoE 受体上平均分比 MoE 基线高 0.21–1.91、比 vanilla Engram 高 0.80–1.95(Table 1–2), 推理吞吐为 MoE 基线的 0.95 倍(无绝对值、无硬件说明)。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：无
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。属于训练侧方法：离线建表，再训练受体模型，不改变推理引擎的接口。对 vLLM-Ascend 没有直接改动点。
- **与前作的关系**：雷达未收；上午扫描笔记 “ + SCAN + ”engram_wave2/2605.20948.md

### MC-E12. [EngramEdit: Decoupled Knowledge Updates in LLMs through Conditional Memory](https://arxiv.org/abs/2610.10533)
- **来源 / 日期**：论文（预印本） · 2026-10-07 · ICLR 2027 投稿（OpenReview，评审中）
- **实验对象 / 平台**：LongCat-Flash-Lite（68.5B MoE，其中 31.4B 参数在 N-gram 嵌入）；2× NVIDIA RTX PRO 6000；推理框架未说明，编辑的时延与显存未报告。
- **摘要**：把已训好的 N-gram 条件记忆当作"可编辑的知识接口": 先让模型对每条事实生成 4 个同义表达, 在记忆表示上加一个可学习扰动、只反传新事实的预测损失得到目标表示, 再把目标联合分配成对各 N-gram 嵌入的增量(对短 / 高频 N-gram 罚得更重), **原哈希表不动, 增量按精确 token 序列另存, 命中时相加**; 在 LongCat-Flash-Lite(68.5B MoE, 31.4B 在 N-gram 嵌入)上 2,000 次顺序编辑后 CounterFact Efficacy 99.5 / Generalization 97.0 / Specificity 85.2, 5,000 次编辑后通用任务平均 F1 保留 96% 以上; 没有任何推理时延 / 吞吐测量。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。实验对象不是 V4.1-Flash。做法是原哈希表不动、增量按精确 token 序列另存、命中时相加；若要用于 V4.1-Flash，引擎需要支持表外的增量层，vLLM 与 vLLM-Ascend 都没有这个接口。
- **与前作的关系**：雷达未收；上午扫描笔记 “ + SCAN + ”engram_wave2/2610.10533.md

### MC-E13. [Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs](https://arxiv.org/abs/2606.08347)
- **来源 / 日期**：论文（预印本） · 2026-06-06 · CoLoRAI 2026 poster
- **实验对象 / 平台**：9 / 18 层的小模型；训练用 4× A100 80 GB 或单张 L40S；没有推理时延与吞吐测量。
- **摘要**：提出 TN-gram(Tensorized Engram), 用 Canonical Polyadic(CP)分解的 N 个 token-position 因子矩阵 A_1..A_N ∈ R^{V×R} 代替 Engram 的"每阶每头一张哈希表", 让嵌套的 N-gram 共享隐向量、消除哈希碰撞; 在 9 / 18 层小模型上以更少的附加参数(19M vs 26M、48M vs 60M)追平或略优于 Engram; 全文没有推理时延/吞吐测量, 作者自认实现"尚未针对 wall-clock 速度优化"。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：无
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。需要从头训练，且与 V4.1-Flash 的哈希表权重不兼容；论文没有推理侧数据，引擎侧没有可评估的改动点。
- **与前作的关系**：雷达未收；上午扫描笔记 “ + SCAN + ”engram_wave2/2606.08347.md

### MC-E14. [FactorEngram: Factorized N-gram Memory with Basis-Level Gating for Language Models](https://arxiv.org/abs/2609.35578)
- **来源 / 日期**：论文（预印本） · 2026-09-28
- **实验对象 / 平台**：340M / 1B 的从零训练模型（百度）；全文没有 GPU 型号、推理成本与精度格式的描述。
- **摘要**：把 Engram 的"每个 N-gram 一个稠密嵌入 + 一个标量门"改成"哈希表里只存稀疏系数 + 全模块共享一本字典 D", 并用同一个字典算出逐基向量(s 维)的门, 在 340M / 1B 的从零训练模型上比作者自己复现的 Engram 主要赢在 8K NIAH; 全文没有任何推理成本、硬件或精度的内容。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：无
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。需要重训，且没有任何推理成本数据；对 V4.1-Flash 的引擎优化没有可落地项。
- **与前作的关系**：雷达未收；上午扫描笔记 “ + SCAN + ”engram_wave2/2609.35578.md

### MC-E15. [Tokenizer-Agnostic Engram Module](https://arxiv.org/abs/2607.29065)
- **来源 / 日期**：论文（预印本） · 2026-07-31
- **实验对象 / 平台**：SmolLM2-1.7B / Qwen2-7B / Qwen3.5-0.8B 上从零预训练，每个变体一个 8× H200 节点，Lightning + HuggingFace；没有推理成本测量。
- **摘要**：把 Engram 的"token-id 级 XOR 哈希"换成"字节级滚动多项式哈希", 让字节等价的 N-gram 在不同 tokenizer 下落到同一行, 并顺带加入 1-gram、让各阶共用一张嵌入表; 在 SmolLM2-1.7B / Qwen2-7B / Qwen3.5-0.8B 上从零预训练, 多项式哈希与 XOR 哈希质量相当, 且一个用 SmolLM2 tokenizer 的新模型能复用 cl100k_base tokenizer 模型训好的冻结 Engram 表; 没有任何推理成本测量。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：无
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。改的是寻址方式（字节级哈希），需要重训；对现有权重不适用。值得记下的一点是它让表可以跨 tokenizer 复用，这是模型演进层面的信息。
- **与前作的关系**：雷达未收；上午扫描笔记 “ + SCAN + ”engram_wave2/2607.29065.md

### MC-E16. [A Collision-Free Hot-Tier Extension for Engram-Style Conditional Memory: A Controlled Study of Training Dynamics](https://arxiv.org/abs/2601.16531)
- **来源 / 日期**：论文（预印本） · 2026-01-23
- **实验对象 / 平台**：严格等参数（313,567,232）的对照训练；128M 表参数的推理吞吐约 1910 → 1693 tok/s。
- **摘要**：给 Engram 加一个"无冲突热层"——对训练语料上最高频的 top-N n-gram 用 Minimal Perfect Hash Function（MPHF）建静态的无冲突索引，长尾仍走原来的多头哈希——在严格等参数（313,567,232）的对照下，验证损失没有显著改善（4.4799 ± 0.0123 对 4.4809 ± 0.0082），吞吐反而降 11–12%；分层评估还显示无冲突配置更早出现"热位置损失反超冷位置"的翻转。结论：冲突可能起隐式正则作用，瓶颈更可能在 gate 的 credit assignment。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：无
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。结论是负结果：无冲突热层没有改善质量，吞吐还降了。对引擎侧的含义是不要为“消除哈希冲突”做特殊索引。
- **与前作的关系**：雷达扩展池已有（A11）；上午扫描笔记 “ + SCAN + ”engram_variants/2601.16531.md

### MC-E17. [Lngram: N-gram Conditional Memory in Latent Space](https://arxiv.org/abs/2605.24869)
- **来源 / 日期**：论文（预印本） · 2026-05-24
- **实验对象 / 平台**：2B 总量 / 0.42B 激活的 MoE；推理在单张 H200 上，decode 每 token 慢 6.7%；无自定义 kernel。
- **摘要**：Lngram 不用 tokenizer ID 做键，而是把本层输入的隐状态经一个可学习投影后按符号位二值化（每 4 位打包成一个 16 值符号，1024 维得到 256 条"路由"），再在符号流上做精确的 2 / 3-gram 寻址——每条路由、每个阶都有一张覆盖全部组合的完整表，没有哈希、没有冲突；读出沿用 Engram 的按阶标量 gate 加宽度 4 的因果卷积，作为 attention 之前的残差分支。在 2B 总量的 MoE 上五项任务平均高于 Engram 基线（0.5288 对 0.5225），单张 H200 上 decode 每 token 慢 6.7%（23.256 对 21.798 ms），不引入随生成长度增长的 cache。代价是键依赖隐状态，地址无法在 forward 之前算出。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：调度 / 算子
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。需要重训，对现有权重不适用。对引擎有提示作用的是它的代价：键依赖隐状态，地址无法在前向之前算出，也就无法像 V4.1-Flash 的 Engram 那样提前预取。
- **与前作的关系**：雷达扩展池已有（A12）；上午扫描笔记 “ + SCAN + ”engram_variants/2605.24869.md

### MC-E18. [Chorus: Shared N-gram Embeddings with Layer-wise Adaptation](https://arxiv.org/abs/2611.23386)
- **来源 / 日期**：论文（预印本） · 2026-11-17
- **实验对象 / 平台**：20.7M 骨干的 9 层模型等小规模实验，RTX 5090；只有训练侧的时间与显存，没有推理时延或带宽测量。
- **摘要**：全网络只保留一组 n-gram 表（2 张 bigram、2 张 trigram 哈希表，行宽 d/4）加一张 token 表，每个位置只查一次、精炼一次得到 z_t，然后在输入端和所有偶数层的 attention value 里复用，各层用自己的逐通道 gate（由本层隐状态算出）和自己的投影来"按需读取"；在 20.7M 骨干的 9 层模型上，1.2B 的表就优于 Engram、FactorEngram 用 9.6B 表的质量（表小 87%）。全文没有任何推理时延或带宽测量。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：无
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。需要重训。它把 Engram 从“两处站点”改成“全网络一组表、各层按需读取”，方向上与下一代模型铺开 Engram 站点一致，但没有推理侧数据。
- **与前作的关系**：雷达只在 P20 的标题里提到；上午扫描笔记 “ + SCAN + ”engram_variants/2611.23386.md，本卡单列

### MC-E19. [Writability and the Pathway: A Controlled Study of Knowledge Injection into Addressed Memory](https://arxiv.org/abs/2610.21553)
- **来源 / 日期**：论文（预印本；Shibei Qiyuan AI、西安交通大学） · 2026-10-15
- **摘要**：向寻址记忆注入知识时该写哪些参数、能否迁移到新问法。在冻结 GPT-2 上外挂新初始化的记忆模块做 2×2 受控实验（只写行 / 行加共享 K/V 投影 × 有无输出锚定，2500 步、3 种子）：四臂都能 100% 复现训练补全，但换问法后严格 EM 全为 0，子串命中率为 5.3%（只写行）与 28.7%（加投影）；锚定把 KL 从 0.001663 降到 0.000816。生产规模部分只是复核旧记录：Qwen 上 132 个目标的首 token 全部排到第一；DeepSeek-V4.1-Flash 上 6 例 SPSA 写入一升一退，一阶写入路径没有打通。未开源；1 张 H100 80GB。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：服务化 / 量化
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。它说明写进表的行能被复现，却不等于模型能回答新问法；对 V4.1-Flash 的写入目前只有零阶（SPSA）的零星记录。推理引擎不需要改动，若要做行级编辑，缺的是训练侧的 FP8 表写回与梯度工具。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E1/2610.21553.md）

### MC-E20. [Atoms, Not Knowledge: What Production-Scale Addressed-Memory Writes Deposit](https://arxiv.org/abs/2610.25317)
- **来源 / 日期**：论文（预印本；Shibei Qiyuan AI、西安交通大学） · 2026-10-18
- **摘要**：追问写进寻址记忆的到底是可推理的知识还是惰性记录。冻结骨干、只在事实寻址到的行上训练残差（FP8 直通梯度或 SPSA）：固定预算下覆盖率从 98.0%（50 条事实）降到 12.7%（1,000 条）；双跳组合为 26%，与独立单跳基线约 25% 没有差别；把中间实体直接放进提示后双跳升到 54%。主证据来自自训的 124M–7B 模型与 Qwen3.8-Flash-Next-FP8；DeepSeek-V4.1-Flash 只复述了 3 条旧的 SPSA 写入记录。未开源，硬件未报告。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：服务化 / 量化
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。结论对服务形态有直接含义：每用户 / 每代理的记忆可以写成可寻址、可恢复的原子，但多跳推理要由系统层显式串联，不能指望表自己完成。推理框架不需要改动。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E1/2610.25317.md）

### MC-E21. [User as Engram: Internalizing Per-User Memory as Local Parametric Edits](https://arxiv.org/abs/2606.19172)
- **来源 / 日期**：论文（预印本；Pine AI） · 2026-06-17
- **摘要**：把每个用户的事实写成 Engram 表里少量行的覆盖，推理技能放在一个共享 LoRA 里。事实触发 N-gram 哈希到的约 16 行作为写入地址，用梯度优化求行值；服务时每个请求先写入该用户的行覆盖、前向、再恢复。行写入对无关文本几乎无影响（bpb +0.00005，LoRA 为 +1.784）；每用户 88 KB（LoRA 为 14.2 MB）；间接问答 41% 对 7%；服务 226 req/s、p50 4.4 ms，覆盖写入 0.03 ms。骨干须经过 Engram 预训练；只在自训的 178M–1.22B Mini-Engram（单张 RTX PRO 6000 Blackwell，bf16 小表）上验证，没有用 DeepSeek 权重。约 50 行 PyTorch 服务包装，已开源。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：高**。论文是串行地原地改写 GPU 上常驻的小表，与 vLLM 的连续批处理、vLLM-Ascend 的多实例共享 host 表不兼容：批处理多用户需要按序列叠加覆盖行，等于改 Engram 查表 kernel（论文自己写明没有做这项基准）；离线求行值需要反向传播，推理栈不具备。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E1/2606.19172.md）

### MC-E22. [When to Adapt: Conditional Memory Adapters for Retention-Preserving Domain Specialization](https://arxiv.org/abs/2608.29327)
- **来源 / 日期**：论文（Findings of EMNLP 2026；电子科技大学） · 2026-08-29
- **摘要**：把 Engram 改造成挂在冻结模型上的领域适配器：在 Qwen3 的第 1、3、7、15 层用 forward hook 外挂 Engram 式模块，只有全部 N-gram 命中“训练时访问过的桶”才放行，再经标量门控以 α=0.2 加到隐状态；只训表与投影 / 门控，约 154M 参数。Qwen3-4B 上 AG-News 85.14 → 87.93（LoRA r=32 为 90.15），域外平均保持 99.38%；Qwen3-8B 上 LegalBench 72.53 高于基座的 71.91，而 LoRA r=64 掉到 44.67。未用 DeepSeek 权重；Python 级哈希与查表，decode 开销 9–11%。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。面向本身没有 Engram 的骨干；V4.1-Flash 自带预训练好的 Engram，不存在外挂需求。它的开销数字来自未优化的 Python 哈希路径，不能当作 V4.1-Flash 上 Engram 开销的估计。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E1/2608.29327.md）

### MC-E23. [Memory Is Not Always Needed: Characterizing Conditional Memory in Scientific Reasoning](https://arxiv.org/abs/2608.23982)
- **来源 / 日期**：论文（预印本；湖州师范学院、阿里巴巴等） · 2026-08-25
- **摘要**：条件记忆对科学推理并非总有益。给 Qwen2.5-7B / Qwen3-8B 外挂 Engram-PEFT 适配器（注入第 1、14 或 1、18 层，每阶 8 头、约 113 万桶），按答案 / 步骤失败划分边界，再用两级路由决定是否启用记忆、启用哪些“层 ×（prefill / decode）”节点。Qwen3-8B 的 ERR 准确率 0.60 → 0.63；加入 LoRA 的记忆把 PQA 拉到 0.39，路由后保持 0.61。未用 DeepSeek 权重；PyTorch 实现，单卡 A800 / 4090D；没有任何时延或显存收益数据。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。路由器是按任务、按骨干用超参搜索标定的经验规则，只在外挂适配器上验证。V4.1-Flash 的 Engram 是预训练内生的模块，按请求关掉它没有质量保证，引擎侧没有对应改动点。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E1/2608.23982.md）

### MC-E24. [STAPLE: Static Sparse Upcycling of Pretrained Checkpoints via Embedding Modules](https://arxiv.org/abs/2610.12599)
- **来源 / 日期**：论文（预印本；CMU、Meta AI、Amazon 等） · 2026-10-08
- **摘要**：给预训练好的 FFN 并联一份零初始化的 token 索引嵌入表再续训，保留原有计算。表与优化器状态全部留在 host DRAM，GPU 侧只放 LFU 热行缓存（缓存约 5–6% 的词表、约 80% 命中）；prefill 去重后批量 H2D，decode 由 GPU 直读注册的 host 内存并纳入多流 CUDA graph。OLMo-2 1B 十项任务均值 44.39 → 45.59（Engram 式基线 44.77）；19.73 GB 的表卸载后，B200 上 decode 吞吐距 dense 1.5% 以内（B64：34.7K 对 35.2K tok/s）。需要 100B warmup 加 100B mid-training；未用 DeepSeek 权重；自研服务栈，已开源。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：调度 / 算子 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。可借鉴的是取数路径的工程形态：按层分组预取加迟同步、热行缓存、查表与模型执行一起进图捕获；对应 vLLM-Ascend 的 Engram 取数与 ACL Graph 路径。但它的表按单个 token ID 索引、服从 Zipf 分布，V4.1-Flash 是 3 阶 × 8 头哈希（每 token 每模块 24 行），“缓存 5–6% 得 80% 命中”的收益不能直接照搬（推断）。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E1/2610.12599.md）

### MC-E25. [Does Engram Do Memory Retrieval in Autoregressive Image Generation?](https://arxiv.org/abs/2605.13179)
- **来源 / 日期**：论文（预印本；香港中文大学、新加坡国立大学） · 2026-05-13
- **摘要**：检验 Engram 的收益是否真来自按 N-gram 内容寻址的检索。把 Engram 改成空间 N-gram 哈希加门控融合，挂在 177M 的类条件自回归图像生成器上：所有 Engram 变体的 FID 都差于纯 AR 基线 2.02；把门控夹到常数 g=0.10 时 FID 为 4.49，优于学习门控的 4.89，而 g=0 时是 115.09；给哈希换喂别的样本的 token，KL 差 < 0.11；把表冻结成噪声只差 ΔFID = 0.10。需从头训练；对象是自训视觉小模型，未用 DeepSeek 权重。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：无
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。这是机制层面的否定性证据：在这组视觉实验里，Engram 通路必要，却只被弱内容寻址地使用。对推理框架没有可落地项，也不能据此在 V4.1-Flash 上尝试跳过查表或近似门控。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E1/2605.13179.md）

### MC-E26. [N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language Models](https://arxiv.org/abs/2610.21810)
- **来源 / 日期**：论文（预印本；Dnotitia、KAIST） · 2026-10-15
- **摘要**：训练后压缩 N-gram 查表：每行存成共享的高斯格形码加 1 个 bf16 范数 scale，行记录独立可寻址且定长（DeepSeek 的 2-bit 为 66 B）；寻址函数、骨干与读出网络不变，无需重训，离线编码约 12 GPU 小时。在真实的 DeepSeek-V4.1-Flash 上，两层 Engram 表（768.0M 行 × 256，原始 FP8 为 264 B/行）由 202.7 GB 降到 50.7 GB，输出 KL 0.0401（2-bit 直接量化的 RTN 为 0.0688），40 项任务总分 79.9（原始 79.8）；4× H200 上表显存 50.7 → 12.7 GB/GPU，8×4k prefill 64.66 s → 13.27 s。另测 Qwen3.8-Flash-Next 与 LongCat-Flash-Lite；PyTorch + Triton 自研原型、eager 推理，未开源。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：量化 / 调度 / 算子
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。这是本轮对 V4.1-Flash 最直接可用的新结果：不改权重语义，只改行在内存里的字节表示。落地需要新的行格式与解码 kernel——vLLM 上游在表加载路径上加记录格式与解码算子，vLLM-Ascend 要重写一个 Ascend C 版的融合查表解码 kernel（论文实现是 Triton 且未开源）。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E2/2610.21810.md）

### MC-E27. [Lngram v2: Latent N-Gram Memory with Balanced Binary Routing](https://arxiv.org/abs/2609.03426)
- **来源 / 日期**：论文（预印本；北京邮电大学、快手） · 2026-09-03
- **摘要**：Engram 的“换地址源”变体：把隐状态投影成 R 路由 × M 位的二进制码，逐路由打包成符号并拼出 2/3-gram 的精确地址查表，因此与 tokenizer 无关、图文共用一套查表；每位阈值取上一步 logits 的中位数以均衡比特，训练用“翻转一位的反事实查表”估计路由梯度。不是 training-free：Keye30B 从同一基座续训 5000 步（约 5.24B token），模块放第 2、24 层，共 595M 参数、每 token 激活 25M，十项视觉语言评测均值 78.23 → 79.71。SGLang（8× H800、FP8 KV cache、CUDA graph）cached decode 每 token 时延 +2.4–2.9%，Megatron 训练步时间 +8.4%。未见开源链接。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子 / KV / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：高**。它不是 V4.1-Flash 所用的 Engram，需要模型侧续训才能使用；地址依赖当前层隐状态，现有“共享 host 表加按 token 预取”的路线对它不适用。落到 vLLM 要新增路由、打包、地址合成、gather、读出与短卷积 kernel，并在 KV cache 旁保存逐序列的码与卷积历史。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E2/2609.03426.md）

### MC-E28. [Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory](https://arxiv.org/abs/2611.40926)
- **来源 / 日期**：官方技术报告（Youtu Foundation Model Team；正文未写明公司归属） · 2026-11-30
- **摘要**：32B-A4B 的原生多模态 MoE（48 层，d = 2048；KDA 与门控 DSA 按 3:1 交错），是检索到的第一家在技术报告里写明沿用 V4.1-Flash Engram 做法的模型。Engram 只有一个模块，放第 2 层：bigram 加 trigram 经哈希各取一行，拼接后投影成 key / value，由解码器表示逐流门控，再经因果深度卷积写回四条残差流；表共 8.41B 参数，其中 8.39B 是 FP8（E4M3 加 E8M0 分块 scale）查找值，训练时按行分片在数据并行组、节点内只读副本查找，表更新沿用 V4.1-Flash 的 Momentum + Sinkhorn。共训 15.2T token；推理用 SGLang 单节点 8 卡，4K 文本 P90 TPOT 约 2.5 ms，没有单独报告 Engram 开销。四流残差用的是 Qwen3.8-Flash-Next 的 Gated Residual，不是 mHC；未开源。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子 / 通信 / 量化
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。权重与实现都拿不到，没有可落地的改动点。可参照的是三点事实：FP8 分块 scale 的表格式；导出路径保证服务时读到的表与训练前向逐位一致；多模态输入下视觉位置要置零并重置 N-gram 与短卷积状态。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/E2/2611.40926.md）

## 4. mHC 与残差连接：论文卡

mHC 卡分三类。H01、H02 是一手论文与前身；H04、H05、H06、H24、H31 对推理实现直接有用（Sinkhorn 的迭代预算、免重训的单位阵近似、昇腾上的融合算子结构、深度利用的受控基准）；H03、H07–H23、H25–H30、H32 是需要重训的参数化变体与竞争方案，价值在“下一代会用哪种约束”，而不是对现有权重的优化。


**速查表**

| ID | 标题 | 演进 | 价值 | 迁移 | 出处 |
|---|---|---|---|---|---|
| H01 | [Hyper-Connections](https://arxiv.org/abs/2409.19606) | 架构 / 训练 | 算子 | 不适用 | 雷达扩展池 |
| H02 | [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880) | 架构 / 训练 / 推理系统 | 算子 / 通信 | 高 | 雷达 |
| H03 | [mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations](https://arxiv.org/abs/2601.05732) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H04 | [Accelerating Birkhoff Projection for Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2606.07574) | 推理系统 | 算子 | 中 | 108 篇扫描 |
| H05 | [How Does mHC Use Its Residual Streams? Selective Routing and Near-Identity Mixing](https://arxiv.org/abs/2609.05309) | 推理系统 | 算子 | 低 | 108 篇扫描 |
| H06 | [cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction](https://arxiv.org/abs/2611.27193) | 架构 / 推理系统 | 算子 | 不适用 | 108 篇扫描 |
| H07 | [On the Design of Hyper-Connections: Simplification, Stability, and Scalability](https://arxiv.org/abs/2611.05984) | 架构 / 训练 / 推理系统 | 算子 | 不适用 | 108 篇扫描 |
| H08 | [xHC: Expanded Hyper-Connections](https://arxiv.org/abs/2607.14530) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H09 | [GHC:Expanding Residual Interfaces in Hyper-Connections](https://arxiv.org/abs/2611.31350) | 架构 / 推理系统 | 算子 | 不适用 | 108 篇扫描 |
| H10 | [TPHC: Improving Hyper-Connections with Tensor-Parallel Grouped Updates](https://arxiv.org/abs/2611.23026) | 架构 / 训练 | 通信 | 不适用 | 108 篇扫描 |
| H11 | [Multi-Stream Attention Residuals](https://arxiv.org/abs/2610.13630) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H12 | [oHC: Orthogonal Hyper-Connections on SO(4) via Quaternions](https://arxiv.org/abs/2609.02672) | 架构 / 训练 / 推理系统 | 算子 | 不适用 | 108 篇扫描 |
| H13 | [KromHC: Manifold-Constrained Hyper-Connections with Kronecker-Product Residual Matrices](https://arxiv.org/abs/2601.21579) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H14 | [JPmHC Dynamical Isometry via Orthogonal Hyper-Connections](https://arxiv.org/abs/2602.18308) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H15 | [Ablate and Rescue: A Causal Analysis of Residual Stream Hyper-Connections](https://arxiv.org/abs/2603.14833) | 架构 | 无 | 不适用 | 108 篇扫描 |
| H16 | [Spectral-Sphere-Constrained Hyper-Connections](https://arxiv.org/abs/2603.20896) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H17 | [go-$m$HC: Direct Parameterization of Manifold-Constrained Hyper-Connections via Generalized Orthostochastic Matrices](https://arxiv.org/abs/2604.02309) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H18 | [TBP-mHC: full expressivity for manifold-constrained hyper connections through transportation polytopes](https://arxiv.org/abs/2605.21724) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H19 | [Analyzing Stream Collapse in Hyper-Connections: From Diagnosis to Mitigation](https://arxiv.org/abs/2606.03483) | 架构 / 训练 | 无 | 不适用 | 108 篇扫描 |
| H20 | [Objective-Specialized Residual Streams in Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2611.24567) | 架构 / 训练 | 算子 | 不适用 | 108 篇扫描 |
| H21 | [Understanding the Effects of Hyper-Connections on Self-Attention Dynamics: A Bifurcation Analysis](https://arxiv.org/abs/2612.04435) | 架构 / 训练 | 无 | 不适用 | 108 篇扫描 |
| H22 | [HyperDFlash: Hyper-Connection-Aligned Block Speculative Decoding with Gated Residual Reduction](https://arxiv.org/abs/2606.26744) | 推理系统 | 算子 / 调度 | 中 | 雷达 |
| H23 | [DeepSeek-V4-Flash on AMD gfx90a: Correctness Recovery and Inference Performance Engineering](https://arxiv.org/abs/2609.15627) | 推理系统 | 算子 / 量化 | 中 | 雷达扩展池 |
| H24 | [The Birkhoff Geometry of Manifold-Constrained Hyper-Connections: Two Channels, Vertex Viscosity, and Sinkhorn as a Retraction](https://arxiv.org/abs/2610.06653) | 架构 / 训练 | 算子 | 低 | 本次新增 |
| H25 | [Motif 3: Technical Report](https://arxiv.org/abs/2608.09119) | 架构 / 训练 | 算子 / 量化 | 低 | 本次新增 |
| H26 | [Manifold-Constrained Hyper-Connections for Parameter-Efficient Finetuning](https://arxiv.org/abs/2607.18130) | 架构 / 训练 | 算子 | 不适用 | 本次新增 |
| H27 | [Frac-Connections: Fractional Extension of Hyper-Connections](https://arxiv.org/abs/2503.14125) | 架构 | 算子 | 不适用 | 本次新增 |
| H28 | [Hyperloop Transformers](https://arxiv.org/abs/2604.21254) | 架构 | 无 | 不适用 | 本次新增 |
| H29 | [Depth Memory](https://arxiv.org/abs/2610.18809) | 架构 / 训练 | 算子 | 不适用 | 本次新增 |
| H30 | [Latent Lattice Language Models](https://arxiv.org/abs/2611.21608) | 架构 | 算子 / KV | 不适用 | 本次新增 |
| H31 | [DepthBench: Measuring How Residual Connections Enable More Computational Depth](https://arxiv.org/abs/2609.32534) | 架构 / 训练 | 算子 | 不适用 | 本次新增 |
| H32 | [TEMPER: Tensorized Efficient Manifold-constrained Parameterization for Expressive Residual Routing](https://arxiv.org/abs/2608.07851) | 架构 / 训练 | 算子 | 不适用 | 本次新增 |

### MC-H01. [Hyper-Connections](https://arxiv.org/abs/2409.19606)
- **来源 / 日期**：论文（ByteDance Seed） · 2024-09-29 · ICLR 2025 poster
- **实验对象 / 平台**：OLMo / OLMoE 的训练配置与数据；硬件只写了 “8 GPUs”，型号未说明；PyTorch 参考实现，没有自定义 kernel。
- **摘要**：用一个 (n+1)×(n+1) 的可学习"超连接矩阵"取代残差连接——把隐状态扩成 n 份（depth-connection），并在 n 份之间做可学习的加权混合（width-connection），权重可以是静态参数，也可以按 token 动态预测（DHC）。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：无
- **迁移成本：不适用**。mHC 的前身，本身不是推理优化。它把隐状态扩成 n 份所带来的额外访存，正是后来 Mega-mHC 要融合掉的成本；vLLM / vLLM-Ascend 不需要为它单独做任何事。
- **与前作的关系**：雷达扩展池已有（A13）；上午扫描笔记 papers/v41-scan/notes/mhc_specdec/2409.19606.md

### MC-H02. [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)
- **来源 / 日期**：论文（DeepSeek-AI 一手） · 2025-12-31 · ICML 2026 spotlight
- **实验对象 / 平台**：27B 的 MoE 实验；训练开销 6.7% 的口径是内部大规模训练（V4 报告写明是 overlapped 1F1B 流水阶段的口径）；融合 kernel 用 TileLang 实现；硬件未说明。
- **摘要**：把 Hyper-Connections (HC) 的流间残差混合矩阵投影到双随机矩阵流形（Birkhoff polytope）上，恢复恒等映射 (identity mapping) 带来的数值稳定性，并用融合内核把 n=4 时的训练时间开销压到 6.7%。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子 / 通信
- **DeepSeek 栈组件**：mHC
- **迁移成本：高**。论文说明未融合时残差状态的读写约为普通残差的 n 倍，融合后读降到 (n+1)C、写降到 nC。引擎必须为每个 mHC 站点提供等价的融合 kernel，否则 decode 会退化成对 4 倍宽残差状态的多次读写；昇腾侧对应 PR #24151。
- **与前作的关系**：雷达已有（O5）；本卡补上访存口径与“混合不跨 token”这两条对推理实现有用的性质。

### MC-H03. [mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations](https://arxiv.org/abs/2601.05732)
- **来源 / 日期**：论文（预印本） · 2026-01-09 · ICLR 2026 Workshop GRaM poster
- **实验对象 / 平台**：nanoGPT 框架的 S / M / L 三档（约 45M / 0.12B / 0.36B 参数），10,000 步约 1.3B tokens；只测了训练吞吐（8× A100 80 GB）。
- **摘要**：用 Birkhoff–von Neumann 定理把 mHC 的残差矩阵 `H^res` 直接重参数化为 n! 个置换矩阵的凸组合，**完全去掉 Sinkhorn–Knopp（SK）迭代**，只需 native matmul + softmax，在小规模语言模型上 loss 与 mHC 持平。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。参数化与 V4.1-Flash 的 Sinkhorn 版权重不兼容，需要重训。对下一代有参考价值：若改用置换矩阵凸组合，推理端每个 mHC 站点只剩 matmul 加 softmax，不再需要 Sinkhorn kernel。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2a/2601.05732.md

### MC-H04. [Accelerating Birkhoff Projection for Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2606.07574)
- **来源 / 日期**：论文（预印本，作者单位中国人民大学） · 2026-05-26
- **实验对象 / 平台**：RTX 6000 Ada 上孤立的投影算子，对照 DeepSeek 的 TileLang Sinkhorn kernel；没有端到端模型延迟，也没有与 Single-Pass Mega-mHC 的对比；未在真实 mHC 权重上验证。
- **摘要**：把 mHC 的 4×4 Birkhoff 投影（20 次 Sinkhorn–Knopp，SK）换成一个 3 维无约束凸问题的 Newton 法 + warp 级 CUDA kernel，在 RTX 6000 Ada 上前向比 DeepSeek 的 TileLang SK kernel 快约 2.3–3.0 倍（归一化时间），大幅值输入下 marginal error 小几个数量级。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。不改模型参数化，原则上可用于现有权重。昇腾上 Single-Pass Mega-mHC 尚未接入，现在替换其中的 Sinkhorn 为时过早；等 #24151 落地后再评估 Sinkhorn 在融合 kernel 里的占比。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2a/2606.07574.md

### MC-H05. [How Does mHC Use Its Residual Streams? Selective Routing and Near-Identity Mixing](https://arxiv.org/abs/2609.05309)
- **来源 / 日期**：论文（预印本，作者均为华为） · 2026-09-04 · ICLR 2027 投稿（OpenReview，评审中）
- **实验对象 / 平台**：DeepSeek-V4-Flash（0731 checkpoint）的真前向插桩，PyTorch + HuggingFace Transformers 的 eager 模式；GPU 型号未说明；没有任何延迟、吞吐或访存数字。
- **摘要**：对 **DeepSeek-V4-Flash（0731 checkpoint）** 做真前向（true-forward）诊断：4 条残差流的读 / 写路由只用到约 2 条流，残差混合集中在前半网络——**把第 22–42 层的残差 mixer 换成单位阵，C4 PPL 只升 1.9%、六项基准均分不变**，从而可以在推理时省掉这些 site 的 Sinkhorn–Knopp 迭代。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：低**。免重训的推理期近似：对残差 mixer 接近单位阵的站点跳过投影与 Sinkhorn。它省的是计算而不是残差状态的读写；V4.1-Flash 是 20 层编码器加 20 层解码器，哪些站点可以跳过必须在其权重上重新统计。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2a/2609.05309.md。这是少数直接分析 DeepSeek 公开权重的工作之一。

### MC-H06. [cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction](https://arxiv.org/abs/2611.27193)
- **来源 / 日期**：论文（预印本；中国电信星辰 AGI Lab 等，作者中有一名华为作者） · 2026-11-20
- **实验对象 / 平台**：质量实验在 nanoGPT（8× H100）与 6B / 300B MoE 上；算子基准在 Ascend 910C server、CANN 9.1.0、Ascend C，对照 CANN 9.1.0 自带的融合 mHC 算子。
- **摘要**：指出 hyper-connections 有 under-mixing（残差矩阵贴着 Birkhoff 多面体的置换顶点）与 over-mixing（全部收缩到均匀重心）的 trade-off，提出 {c}mHC——在 **mHC-lite 的置换矩阵凸组合**上把前 K 层的置换基做几何收缩 `P' = λP + (1−λ)/(n−1)(11^T − P)`——并在 **Ascend 910C + CANN 9.1.0** 上给出 Pre/Post 两个 Ascend C 融合算子，Pre 前向比 CANN 自带的融合 mHC 算子快 1.93–3.82 倍。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。方法需要重训，且与 V4.1-Flash 的 Sinkhorn 版参数不兼容。可借用的是 Ascend C 的 Pre / Post 融合算子结构（cube 算投影、vector 做归约），以及 Table 10 给出的 CANN 融合 mHC Pre 算子延迟量级；论文只测了 B=1、S=4096 的类 prefill 形状。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2a/2611.27193.md。这是检索到的唯一一组昇腾上 mHC 算子的绝对延迟。

### MC-H07. [On the Design of Hyper-Connections: Simplification, Stability, and Scalability](https://arxiv.org/abs/2611.05984)
- **来源 / 日期**：论文（预印本） · 2026-11-04
- **实验对象 / 平台**：8 层 MoE（宽度 C = 1024 到 6144），BF16，序列长 8192，开 CUDA Graph；硬件型号未说明。
- **摘要**：通过拆解 HC 的读门控、写门控、残差混合三个部件，发现"有学习门控 + 恒等过渡"与"固定门控 + 无约束混合"各自就能达到 mHC 的质量，而 Sinkhorn 约束的混合几乎没有额外收益；据此提出 SimpleHC——**去掉残差混合**、让连续 K = 4 个 sublayer 的门控共享一次残差状态读取——把每个 sublayer 的逻辑激活访存从融合 mHC 的 18C 降到 9C，训练开销从约 7.0% 降到 2.4%。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训。它对下一代设计的提示是：Sinkhorn 约束的残差混合几乎没有额外收益，去掉后每个子层的逻辑激活访存从 18C 降到 9C；若下一代沿用这一结论，mHC 站点的推理成本会进一步下降。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2a/2611.05984.md

### MC-H08. [xHC: Expanded Hyper-Connections](https://arxiv.org/abs/2607.14530)
- **来源 / 日期**：论文（预印本） · 2026-07-16 · NeurIPS 2026 poster
- **实验对象 / 平台**：自训的 18B / 28B MoE，训练硬件未说明；另有 2K token 推理 prefill 上的融合 kernel 对比。
- **摘要**：诊断出 mHC 流数 N 超过 4 之后收益饱和的两个原因——每层只写回同一个输出向量（信息供给不足）、`H^res` 的生成成本随 N 三次增长——并提出 xHC：N = 16 条流、每层只更新 k = 4 条活跃流（读仍读全部 16 条），MLP 输出经 3 路因果深度卷积做"时间特征增强"后再写回；在 18B / 28B MoE 上比 mHC（N = 4）下游均分高 4.0 / 3.1 分。另给出 xHC-Flash 与融合 kernel，其自实现的 mHC（N = 4）融合 kernel 在 2K token 推理 prefill 上比 vanilla 慢 11.4%。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训。它把流数从 4 提到 16，意味着残差状态再宽 4 倍、访存压力更大；若下一代采用，昇腾上的融合 kernel 与片上缓存都要按 16 条流重新设计。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2a/2607.14530.md

### MC-H09. [GHC:Expanding Residual Interfaces in Hyper-Connections](https://arxiv.org/abs/2611.31350)
- **来源 / 日期**：论文（预印本） · 2026-11-23
- **实验对象 / 平台**：430M dense 模型（24 层，c = 1024）的 Pre-Norm / IHC / GHC 三种配置，单卡 H800（另有 8× H800），BF16；自写 Triton / CUDA 融合 kernel。
- **摘要**：指出 Hyper-Connections 即使有 n 条流，每个分支仍只读一个 c 维混合、写一个 c 维输出的"4→1 读、1→4 写"瓶颈，提出 Grouped Hyper-Connections——把每个分支沿 attention head / FFN 通道切成 r 组，每组读自己的流混合、各流用自己的权重汇总组输出；在 IHC（`H^res = I`，**无 Sinkhorn**）基础上改进质量，并给出 H800 上的推理延迟分解与融合 kernel。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训，且建立在残差混合恒等的 IHC 之上。它的 H800 推理延迟分解说明额外成本在哪里；分组读写会改变 mHC 站点的矩阵形状，对昇腾现有实现没有直接可移植的 kernel。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2a/2611.31350.md

### MC-H10. [TPHC: Improving Hyper-Connections with Tensor-Parallel Grouped Updates](https://arxiv.org/abs/2611.23026)
- **来源 / 日期**：论文（预印本，作者单位上海科技大学） · 2026-11-17
- **实验对象 / 平台**：TinyLlama-1.1B 训 100B tokens，128× H800；Llama-3.1-8B 只做效率测试；BF16，Sinkhorn 20 次迭代用 fp32。
- **摘要**：把每个 sublayer 按 **Megatron 张量并行（TP）的分片**切成 k 组，每组读自己的流混合、输出不再被 all-reduce 求和而是作为 k 个独立写回分量（`H^pre ∈ R^{k×N}`、`H^post ∈ R^{N×k}`），并用 xHC 的稀疏更新把映射生成成本压到 `O(kN²C + k³C)`；在 1.1B / 100B tokens 上比 mHC 的 val loss 低 0.7%–1.0%，8B 模型上比 mHC4 多 9% 训练时间。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：通信
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。针对 Megatron 张量并行下流混合的写回语义，属于训练侧；需要重训。对推理的含义是：mHC 系数依赖完整隐状态，TP 切分下系数投影之后的 all-reduce 语义要与训练一致，否则结果不对。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2a/2611.23026.md

### MC-H11. [Multi-Stream Attention Residuals](https://arxiv.org/abs/2610.13630)
- **来源 / 日期**：论文（预印本） · 2026-10-09
- **实验对象 / 平台**：DeepSeekMoE 风格骨干的 10B / 18B / 28B 自训模型；训练硬件未说明。
- **摘要**：提出 MSAR——把 AttnRes 的「沿深度的 softmax 检索」扩成多头：用多尺度因果深度卷积（kernel 4/8/12）把单流残差源即时展开成 m=4 条流，逐流做深度注意力，再用 mHC 风格的 \(\mathcal H^{\mathrm{pre}}\) 标量混合 fuse 成单流输入；在自训的 18B / 28B MoE 模型上，下游平均分高于 Vanilla、mHC、AttnRes。**它不是 mHC 的替换件，而是与 mHC 竞争的残差架构**，但其附录给出了 mHC 前向的显存访问成本表。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：无
- **迁移成本：不适用**。它是 mHC 的竞争方案而不是优化，需要重训。对引擎有用的只有附录里的 mHC 前向访存成本表，可作为核对 Mega-mHC 收益口径的第三方数据。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2610.13630.md

### MC-H12. [oHC: Orthogonal Hyper-Connections on SO(4) via Quaternions](https://arxiv.org/abs/2609.02672)
- **来源 / 日期**：论文（预印本） · 2026-09-02 · ICLR 2027 投稿（OpenReview，评审中）
- **实验对象 / 平台**：自训的 3.9B-A0.4B latent-MoE 模型（73B tokens）；kernel 计时在单张 H800 上。
- **摘要**：证明 mHC 的双随机混合「只能缩小流间差异、不能放大」(\(\sigma_{\min}(H)^2E_\perp(X)\le E_\perp(HX)\le E_\perp(X)\))，在训练好的 mHC 上流随深度同质化；于是把残差混合矩阵约束改为**旋转群 SO(n)**（oHC），在 n=4 时用一对单位四元数闭式参数化——无迭代、无矩阵求逆、不加参数，并有实测 kernel 时间。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训，约束从双随机换成旋转群，推理端不再有 Sinkhorn。它关于“双随机混合只能缩小流间差异”的证明，是理解 mHC 各站点混合矩阵趋向均匀的一种解释。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2609.02672.md

### MC-H13. [KromHC: Manifold-Constrained Hyper-Connections with Kronecker-Product Residual Matrices](https://arxiv.org/abs/2601.21579)
- **来源 / 日期**：论文（预印本） · 2026-01-29 · ICML 2026
- **实验对象 / 平台**：Nanochat 框架的 60M / 186M 模型，4 / 8× RTX PRO 6000；没有推理延迟或 kernel 级时间。
- **摘要**：把 \(\mathcal H^{\mathrm{res}}_l\) 参数化为若干小的双随机矩阵的 Kronecker 积（n=4 即两个 2×2 因子，每个因子是两个 2×2 置换矩阵的 softmax 凸组合），从而**精确双随机、无 Sinkhorn 迭代、纯 PyTorch、参数量 O(n²C)**；在 60M / 186M 的 Nanochat 模型上与 mHC、mHC-lite 持平或略好，且比纯 PyTorch 的 mHC 快约 19%。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训，且只在小模型上验证。工程上值得记的是它精确双随机、不需要 Sinkhorn、纯 PyTorch 就能比纯 PyTorch 的 mHC 快，说明 mHC 站点的开销主要来自投影迭代本身。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2601.21579.md

### MC-H14. [JPmHC Dynamical Isometry via Orthogonal Hyper-Connections](https://arxiv.org/abs/2602.18308)
- **来源 / 日期**：论文（预印本，作者单位 JP Morgan） · 2026-02-20
- **实验对象 / 平台**：7M 的 TRM 与 nano-GPT 级实验；ARC 两臂在 8× B200 192GB 上训练。
- **摘要**：用算子值自由概率（operator-valued free probability）算 HC 栈端到端 Jacobian 的奇异谱，证明「正双随机混合矩阵的乘积会把除 \(\mathbf1\) 外的所有方向收缩掉」（Theorem 1.2），据此把 mHC 的双随机混合器换成**正交群 O(n) 的 Cayley 像**（用不动点 Cayley 迭代实现，s=2），并给出「双随机混合器塌缩前可承受的训练预算」的闭式判据；实验只在 7M 的 TRM（ARC-AGI）与 nano-GPT 上做。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训。它给出的是“双随机混合器塌缩前可承受的训练预算”这类判据，面向训练扩展性；对推理侧没有可落地项。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2602.18308.md

### MC-H15. [Ablate and Rescue: A Causal Analysis of Residual Stream Hyper-Connections](https://arxiv.org/abs/2603.14833)
- **来源 / 日期**：论文（预印本，独立作者） · 2026-03-16 · Sci4DL 2026
- **实验对象 / 平台**：自训并开源的 781M 参数、4 条流的 mHC GPT-2；分析用 Pile-10k 与 CounterFact；没有任何推理延迟测量。
- **摘要**：自训并开源了一个 781M 参数的 4 流 mHC GPT-2 模型（huggingface.co/wgpeng/mhc-780m），用 CKA、activation patching 和「消融-救援（ablate-and-rescue）」因果实验分析四条残差流的功能分工，发现流之间存在冗余（0/2）与不对称（1/3）。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：无
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。纯分析工作。结论“4 条流之间存在冗余”支持在推理侧做流剪枝的设想，但论文没有给出任何剪枝后的质量或成本数据。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2603.14833.md

### MC-H16. [Spectral-Sphere-Constrained Hyper-Connections](https://arxiv.org/abs/2603.20896)
- **来源 / 日期**：论文（预印本） · 2026-03-21 · NeurIPS 2026 poster
- **实验对象 / 平台**：LitGPT 框架，0.6B 到 1.5B 模型从头训练，4× H200。
- **摘要**：指出双随机约束的三个毛病——学到的 \(\mathcal H^{\mathrm{res}}_l\) 退化到单位阵附近（identity degeneration）、次主导谱被压低（expressivity bottleneck）、SK 迭代不稳或置换参数化阶乘爆炸——并把约束换成「仿射约束下的谱范数球」\(\mathcal S_n=\{H\in\mathcal A_n:\|H\|_2=1\}\)，用 \(J+(\text{Helmert 基}\times\text{Cayley 正交阵})\,\Sigma\,(\cdots)^\top\) 的闭式 SVD 参数化精确实现；在 0.6B–1.5B 模型上略优于 mHC / mHC-lite / KromHC。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训。它把约束换成谱范数球并用闭式参数化实现，推理端不需要 Sinkhorn；对现有权重不适用。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2603.20896.md

### MC-H17. [go-$m$HC: Direct Parameterization of Manifold-Constrained Hyper-Connections via Generalized Orthostochastic Matrices](https://arxiv.org/abs/2604.02309)
- **来源 / 日期**：论文（预印本，独立作者） · 2026-04-02
- **实验对象 / 平台**：单张 RTX 4090，nanoGPT 改版，TinyStories；没有推理延迟实测，成本数字全是理论 FLOPs。
- **摘要**：用「广义正交随机（generalized s-orthostochastic）矩阵」给 Birkhoff 多面体做一个**闭式、精确、无迭代**的参数化：反对称矩阵 → Cayley 变换得到 ds×ds 正交阵 Q → 按 d×d 个 s×s 块取 \(\frac1s\|Q_{ij}\|_F^2\)，结果必为双随机阵；以此替换 mHC 里 \(\mathcal H^{\mathrm{res}}_l\) 的 20 次 Sinkhorn 投影。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训，且只在玩具规模上验证。它说明“闭式、精确、无迭代”的双随机参数化在原理上可行，对推理的含义同样是去掉 Sinkhorn。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2604.02309.md

### MC-H18. [TBP-mHC: full expressivity for manifold-constrained hyper connections through transportation polytopes](https://arxiv.org/abs/2605.21724)
- **来源 / 日期**：论文（预印本，独立作者） · 2026-05-20
- **实验对象 / 平台**：单节点 8 GPU（RTX 3090 / 5090 / PRO 6000 Blackwell），nanoGPT 改版；只有训练吞吐，没有推理延迟。
- **摘要**：把 Birkhoff 多面体看成运输多面体（transportation polytope）的特例，用 North-West Corner 式的贪心构造给出一个**精确、满表达力、只有 (n−1)² 个自由度、无迭代**的参数化 TBP（及其递归、可部分并行的 RTBP），替换 mHC 的 Sinkhorn 投影；在 6/12 层 nanoGPT 级模型上与 mHC、mHC-lite、KromHC 持平。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训。与 mHC-lite、go-mHC 同属“用闭式参数化替换 Sinkhorn”这一类，只在 nanoGPT 级模型上与 mHC 持平。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2605.21724.md

### MC-H19. [Analyzing Stream Collapse in Hyper-Connections: From Diagnosis to Mitigation](https://arxiv.org/abs/2606.03483)
- **来源 / 日期**：论文（预印本） · 2026-06-02 · ICML 2026 Workshop WSS poster
- **实验对象 / 平台**：nanoGPT M（约 0.12B）与 L（约 0.36B），约 1.3B tokens，NVIDIA H200。
- **摘要**：对训练好的 mHC / mHC-lite 小模型做「逐流」诊断，发现多残差流会塌缩成「一条主导流」：早期之后残差混合矩阵接近单位阵、读写都集中在 s2；提出在嵌入展开处加可学习的逐流对角缩放 LSS（Learned Stream Scaling）来打破对称、缓解塌缩并略降 PPL。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：无
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训。它观察到的“残差混合矩阵接近单位阵、读写集中在少数流”与华为在 V4-Flash 上的诊断方向一致，为推理期近似提供了旁证，但本身没有系统侧数据。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2606.03483.md

### MC-H20. [Objective-Specialized Residual Streams in Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2611.24567)
- **来源 / 日期**：论文（预印本，作者均为 Capital One） · 2026-11-18 · ACL ARR 2026 October
- **实验对象 / 平台**：在预训练 ModernBERT 上外挂 n=2 或 4 条流的 mHC 并微调（2× H100）；13 个 BEIR 数据集。
- **摘要**：在预训练 ModernBERT 上「外挂」标准 mHC（n=2 或 4 条流），把稀疏（lexical）与稠密（semantic）两个检索目标分别分配给不相交的流组；目标特化在 13 个 BEIR 数据集上一致优于不特化的 mHC，且把残差混合矩阵固定为单位阵后收益仍在——收益来自逐目标的读/写路由而非跨流混合。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要微调，对象不是 DeepSeek 模型。值得记的结论是“把残差混合矩阵固定为单位阵后收益仍在”，与 SimpleHC 同向：mHC 的收益主要来自读写路由，而不是跨流混合。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2611.24567.md

### MC-H21. [Understanding the Effects of Hyper-Connections on Self-Attention Dynamics: A Bifurcation Analysis](https://arxiv.org/abs/2612.04435)
- **来源 / 日期**：论文（预印本） · 2026-12-02 · NeurIPS 2026 poster
- **实验对象 / 平台**：理论分析加 2× H200 上的小规模实验；没有任何推理数据。
- **摘要**：把「带静态 Hyper-Connection 的自注意力」写成连续深度 ODE，证明 HC 系数使零不动点（表示塌缩态）的双曲性可调，从而可做分岔分析：1 流情形有闭式阈值 \(h_1^*=1-\gamma^{(1)}/m\)，越过它发生 pitchfork 分岔（Theorem 4.4）；2 流情形有静态与振荡两类稳定性边界（Theorem 5.4）。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：无
- **DeepSeek 栈组件**：无
- **迁移成本：不适用**。面向训练动力学的理论工作，对推理引擎没有可落地项；对象是不带动态门控的静态 Hyper-Connections。
- **与前作的关系**：雷达未收；上午扫描笔记 papers/v41-scan/notes/mhc_wave2b/2612.04435.md

### MC-H22. [HyperDFlash: Hyper-Connection-Aligned Block Speculative Decoding with Gated Residual Reduction](https://arxiv.org/abs/2606.26744)
- **来源 / 日期**：论文（预印本） · 2026-06-25
- **实验对象 / 平台**：DeepSeek-V4 上的块并行草稿器；推理在 vLLM 上进行，GPU 与并发数未说明（训练用 H20）。
- **摘要**：把 DFlash 式的块并行草稿器适配到 DeepSeek-V4 的 HC/mHC 残差流上——用目标模型 LM head 之前"折叠前"的多路残差作为条件信号，并用继承自目标 `hc_head` 权重的门控约简器把 m 路残差折叠成一路，再配上前两个位置的 LM-head KL 蒸馏。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：mHC / DSpark
- **迁移成本：中**。思路是把目标模型折叠前的多路残差作为草稿器的条件信号。V4.1-Flash 的 DSpark 草稿块同样跑在 mHC 上，但草稿模型要重新训练，引擎侧只是多读一份残差状态。
- **与前作的关系**：雷达已有（P21）；上午扫描笔记 papers/v41-scan/notes/mhc_specdec/2606.26744.md

### MC-H23. [DeepSeek-V4-Flash on AMD gfx90a: Correctness Recovery and Inference Performance Engineering](https://arxiv.org/abs/2609.15627)
- **来源 / 日期**：论文（预印本） · 2026-09-14
- **实验对象 / 平台**：8 个 AMD MI250 GCD（gfx90a / CDNA2），SGLang，TP8 / EP1 跑 DeepSeek-V4-Flash。
- **摘要**：在 8 个 AMD MI250 GCD（gfx90a / CDNA2）上用 SGLang 跑通 DeepSeek-V4-Flash：先修复一串静默的正确性错误（FP4 权重的 W2 输出列置换、E8M0 scale 布局、attention sink 的 TP 映射、mHC FP32 系数、indexer 并列分数等），再做 prefill / decode 的性能工程；最终 TP8/EP1 下 native decode 为 C1 88.63、C64 1327.10 resident tok/s，C16 prefill 在约 8K / 16K / 32K 输入下为 10413.87 / 10263.02 / 9966.84 input tok/s。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 量化
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。它是非 NVIDIA 平台移植的一面镜子：论文把“mHC 系数在任何边界都可用低精度或融合计算”列为需要纠正的错误，并在未融合的 prefill 边界保留 FP32 系数。昇腾上写 mHC kernel 时，系数精度与边界要对齐训练语义。
- **与前作的关系**：雷达扩展池已有（A25）；上午扫描笔记 papers/v41-scan/notes/serving_platform/2609.15627.md，本卡只取其中与 mHC 相关的事实

### MC-H24. [The Birkhoff Geometry of Manifold-Constrained Hyper-Connections: Two Channels, Vertex Viscosity, and Sinkhorn as a Retraction](https://arxiv.org/abs/2610.06653)
- **来源 / 日期**：论文（预印本；UNSW、UT Austin、香港城市大学） · 2026-10-05
- **摘要**：给 mHC 的 Birkhoff 约束一套几何解释：双随机混合把流分成均值通道与差分通道，均值通道增益恒为 1（在这一路上 mHC 就是普通残差网络），差分通道每层按 σ₂(H) 收缩，所以 n 倍宽度只是视野 τ = 1/(1−σ₂) 的渐消记忆；非负混合里只有置换不会坍缩。Sinkhorn 的局部收敛因子是 σ₂²；合成矩阵实测（n=4，CPU）：列和误差 10⁻³ 所需的扫描数随视野线性增长，τ = 5 / 10 / 50 分别需要 13 / 23 / 81 次，固定 20 次只够 τ ≲ 7。不提出新架构、不训练模型；对象是随机 logit 的合成 4×4 矩阵，不是 DeepSeek 权重。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：低**。可借用的是两个能在真实权重上离线计算的诊断量：σ₂(H_l) 与最终列和误差。若多数站点的视野很短，推理时就可以按层削减 Sinkhorn 迭代；改动在 Python 层（vLLM-Ascend 的 `_mhc_pre_npu` 原样透传迭代次数），不需要新 kernel。但每层的迭代数必须先用 V4.1-Flash 权重的统计确定，论文没有做。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/H1/2610.06653.md）

### MC-H25. [Motif 3: Technical Report](https://arxiv.org/abs/2608.09119)
- **来源 / 日期**：官方技术报告（第三方厂商 Motif Technologies） · 2026-08-10
- **摘要**：314B-A13B 的 MoE 技术报告（53 层，约 12.5T token），采用了 modified mHC。与原版（n=4）唯一的差别是 post-mapping 乘子在预训练中从 2 退火到 1：大于 1 的映射值会逐块反复放大子层输出、累积激活离群值。mHC 的投影与 Sinkhorn 迭代都用 FP32，mHC 的 apply 改写成逐元素乘与乘加两种形式，用 Triton kernel 加 full-graph torch.compile 融合。没有消融数据，退火调度与 Sinkhorn 迭代次数未披露，也没有 mHC 的推理侧实测；对象是自训的 Motif 3 权重。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子 / 量化
- **DeepSeek 栈组件**：mHC
- **迁移成本：低**。这个改动在 vLLM 里对应一个硬编码常量（`models/deepseek_v41/nvidia/model.py` 第 391 行的 `hc_post_alpha = 2.0`，经第 449 行传入 kernel）。服务按此方式训练的模型只需把常量参数化，不需要新 kernel；要把退火用于 V4.1-Flash 则必须重训。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/H1/2608.09119.md）

### MC-H26. [Manifold-Constrained Hyper-Connections for Parameter-Efficient Finetuning](https://arxiv.org/abs/2607.18130)
- **来源 / 日期**：论文（预印本；AXIOM workshop 2026） · 2026-07-20
- **摘要**：把 mHC 改作冻结骨干的参数高效微调模块：在每个子层外包 n 条流的读入、写出与残差混合，初始化与原残差等价。OLMo-2-1B 上，微调后残差混合矩阵自发趋近单位阵；固定为单位阵在各种 n 下都降低测试损失并省参数，动态 KromHC（n=4）用 341 万参数把测试损失从 2.00 降到 1.35。代价是残差状态扩成 (B, T, n, d)：7B 微调 20,000 步，n 从 2 到 4 使耗时从 37.8 h 升到 48.8 h，且路由不能像 LoRA 那样在推理时合并。未在 DeepSeek 权重上验证；未融合的 PyTorch 实现，已开源。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。它面向“单流预训练模型加冻结骨干微调”，与 V4.1-Flash 以 n=4 预训练的情形不同；把混合矩阵置为单位阵必须重训读写向量。可记下的是一条与华为诊断一致的观察：混合矩阵在训练后趋近单位阵，读入 / 写出路由才是关键。
- **与前作的关系**：本次新增（上午扫描只列了题名；精读笔记 papers/mem-scan/notes/read/H1/2607.18130.md）

### MC-H27. [Frac-Connections: Fractional Extension of Hyper-Connections](https://arxiv.org/abs/2503.14125)
- **来源 / 日期**：论文（预印本；ByteDance Seed） · 2025-03-18
- **摘要**：把 Hyper-Connections 的扩展率推广到 n < 1：不复制加宽隐状态，而是把 d 维隐状态切成 m = 1/n 段、在片段间学习连接权重，动机是 HC 加宽隐状态会增加访存。访存上只有定性论述，没有显存或时延实测；实测的是参数与 FLOP（DFC×4 使 OLMoE-1B-7B 前向 FLOP 只增 0.056%）。OLMoE-7B（3T token）训练损失降 0.012、下游均分 68.30 → 68.65，但动态 HC×4 收敛明显更快。需预训练；对象是自训的 OLMoE / OLMo2 模型；纯 PyTorch，无代码链接。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：无
- **迁移成本：不适用**。它是 HC 家族里“省访存”的旁支，与 mHC（n=4 加双随机约束）方向相反，必须从预训练起采用；对现有 V4.1-Flash 权重和引擎都没有可落地项。
- **与前作的关系**：本次新增（上午扫描只列了题名；精读笔记 papers/mem-scan/notes/read/H1/2503.14125.md）

### MC-H28. [Hyperloop Transformers](https://arxiv.org/abs/2604.21254)
- **来源 / 日期**：论文（预印本；MIT） · 2026-04-23
- **摘要**：面向端侧显存受限的场景：只循环中间块，并且只在每次循环之后施加一次 mHC 式超连接，流间混合矩阵由 Sinkhorn 双随机矩阵换成对角 sigmoid 矩阵。自训 240M / 1B / 2B 模型（循环版参数约一半）：240M 档 PPL 14.40，优于 Transformer 的 14.65 与 mHC 基线的 14.55；8× H100 上训练吞吐 750K tokens/s（Transformer 786K，朴素 PyTorch 的 mHC 基线 514K）。需从头训练；纯 PyTorch + torch.compile，未开源。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：无
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。它是借鉴并简化 mHC 的新架构，与优化 V4.1-Flash 现有的 mHC 路径无关。两条旁证有用：朴素 PyTorch 实现的 mHC 训练吞吐只有 Transformer 的六成左右；在每次前向只有 3 处超连接的循环块里，对角混合优于 Sinkhorn 与单位阵。
- **与前作的关系**：本次新增（上午扫描只列了题名；精读笔记 papers/mem-scan/notes/read/H2/2604.21254.md）

### MC-H29. [Depth Memory](https://arxiv.org/abs/2610.18809)
- **来源 / 日期**：论文（预印本；ELLIS Institute Tübingen、MPI 智能系统研究所等） · 2026-10-13
- **摘要**：把 PreLN、mHC、AttnRes 统一成“沿深度对流做读写”的框架（mHC 是固定大小的扩展残差流），并提出 LDM：在残差流之外再维护逐 token 的矩阵记忆流与逆协方差流，用递归最小二乘求深度回归的精确解。自训 400M（50B tokens）与 1.5B（100B tokens）模型上，LDM 的验证 PPL 为 12.08 / 9.15，低于 mHC 的 12.23 / 9.25；B200 上 LDM 的训练吞吐高于 mHC，decode 两者接近。需从头预训练；没有使用 DeepSeek 权重，但用 DeepSeek 官方 TileKernels 复现 mHC 作基线；代码与 checkpoint 已给出链接。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。LDM 是要从头预训练的新架构，对现有 mHC 路径没有改动点。可低成本借用的是它对 mHC 的第三方测量与实现细节转述（4 条流、20 次 Sinkhorn、分块重计算、FP32 控制器参数加 BF16 残差流），可用来核对实现语义。
- **与前作的关系**：本次新增（上午扫描只列了题名；精读笔记 papers/mem-scan/notes/read/H2/2610.18809.md）

### MC-H30. [Latent Lattice Language Models](https://arxiv.org/abs/2611.21608)
- **来源 / 日期**：论文（预印本；MIT CSAIL、Adobe） · 2026-11-16
- **摘要**：在每层加一条沿时间循环的水平潜流（仿射更新，训练用并行 scan），读出经 FiLM 调制本层的 Q / K / V 与 MLP；K/V 在调制后才写入，所以 KV 条目数不变。自训 400M 模型、FineWeb-Edu 20B tokens：PPL 从 15.41 降到 14.40，估计推理算力 0.72 对 0.71 GFLOP/token；三遍 Jacobi 可到 14.03，但要 1.85 GFLOP/token。需从头训练；全部是自训的 400M–600M 小模型，mHC 只是对照基线；未见代码仓库链接。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：算子 / KV
- **DeepSeek 栈组件**：无
- **迁移成本：不适用**。它与 mHC 是正交的两条轴：mHC 改同一 token 内沿深度的流混合，Lattice 加的是跨 token 持久、逐层的水平状态。对现有 mHC 路径没有改动点；若将来服务这类模型，需要固定尺寸状态的缓存管理与 scan / FiLM kernel。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/H2/2611.21608.md）

### MC-H31. [DepthBench: Measuring How Residual Connections Enable More Computational Depth](https://arxiv.org/abs/2609.32534)
- **来源 / 日期**：论文（预印本；ELLIS Institute Tübingen、MPI 智能系统研究所等） · 2026-09-26
- **摘要**：一个受控基准：固定总参数（约 400M）与训练配方，只改宽深比（7 种形状），比较 10 种残差设计（各扫学习率）。结果只有 HC 与 Full AttnRes 把更深的架构变成更低的损失：从 L=16 到 L=32，Pre-LN 的验证损失 2.759 → 2.782（变差），HC 为 2.729 → 2.699；mHC 最好在 L=24，随深度没有一致收益，残差映射的有效秩只有 1.44–1.65。附录的 FLOP 账把 mHC（m=4）的额外开销记为 480·T·d·L，主导项是路由投影而不是 Sinkhorn 迭代。全部是自训小模型（8B tokens），需重训；prefill 开销只在 A100 上实测（序列长 4096、batch 8）；基于 OLMo-core，已开源。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。这是训练侧的受控基准，不提供推理实现，对 vLLM / vLLM-Ascend 没有可直接落地的改动点。两点可用：FLOP 账说明 mHC 站点里值得优先融合的是路由投影；“复合残差映射有效秩低”若要在推理侧支撑减流数或减迭代的近似，必须先在 V4.1-Flash 真实权重上重做这个诊断。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/H3/2609.32534.md）

### MC-H32. [TEMPER: Tensorized Efficient Manifold-constrained Parameterization for Expressive Residual Routing](https://arxiv.org/abs/2608.07851)
- **来源 / 日期**：论文（预印本；Imperial College London） · 2026-08-08
- **摘要**：mHC 的 pre 聚合、残差混合、post 分配三个路由生成器是稠密矩阵，参数随流数 n 三次增长。TEMPER 把它们看成“输入流 × 特征 × 输出流”的张量，用 CP 或 Tucker 分解做低秩参数化，路由接口与 Sinkhorn 双随机混合不变：参数增长由 O(n³) 降为 O(n)；n=8 时额外参数 1.93M（mHC 为 11.95M，少 84%），CORE 0.206 对 0.195。需从头训练；对象是自训的 nanochat 小模型（12 层，d=768，4× A100），不涉及 DeepSeek 权重；没有推理时延或访存数字。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。需要重训的参数化方法，V4.1-Flash 已有的稠密投影权重无法直接套用；n=4 时每个连接器的生成器权重只有 96d 个，对 552B 骨干的参数量没有意义。可记的线索是：稠密路由生成器对路由是过参数化的（CP 秩取 2–32，CORE 只在 0.184–0.189 间变化）。
- **与前作的关系**：本次新增（精读笔记 papers/mem-scan/notes/read/H3/2608.07851.md）

## 5. 工程条目：官方资料、vLLM、vLLM-Ascend 与其他引擎

工程条目分四组：DeepSeek 官方资料（W01–W05）、vLLM 上游（W06–W12）、vLLM-Ascend（W13–W16）、其他引擎（W17–W18）。雷达或上午的扫描已经读过的页面不重复读取，直接沿用并在“核实方式”里注明；本次新读的是 vLLM 的几个 mHC PR 页面（W06–W08）和本机源码（W10、W14、W15）。


**速查表**

| ID | 标题 | 演进 | 价值 | 迁移 | 出处 |
|---|---|---|---|---|---|
| W01 | [DeepSeek-V4.1-Flash 技术报告 §2.4.1（Single-Pass mHC）、§2.4.2 与 §3.1.3（Engram）](https://arxiv.org/abs/2609.19969) | 架构 / 训练 / 推理系统 | 算子 / 调度 / 量化 / 通信 | 高 | 雷达 |
| W02 | [DeepGEMM / DeepGEMM-Ascend：Mega mHC 与 Mega Gate 的算子来源](https://github.com/deepseek-ai/DeepGEMM) | 推理系统 / 训练 | 算子 / 通信 / 量化 | 高 | 雷达 |
| W03 | [TileKernels：Engram gating 与 mHC Sinkhorn 的 TileLang 参考实现（声明支持 Ascend 950）](https://github.com/deepseek-ai/TileKernels) | 推理系统 / 训练 | 算子 | 中 | 雷达 |
| W04 | [DeepInfer：DeepSeek 生产推理框架（Engram 独立并行组 ENP 与 RDMA 预取）](https://github.com/deepseek-ai/DeepInfer) | 推理系统 | 调度 / 通信 / 服务化 | 中 | 雷达 |
| W05 | [DeepEP EPv2 与 DeepEP-Ascend：新增 zero-SM 的 Engram 原语](https://github.com/deepseek-ai/DeepEP) | 推理系统 / 训练 | 通信 / 调度 | 高 | 雷达 |
| W06 | [vLLM PR #56962：Integrate Mega-mHC from DeepGEMM for DeepSeek V4.1](https://github.com/vllm-project/vllm/pull/56962) | 推理系统 | 算子 | 高 | 雷达 |
| W07 | [vLLM 里 mHC 的另外三条线：系数多流重叠（#57603）、与 TP all-reduce 融合（#57643）、Overlap 原型（#56611，已关闭）](https://github.com/vllm-project/vllm/pull/57603) | 推理系统 | 算子 / 通信 | 高 | 108 篇扫描 |
| W08 | [vLLM 的两例非 SM100 路径：ROCm 单次 launch 的 HIP Mega-MHC（#65992）与 SM90 的 BF16x3 mHC prenorm 草稿（#60777）](https://github.com/vllm-project/vllm/pull/65992) | 推理系统 | 算子 | 不适用 | 108 篇扫描 |
| W09 | [vLLM 的 Engram 主线：异步预取、同机 DP 共享 host 表、透明大页与 2 MB 页（#56512 / #57651 / #56926 / #59327 / #62359）](https://github.com/vllm-project/vllm/pull/62359) | 推理系统 | 调度 / 服务化 | 中 | 雷达 |
| W10 | [vLLM 本机源码快照：mHC 的算子分派与 Engram 的配置项](https://github.com/vllm-project/vllm) | 推理系统 | 算子 / 调度 | 低 | 本次新增 |
| W11 | [vLLM issue #57448 与 #56217：V4.1 模型支持与 kernel 集成的总索引](https://github.com/vllm-project/vllm/issues/57448) | 推理系统 | 算子 / 调度 | 低 | 雷达 |
| W12 | [vLLM 官方博客三篇（2026-10-07、10-23、11-12）里与 mHC / Engram 有关的陈述](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | 推理系统 | 算子 / 调度 / 服务化 | 中 | 雷达 |
| W13 | [vLLM-Ascend RFC #24571：Ascend 950 性能路线中与 mHC / Engram 有关的前三步](https://github.com/vllm-project/vllm-ascend/issues/24571) | 推理系统 | 算子 / 调度 / 通信 | 高 | 雷达 |
| W14 | [vLLM-Ascend 本机源码快照：mHC 仍是 torch 级实现，CANN 的 mega_mhc 未被调用](https://github.com/vllm-project/vllm-ascend) | 推理系统 | 算子 | 中 | 108 篇扫描 |
| W15 | [vLLM-Ascend 的 Engram 实现与 PR 群：host 卸载、共享 host 表、INT8 融合查表、跨 DP 取数](https://github.com/vllm-project/vllm-ascend/pull/21623) | 推理系统 | 调度 / 通信 / 量化 | 高 | 雷达 |
| W16 | [vLLM-Ascend 文档：V4.1-Flash 模型教程与“188.8 GiB 共享表”的口径](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html) | 推理系统 | 服务化 / 调度 | 低 | 雷达 |
| W17 | [SGLang 一侧：Cookbook 的 Engram 配置，以及昇腾单元里被关掉的 mHC 开关](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1) | 推理系统 | 算子 / 调度 | 中 | 雷达 |
| W18 | [TensorRT-LLM：DeepSeek-V4 在 Blackwell 上的 mHC 边界融合](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.html) | 推理系统 | 算子 | 低 | 雷达 |

### MC-W01. [DeepSeek-V4.1-Flash 技术报告 §2.4.1（Single-Pass mHC）、§2.4.2 与 §3.1.3（Engram）](https://arxiv.org/abs/2609.19969)
- **来源 / 日期**：官方技术报告 · 2026-09-17
- **摘要**：两个模块的官方口径。mHC：每个 token 维护 n 条残差流，系数 (A, B, C) 由当前残差预测；V4 的三 kernel 实现访存为 (4n+4)d，是理论下界 (2n+2)d 的两倍。V4.1 改为 Single-Pass——把输入混合系数移位一个 block——使每个 tile 可以立即同时做输入混合和系数预测，报告称质量下降可以忽略。部署时 Mega-mHC 把残差更新、输入混合、系数预测、pre-norm 与 FP8 转换融成一个 kernel，Single-Pass 下访存为 (2n+2)d，比原实现减半。Engram：沿用原设计但去掉短因果卷积；196B 参数平分到第 1、14 层两个模块，阶数 {2,3,4}、8 个哈希头、每阶总嵌入维度 2048，每头一张约 16M 行、大小互异的素数表；表与 K/V 投影都是 FP8。推理时靠确定性寻址从 host 内存经后台 RDMA 预取，第 1 个模块的预取与第 1 个 Transformer block 的计算重叠。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子 / 调度 / 量化 / 通信
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：高**。这两节给出了昇腾侧要对齐的目标。mHC：融合 kernel 必须同时覆盖系数移位、pre-norm 与 FP8 转换，访存按 (2n+2)d 计。Engram：预取必须在 step 开始时发出，第 1 个模块的窗口只有第 1 个 block 的计算时间。
- **与前作的关系**：雷达已有（O1）；本卡只取与这两个模块有关的段落
- **核实方式**：2026-12-10 用本机全文（papers/_dl/2609.19969/paper_text.txt 第 238–270、372–380 行）逐句核对

### MC-W02. [DeepGEMM / DeepGEMM-Ascend：Mega mHC 与 Mega Gate 的算子来源](https://github.com/deepseek-ai/DeepGEMM)
- **来源 / 日期**：官方代码仓库 + Release Notes · 2026-09-10
- **摘要**：DeepSeek 的统一 GEMM 与融合 MoE 库。2026-09 的版本加入 Sparse Indexer、Mega Gate、Mega mHC 与 DeepJIT；vLLM 上游的 Mega-mHC（PR #56962）与 Mega-Gate（PR #56266）都从这里调用。DeepGEMM-Ascend 与 NVIDIA 版 API 兼容，README 给出 950DT 上 dense GEMM 99.8% 利用率。
- **与 DeepSeek 演进的关系**：推理系统 / 训练
- **框架侧价值点**：算子 / 通信 / 量化
- **DeepSeek 栈组件**：mHC
- **迁移成本：高**。昇腾上复现 Mega-mHC 只能走 DeepGEMM-Ascend；vLLM-Ascend 的 PR #24151 依赖它交付 A5 构建与 BF16 版 MegaMHC。UE8M0 int16 打包与 NZ 布局和 NVIDIA 不同，不能照搬调用方式。
- **与前作的关系**：雷达已有（O12）；《优化文献扫描报告》 §5.2
- **核实方式**：沿用雷达与扫描报告 2026-12-10 的网页读取结果；本次未重新打开页面

### MC-W03. [TileKernels：Engram gating 与 mHC Sinkhorn 的 TileLang 参考实现（声明支持 Ascend 950）](https://github.com/deepseek-ai/TileKernels)
- **来源 / 日期**：官方代码仓库 · 2026-09-30
- **摘要**：DeepSeek 开源的 TileLang 算子库，同一套 Python API 支持 NVIDIA 与 Ascend 950（CANN 9.2 及以上）。与本主题相关的两项是 “Engram gating kernels with fused RMSNorm” 与 “Manifold HyperConnection — Hyper-connection kernels including Sinkhorn normalization and mix splitting/application”。
- **与 DeepSeek 演进的关系**：推理系统 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：中**。它是 mHC / Engram 算子在昇腾上的一份参考实现，但 vLLM-Ascend 的生产路径走 CANN 与 DeepGEMM-Ascend，不直接调用 TileKernels；可用于对照 TileLang 融合 kernel 的数据通路。
- **与前作的关系**：雷达已有（O15）；引文取自并行检索会话对 README 的核对记录（papers/attn-scan/notes/web/w2_others.md）
- **核实方式**：雷达条目沿用；两句引文来自并行检索会话 2026-12-10 的读取记录，本会话未独立复核

### MC-W04. [DeepInfer：DeepSeek 生产推理框架（Engram 独立并行组 ENP 与 RDMA 预取）](https://github.com/deepseek-ai/DeepInfer)
- **来源 / 日期**：官方代码仓库 + 工程博客 · 2026-10
- **摘要**：DeepSeek 生产推理框架，Apache-2.0 开源，单集群日均 155T token。E / P / D 三级分离、四类负载均衡器、三层 KV 存储；Engram 有独立的并行组（ENP）并经 RDMA 预取。主要基于 vLLM 演进；KV 存储、PD 编排、跨副本负载均衡没有开源。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：调度 / 通信 / 服务化
- **DeepSeek 栈组件**：DeepInfer / Engram
- **迁移成本：中**。代码不能直接移植，但“Engram 独立成组”是 vLLM-Ascend 做 Cross-DP Engram（RFC 第 3 步）时的对照设计；未开源的部分只能从设计描述推断。
- **与前作的关系**：雷达已有（O10）
- **核实方式**：沿用雷达 2026-12-10 的网页读取结果；本次未重新打开页面

### MC-W05. [DeepEP EPv2 与 DeepEP-Ascend：新增 zero-SM 的 Engram 原语](https://github.com/deepseek-ai/DeepEP)
- **来源 / 日期**：官方代码仓库 · 2026-04 / 2026-09
- **摘要**：DeepSeek 的专家并行通信库。EPv2 重构为 NCCL Gin 后端、全 JIT，支持 EP2048，SM 占用从 24 降到 4–6，并新增 zero-SM 的 Engram / PP / CP 原语；DeepEP-Ascend 面向 950DT，走 HCCL / URMA，EP8 dispatch 约 373–375 GB/s。
- **与 DeepSeek 演进的关系**：推理系统 / 训练
- **框架侧价值点**：通信 / 调度
- **DeepSeek 栈组件**：DeepEP / Engram
- **迁移成本：高**。vLLM-Ascend 的 RFC 第 3 步（Cross-DP Engram 的 DeepEP row sharding）依赖这条线；EPv2 的 zero-SM Engram 原语在昇腾侧尚未对齐。
- **与前作的关系**：雷达已有（O11）
- **核实方式**：沿用雷达 2026-12-10 的网页读取结果；本次未重新打开页面

### MC-W06. [vLLM PR #56962：Integrate Mega-mHC from DeepGEMM for DeepSeek V4.1](https://github.com/vllm-project/vllm/pull/56962)
- **来源 / 日期**：vLLM PR · 2026-09-15（合并）
- **摘要**：把 mHC 的 post step、delayed-pre step 与 RMSNorm 融成单 kernel（DeepGEMM 的 Mega-mHC），替换 V4.1 原有的 TileLang 融合路径并保留其作兜底，同时保持 Engram 的注入顺序。kernel 基准（单卡 GB200，H = 5120 / 7168，hc_mult = 4，BF16，20 次 Sinkhorn）：相对 TileLang 融合路径 1.14×–1.51×，H = 7168、64 token 时 22.37 → 14.85 µs。端到端（GB200 TP4，官方 V4.1-Flash，无投机解码）：C32 下比 Overlap 变体的输出吞吐高 3.7% / 5.0%（8k / 32k 输入）。由 ywang96 于 2026-09-15 合入。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：高**。这是 vLLM 上游 mHC 的主路径，昇腾侧对应 RFC 第 1 步的 PR #24151。kernel 级 1.14–1.51× 只说明融合算子本身的收益，端到端只有个位数百分比，排期时应按后者估。
- **与前作的关系**：雷达已有（V6）；本卡补全合并日期、基准口径与合并后的交叉引用
- **核实方式**：2026-12-10 直接读取 GitHub PR 页面（标题、状态、合并人、基准表）

### MC-W07. [vLLM 里 mHC 的另外三条线：系数多流重叠（#57603）、与 TP all-reduce 融合（#57643）、Overlap 原型（#56611，已关闭）](https://github.com/vllm-project/vllm/pull/57603)
- **来源 / 日期**：vLLM PR · 2026-09-15 至 2026-09-21
- **摘要**：#57603（WoosukKwon，2026-09-21 合并）把 mHC 的系数生成放到副流上与 attention / FFN 重叠：GB200×4、TP4 的模型级固定前向，T=6 时 6.204 → 5.929 ms（−4.42%），T=8 时 6.644 → 6.360 ms（−4.28%）；页面写明更大的形状没有可靠收益，也不声称默认的服务配置有收益。#57643（同一作者，同日合并）把 TP all-reduce 与 mHC 输入准备融成一个 CUDA kernel（MNNVL / Lamport 多播）：无 DSpark 时 B1 前向 4.651 → 4.055 ms（−12.8%），B8 −9.1%，B16 −8.7%，B32 走回退路径；端到端只有 3 个请求的短测，页面明确不据此声称尾延迟改善。#56611 是 gcanlin 的 Overlap 原型（8× B200、TP8 / EP / SP：C1 输出吞吐 +6.4%、TPOT −7.5%），在 #56962 合并当天关闭、未合并，同类路径经 #57603 进入主干。本机快照里对应 `nvidia/ops/cute_dsl/all_reduce_mhc.py` 与 `amd/mhc.py` 的 `MHCOverlapStream`。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 通信
- **DeepSeek 栈组件**：mHC
- **迁移成本：高**。两项都只在 TP 切分下有意义，而 950DT 的推荐配置是 TP1，优先级低于 MegaMHC 本身。对昇腾的启示是思路层的：把 mHC 的窄系数矩阵乘（N = 24）挪到副流上与子层计算重叠，需要多流并发和等价的融合 prenorm kernel；当前 vLLM-Ascend 的 mHC 仍是未融合实现，谈不上重叠。
- **与前作的关系**：雷达只在 V1 提到“mHC 多流重叠”；《优化文献扫描报告》§5.2 只有 PR 编号；本卡补读三个 PR 页面
- **核实方式**：2026-12-10 至 12-11 由核对代理读取 GitHub PR 页面（#56611、#57603、#57643），状态、日期与数字照录页面

### MC-W08. [vLLM 的两例非 SM100 路径：ROCm 单次 launch 的 HIP Mega-MHC（#65992）与 SM90 的 BF16x3 mHC prenorm 草稿（#60777）](https://github.com/vllm-project/vllm/pull/65992)
- **来源 / 日期**：vLLM PR · 2026-10 至 2026-11
- **摘要**：#65992 “Run the fused mHC seams as AITER's single-launch HIP Mega-MHC”（davzhuAMD，2026-11-15 由 ywang96 合并）：在 MI350X 上把 mHC 接缝换成单次 launch 的 HIP kernel，微基准相对主干的 Triton 接缝在每个 token 数上都更快——含 post 块快 16–34%，不含快 27–41%；服务 trace 里 C256 decode 每步的接缝时间 2,069 → 1,541 µs（−25.5%），约占 50.75 ms 步长的 1.0%；端到端 decode C128 为 7,258 → 7,148 tok/s（−1.5%，p 0.28）。#60777 是面向 SM90 的带补偿 BF16 mHC prenorm 草稿（改自 SGLang 的 `hc_mix_stats_bf16x3`：把 FP32 混合权重拆成三个 BF16 分量、FP32 累加），页面没有任何性能声明，也没有接入服务分发。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：不适用**。对昇腾没有可直接移植的代码（HIP 与 PTX 专属）。两点可用：(1) 量级——AMD 上 mHC 接缝只占 decode 步长约 1%，且基线已是 Triton 融合接缝；昇腾的基线是未融合的 torch 实现，差距更大，但排期前应先量占比。(2) BF16x3 是不依赖硬件高精度窄矩阵单元的做法，原则上可以用 BF16 Matmul 三次累加复现，目前只是思路。
- **与前作的关系**：雷达未收；本次在 PR #56962 页面的交叉引用里发现
- **核实方式**：#65992 与 #60777 的页面由核对代理在 2026-12-10 至 12-11 读取；#60777 的 Open / Closed 标签在读取的正文中不可见，只有 PR #56962 页面的交叉引用显示 Closed

### MC-W09. [vLLM 的 Engram 主线：异步预取、同机 DP 共享 host 表、透明大页与 2 MB 页（#56512 / #57651 / #56926 / #59327 / #62359）](https://github.com/vllm-project/vllm/pull/62359)
- **来源 / 日期**：vLLM PR · 2026-10 至 2026-11
- **摘要**：vLLM 上游把 Engram 表放在 host 内存：异步预取、同一节点上的 DP 副本共享一份 host 表、透明大页（THP）以及大页不足时的回退，后来又把页大小改为 2 MB。扫描报告记录的效果：THP 使 prefill 查找 kernel 最高快 10×，2 MB 页带来 2.8%。配置上是三个开关：`cpu_offload`（各平台默认）、`embedding_across_dp`、`use_thp`。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。vLLM-Ascend 已有对应的 `cpu_offload`、`dp_shared_memory` 与 `multistream_engram_overlap`，差距主要在吞吐数据：上游的 10× 与 2.8% 都在 NVIDIA 上测得，昇腾上大页不足会直接报错，需要自己的基线。
- **与前作的关系**：雷达已有（V10 只收了 #62359）；《优化文献扫描报告》 §5.2 给出完整清单；本卡合并
- **核实方式**：沿用扫描报告 2026-12-10 的读取结果；本机 vLLM 快照的 `config/engram.py` 已核对三个开关

### MC-W10. [vLLM 本机源码快照：mHC 的算子分派与 Engram 的配置项](https://github.com/vllm-project/vllm)
- **来源 / 日期**：本机源码（提交 62d4bc3，2026-11-14） · 2026-11-14
- **摘要**：mHC：`vllm/model_executor/layers/mhc.py` 定义 `MHCPreOp`（第 109 行，含 CUDA / HIP / native / XPU / CPU 五个分支）、`MHCPreDelayedOp`（309）、`MHCPostOp`（564）与 `HCHeadOp`（649）；kernel 后端在 `model_executor/kernels/mhc/`（aiter、cpu、tilelang、torch、triton）；NVIDIA 路径的 Mega-mHC 封装是 `models/deepseek_v41/nvidia/ops/mega_mhc.py`（`can_use_mega_mhc` 第 31 行、`mhc_shifted_post_pre_deep_gemm` 第 47 行）。Engram：`vllm/config/engram.py` 第 34 行的 `EngramConfig` 有 `cpu_offload`（默认 True，pinned CPU 内存加 UVA 查表）、`disk_offload`、`embedding_across_dp`、`dp_shared_memory`、`use_thp`；实现分布在 `models/deepseek_v41/common/engram.py`、`nvidia/specialized_decode/engram/prefetch.py`、`nvidia/ops/engram_host_table.py`、`nvidia/ops/engram_peer.py`。`disk_offload` 的注释说明它服务于 Qwen4Exp 的 PLE 表，即这套 n-gram 嵌入机制已被 V4.1 之外的模型复用。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：低**。对照昇腾实现时的落点：mHC 对应 `MHCPreOp` 与 `MHCFusedPostPreOp` 的替换，Engram 对应 `EngramConfig` 与预取路径。读源码时注意 vLLM 已按硬件分目录（nvidia / amd / cpu / xpu），昇腾走的是 patch 而不是独立目录。
- **与前作的关系**：本次新增（源码级条目）
- **核实方式**：2026-12-10 在本机 vLLM 仓库用 grep 核对类名、函数名与行号

### MC-W11. [vLLM issue #57448 与 #56217：V4.1 模型支持与 kernel 集成的总索引](https://github.com/vllm-project/vllm/issues/57448)
- **来源 / 日期**：vLLM Issue · 2026-09-17
- **摘要**：两个追踪 issue。#56217 是 kernel 集成 tracker，按 DeepGEMM（Mega-Gate、Mega-mHC）、Sparse Indexer、DeepSelect、FlashMLA 四块分工，2026-10-27 关闭；后续追踪转入 #57448，其清单里有 Mega-mHC（#56962）、Mega-Gate（#56266）以及归在“其它优化”里的 Engram 与 mHC + AllReduce。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：低**。适合作为昇腾侧的对照表逐项勾选；注意清单的勾选状态不完整，落项前要以 PR 本身为准。
- **与前作的关系**：雷达已有（V4、V5）；本卡只保留与 mHC / Engram 有关的条目
- **核实方式**：沿用雷达 2026-12-10 的读取结果；本次未重新打开页面

### MC-W12. [vLLM 官方博客三篇（2026-10-07、10-23、11-12）里与 mHC / Engram 有关的陈述](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)
- **来源 / 日期**：vLLM 工程博客 · 2026-10-07 至 2026-11-12
- **摘要**：第一篇把 Mega-mHC / Mega-Gate / MegaAttention / DeepSelect、mHC 多流重叠、Engram 异步预取与共享 host 表、透明大页并列为 day-0 之后三周内拿到 5.3× 吞吐的关键项；第二篇在 GB300 NVL72 上加入 2 MB 的 Engram 页；第三篇在 Vera Rubin NVL72 上把 Engram 表跨 tray 分片。所有数字都是 NVIDIA 平台。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度 / 服务化
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：中**。这是 vLLM 侧最完整的优化清单，可作为昇腾的对照表；但三篇博客都没有给出 mHC 或 Engram 单项的昇腾收益，需要逐项重测。
- **与前作的关系**：雷达已有（V1–V3）；本卡只摘与这两个模块有关的陈述
- **核实方式**：沿用雷达 2026-12-10 的读取结果；本次未重新打开页面

### MC-W13. [vLLM-Ascend RFC #24571：Ascend 950 性能路线中与 mHC / Engram 有关的前三步](https://github.com/vllm-project/vllm-ascend/issues/24571)
- **来源 / 日期**：vLLM-Ascend RFC · 2026-12-04
- **摘要**：九步路线图里与本主题相关的是：第 1 步 DeepGEMM 交付与 MegaMHC（PR #24151：A5 构建、BF16 MegaMHC、相邻 hyper-connection 融合）；第 2 步 MegaMoE 与 MegaGate（PR #24148，含可选的 MegaMHC FP8 handoff）；第 3 步 Cross-DP Engram（PR #24606：DeepEP row sharding、跨节点 HBM fetch、packed gate）。扫描报告记录的 2026-12-05 状态是三者都未合并：#24151 Open 且有冲突，#24148 Draft，#24606 的 checkpoint 精度与 decode 吞吐未完成。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度 / 通信
- **DeepSeek 栈组件**：Engram / mHC / DeepEP
- **迁移成本：高**。这是昇腾侧本主题的总纲：mHC 的落地顺序是先 DeepGEMM-Ascend 交付，再 MegaMHC，再与 MegaGate 的 FP8 handoff；Engram 是把表按行切到各 DP rank 的 HBM 并跨节点取数。各项 PR 的当前状态要打开页面确认。
- **与前作的关系**：雷达已有（S1）；《优化文献扫描报告》 §5.3 给出逐步状态；本卡只取前三步
- **核实方式**：沿用雷达与扫描报告 2026-12-10 的读取结果；本次未重新打开页面

### MC-W14. [vLLM-Ascend 本机源码快照：mHC 仍是 torch 级实现，CANN 的 mega_mhc 未被调用](https://github.com/vllm-project/vllm-ascend)
- **来源 / 日期**：本机源码（提交 f6be13ce9，2026-11-29）+ CANN 9.3.0 自带算子 · 2026-11-29
- **摘要**：`vllm_ascend/patch/worker/patch_ascend_ops.py` 第 200–203 行把 `MHCPreOp` 与 `MHCFusedPostPreOp` 的 `forward_oot` / `forward_native` 都替换成调用 vLLM 的 `mhc_pre_torch` / `mhc_post_torch`，并在外面补做一次输入的 RMSNorm。也就是说，在 NPU 上每个 mHC 站点的 20 次 Sinkhorn 迭代是 Python 循环里的逐元素算子。现成的融合算子有三处来源：TileKernels（声明支持昇腾 950）、DeepGEMM-Ascend 的 HC prenorm GEMM，以及 CANN 9.3.0 自带的 `cann_ops_transformer/ops/mhc/` 下的 `mega_mhc`、`mhc_pre_sinkhorn`、`mhc_post`。扫描报告核实：`mega_mhc` 的接口按 Single-Pass 设计，但 Sinkhorn 投影与量化输出仍是保留项，残差混合矩阵必须从外部传入；本机 vLLM-Ascend 克隆里没有任何对这三个算子的调用。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。落点有两处：直接调用 CANN 的 `mega_mhc`（需要先确认它的 Sinkhorn 保留项是否已实现、接口是否匹配 V4.1 的 Single-Pass 语义），或等 PR #24151 走 DeepGEMM-Ascend。另一处旁证：同一个仓库已经为 Qwen4Exp 的 HyperConnections 做了 ACLNN 融合算子（`models/qwen4_exp/hc_fused.py` 的 `AscendTextGatedResidual`），做法可以复用。
- **与前作的关系**：《优化文献扫描报告》 §5.3 已记录 torch 回退与 CANN 算子；本卡补 Qwen4Exp 的 HC 融合算子这一对照
- **核实方式**：2026-12-10 在本机 vllm-ascend 仓库用 grep 核对行号与类名；CANN 算子路径沿用扫描报告当天的核对

### MC-W15. [vLLM-Ascend 的 Engram 实现与 PR 群：host 卸载、共享 host 表、INT8 融合查表、跨 DP 取数](https://github.com/vllm-project/vllm-ascend/pull/21623)
- **来源 / 日期**：vLLM-Ascend PR + 本机源码 · 2026-09 至 2026-12
- **摘要**：PR 群：#16925 给 V4.1 加框架支持与 Engram host 卸载（有界的 pinned buffer、融合的 INT8 查表、图输入固定地址）；#21623 为 A3 的共享 Engram 表加本地 host VMM；#20612 经 RDMA 在 P / D 实例间共享 A2 / A5 的 host 表；#21442 / #21660 是融合的 rotated Engram gate；#24606 是 RFC 第 3 步的 Cross-DP Engram。v0.34.0rc1 的 release notes 写明共享 host Engram 表在 4 节点 A3 的 3P1D 下把 host 内存降低约 75%。本机快照里：`ascend_config.py` 有 `SharedEngramConfig`（448 行）、`shared_engram`（656）与 `multistream_engram_overlap`（661，在辅助流上准备哈希、查表与 DP / TP 交换）；`ops/triton/engram_lookup.py` 有 INT8 gather 反量化与 host UVA gather 反量化两个 Triton kernel；`models/deepseek_v41/engram/npu.py` 按 Group32 对称 INT8 量化并支持 INT8 或 MXFP8 反量化；`engram/shared_rdma.py` 封装 HIXL 做 RDMA。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：调度 / 通信 / 量化
- **DeepSeek 栈组件**：Engram / DeepEP
- **迁移成本：高**。昇腾上 Engram 的独有难点是跨 DP / P / D 共享表：24 个哈希头无法在 16 个逻辑设备间均分，只能放 host 共享；大页不足会直接报错。Cross-DP（表按行切进各 rank 的 HBM）是另一条路线，仍在 RFC 第 3 步。
- **与前作的关系**：雷达已有（S3、S7、S9）；#16925 的引文来自并行检索会话的核对记录（papers/attn-scan/notes/web/w1_vllm_ascend.md）；源码位置为本次新增
- **核实方式**：源码行号 2026-12-10 在本机 grep 核对；PR 状态沿用雷达与并行检索会话当天的读取结果，本会话未逐一打开 PR 页面

### MC-W16. [vLLM-Ascend 文档：V4.1-Flash 模型教程与“188.8 GiB 共享表”的口径](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)
- **来源 / 日期**：vLLM-Ascend 文档 · 2026-12-01
- **摘要**：教程给出 A2 / A3 / 950DT 的硬件表、权重、镜像与切分（950DT 为 DP8 / TP1 / EP8），并明确写着没有发布生产性能基线。扫描报告核对到文档 FAQ 里的“188.8 GiB 共享表”：与 config 推算的 768,022,850 行 × 256 维、每行 264 B（FP8 数据加 8 个 E8M0 scale）一致。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：服务化 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：低**。做容量规划时以 188.8 GiB 为每节点一份表的口径；PD 分离时 P 与 D 两个角色各要能访问这份表，这正是 #20612（RDMA 共享）要解决的问题。
- **与前作的关系**：雷达已有（S4）；《优化文献扫描报告》 §2.4；本卡只取 Engram 相关口径
- **核实方式**：沿用雷达与扫描报告 2026-12-10 的读取结果；本次未重新打开页面

### MC-W17. [SGLang 一侧：Cookbook 的 Engram 配置，以及昇腾单元里被关掉的 mHC 开关](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1)
- **来源 / 日期**：生态工程文档 + 社区 PR · 2026-12-04
- **摘要**：SGLang Cookbook 的 V4.1 页面给出 Engram 的 host 放置与 `peer_read` 等配置；它的昇腾 A3 / A5 单元里有一组被显式关掉的融合开关，其中包括 `SGLANG_OPT_USE_TILELANG_MHC_PRE`、`SGLANG_OPT_USE_TILELANG_MHC_POST` 与 `SGLANG_OPT_DEEPGEMM_HC_PRENORM`。社区侧另有 SGLang PR #24355 “optimize mhc performance”（2026-05）。本主题的多篇 Engram 论文（CXL pooling、SlackTier、GateRQ 等）也是在 SGLang 上实现的原型。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：中**。SGLang 的昇腾单元是 vLLM-Ascend 的直接对照：它同样没有打通 mHC 的融合算子，说明这是生态共同的缺口而不是 vLLM-Ascend 独有的问题。Engram 的 `peer_read` 对应 vLLM-Ascend 的跨实例共享 host 表。
- **与前作的关系**：雷达已有（E1）；《优化文献扫描报告》 §5.3 记录了被关闭的开关；#24355 来自并行检索会话的记录（papers/attn-scan/notes/web/w2_others.md），正文未打开
- **核实方式**：沿用雷达、扫描报告与并行检索会话 2026-12-10 的读取结果；本次未重新打开页面

### MC-W18. [TensorRT-LLM：DeepSeek-V4 在 Blackwell 上的 mHC 边界融合](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.html)
- **来源 / 日期**：生态工程博客 · 2026
- **摘要**：NVIDIA 的 V4 优化博客，把 mHC 的融合放在子层边界上处理（雷达记为“mHC 边界融合”），与 CSA / HCA 的双 KV pool、per-query top-k 等并列；给出的收益是 CSA prefill 1.31×、HCA generation 1.21×（B200，FP8 KV），没有 mHC 单项的数字。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：低**。kernel 是 NVIDIA 专属，昇腾不能复用；可交叉验证的是 V4 上 mHC 站点与注意力、FFN 子层的融合边界怎么切。
- **与前作的关系**：雷达已有（E2）；本卡只取 mHC 相关的一句
- **核实方式**：沿用雷达 2026-12-10 的读取结果；本次未重新打开页面

## 6. 扩展召回池（仅摘要）

扩展召回池大多只读摘要、没有精读。它有四类：Engram 向其他领域（蛋白质、基因组、DNA、视觉、推荐）的迁移；与 DeepSeek 的 Engram 只是同名的工作（神经科学的 engram、权重空间的记忆痕迹、agent 记忆系统）；2026 年 9 月集中投给 ICLR 2027 的一批 hyper-connection 变体；以及 3 篇已经精读、但与主题关系偏弱而没有写成卡的工作（R-M-43 至 R-M-45，附笔记路径）。同名不同物的条目列出来是为了避免误引。

| ID | 标题 | 来源 | 一句话 | 演进 | 价值 | 迁移 |
|---|---|---|---|---|---|---|
| R-M-01 | [ProtLingo: Efficient Protein Language Modeling via Conditional Memory and Expert Routing](https://arxiv.org/abs/2609.04793) | 论文（预印本，仅摘要） | 把 Engram 式的条件局部记忆搬进蛋白质语言模型：残基表示量化成路由专属的离散码、组成 latent N-gram 地址后查表，并把部分 FFN 块改造成稀疏 MoE。 | 架构 | 无 | 不适用 |
| R-M-02 | [Beyond Conditional Computation: Retrieval-Augmented Genomic Foundation Models with Gengram](https://arxiv.org/abs/2601.22203) | 论文（预印本，仅摘要） | 基因组基础模型里的条件记忆模块：用基因组专用哈希为多碱基 motif 提供显式查表原语；摘要称在多个功能基因组任务上最高提升 14%。 | 架构 | 无 | 不适用 |
| R-M-03 | [Tiny-Engram: Trigger-Indexed Concept Tables for Generative Vision](https://arxiv.org/abs/2605.20309) | 论文（预印本，仅摘要） | 冻结的图像 / 视频生成模型里的触发词索引概念表：只在命中的触发词区间调制文本编码器隐状态，区间之外与原模型相同。 | 架构 | 无 | 不适用 |
| R-M-04 | [Conditional Memory Enhanced Item Representation for Generative Recommendation](https://arxiv.org/abs/2605.11447) | 论文（预印本，仅摘要） | 生成式推荐里的条件记忆（ComeIR）：以条件记忆注入历史物品的转移证据，并让预测头以生成前缀和转移证据为条件；摘要称扩大条件记忆有可扩展的收益。 | 架构 | 无 | 不适用 |
| R-M-05 | [Adaptive Engram Memory System for Indonesian Language Model: Generative AI Based on TOBA LM for Batak and Minang Language](https://arxiv.org/abs/2603.10006) | 论文（预印本，仅摘要） | 印尼语 / 巴塔克语 / 米南加保语的三语 GPT-2（1.2B）里集成 Engram 记忆机制，摘要称比常规 Transformer 用更少的训练步收敛；其设计与 DeepSeek 的 Engram 是否相同，摘要未说明。 | 架构 | 无 | 不适用 |
| R-M-06 | [Personalized Large Language Model Assistant with Evolving Conditional Memory](https://arxiv.org/abs/2312.17257) | 论文（COLING 2025） | 2023 年提出的“条件记忆”：为个性化助手构建、检索并使用记忆的即插即用框架。与 DeepSeek 的 Engram 同名不同物。 | 架构 | 无 | 不适用 |
| R-M-07 | [AI Engram: In Search of Memory Traces in Artificial Intelligence](https://arxiv.org/abs/2606.14997) | 论文（预印本，仅摘要） | 把神经科学的四条 engram 判据写成权重空间里的约束反问题并给出闭式估计，记忆痕迹可以线性组合或抹除。与 DeepSeek 的 Engram 同名不同物。 | 架构 | 无 | 不适用 |
| R-M-08 | [Forgetting Is Not a Fix: Path Dependence in Sequential Engram Editing](https://arxiv.org/abs/2607.24805) | 论文（预印本，仅摘要） | 对《AI Engram》的预注册复现：在其参考实现上做顺序编辑，零样本组合与逐步重校准的编辑相差 61–71%。对象是权重空间的记忆痕迹，不是 DeepSeek 的 Engram。 | 架构 | 无 | 不适用 |
| R-M-09 | [Engram Injection: A Study of Temporal Validity in Parametric Language-Model Memory](https://arxiv.org/abs/2610.15882) | 论文（预印本，仅摘要） | 把事实存进 LoRA 适配器并用 FiLM 注入时间条件；在 62 对问题上，两种适配器方法在盲评下答对 0 对，而给全历史的提示答对 59 对。与 DeepSeek 的 Engram 同名不同物。 | 架构 | 无 | 不适用 |
| R-M-10 | [Engram: Multi-Stage Memory for Agentic Tuning of Heterogeneous Models](https://arxiv.org/abs/2611.28356) | 论文（预印本；上午扫描已精读） | Meta 给自动调参 agent 的记忆系统（三阶段检索加离线 consolidation），与 DeepSeek 的 Engram 只是同名；见 papers/v41-scan/notes/engram_wave2/2611.28356.md。 | 架构 | 无 | 不适用 |
| R-M-11 | [Lexical Conditional Memory: Decoupling Specialized Memory from Reasoning for Knowledge-Intensive Tasks](https://openreview.net/forum?id=vlb78MS8n5) | 论文（ICLR 2027 投稿，评审中） | 把专业词汇记忆从共享参数中外置的 retrofit 架构，保留原生 tokenizer，面向知识密集任务。 | 架构 | 无 | 不适用 |
| R-M-12 | [Learning When to Attend: Conditional Memory Access for Long-Context LLMs](https://openreview.net/forum?id=UcGwFXWnbn) | 论文（ICML 2026） | 按 token 决定是否调用全局注意力的条件式长程访问层，在 Qwen 2.5 / 3 上把有效上下文从 32K 扩到 128K。属于注意力侧的“条件访问”，不是表查找。 | 架构 | 无 | 不适用 |
| R-M-13 | [mHC-SSM: Manifold-Constrained Hyper-Connections for State Space Language Models with Stream-Specialized Adapters](https://arxiv.org/abs/2605.08300) | 论文（预印本，仅摘要）；arXiv 上没有 HTML 全文 | 把静态 mHC 机制包在 SSM block 外：残差流扩成多流、simplex 约束的 pre-mixing、post 分配；摘要报告质量提升，并给出流专属 adapter 的显存代价（2365 MB → 2568 / 3092 MB）。 | 架构 / 训练 | 无 | 不适用 |
| R-M-14 | [The EΔ-MHC-Geo Transformer: Adaptive Geodesic Operations with Guaranteed Orthogonality](https://arxiv.org/abs/2605.06729) | 论文（预印本，仅摘要） | 把 mHC、Deep Delta Learning 与 Cayley 变换统一起来，得到输入自适应且无条件正交的残差连接。 | 架构 | 无 | 不适用 |
| R-M-15 | [Beyond Residual Connections: Manifold-Constrained Hyper-Connections for Robust Speaker Representation Learning](https://arxiv.org/abs/2608.05549) | 论文（预印本，仅摘要） | 把 mHC 用于 ECAPA-TDNN / ResNet 类说话人确认模型，以双随机混合保持信号强度与均值。 | 架构 | 无 | 不适用 |
| R-M-16 | [Resource-efficient Semantic Coding Schemes with Manifold-constrained Hyper-connections](https://arxiv.org/abs/2608.13253) | 论文（预印本，仅摘要） | 把 mHC 用于语义通信 / 面向任务通信的收发机，以显式速率控制平衡可靠性与传输分辨率。 | 架构 | 无 | 不适用 |
| R-M-17 | [mHC-HSI: Clustering-Guided Hyper-Connection Mamba for Hyperspectral Image Classification](https://arxiv.org/abs/2603.03418) | 论文（预印本，仅摘要） | 把 mHC 与 Mamba 结合用于高光谱图像分类，显式建模电磁谱分组之间的交互。 | 架构 | 无 | 不适用 |
| R-M-18 | [White-Box mHC: Electromagnetic Spectrum-Aware and Interpretable Stream Interactions for Hyperspectral Image Classification](https://arxiv.org/abs/2601.15757) | 论文（预印本，仅摘要） | 面向高光谱图像分类的白盒 mHC（ES-mHC），用结构化的方向矩阵建模谱分组交互。 | 架构 | 无 | 不适用 |
| R-M-19 | [Manifold-Constrained Residual Adaptation with Frame-Adaptive Layer Aggregation for Speaker Verification](https://arxiv.org/abs/2610.25892) | 论文（预印本，仅摘要） | 把流形约束的残差适配用于说话人确认（帧自适应的层聚合）；仅题名与检索命中，摘要未读取。 | 架构 | 无 | 不适用 |
| R-M-20 | [mHC-GNN: Manifold-Constrained Hyper-Connections for Graph Neural Networks](https://arxiv.org/abs/2601.02451) | 论文（预印本，仅摘要） | 把 mHC 搬到图神经网络上：节点表示扩成 n 条流，混合矩阵约束在 Birkhoff 多面体上，并证明节点间差异以 (1−ε)^L 的速度衰减以缓解过平滑。 | 架构 | 无 | 不适用 |
| R-M-21 | [FLUID: Continuous-Time Hyperconnected Sparse Transformer for Sink-Free Learning](https://arxiv.org/abs/2605.04421) | 论文（预印本，仅摘要） | 连续时间 Transformer，把注意力 logits 改写为线性 ODE 的解；标题里的 hyperconnected 指稀疏注意力的连接方式，与 DeepSeek 的 mHC 不是一回事。 | 架构 | 无 | 不适用 |
| R-M-22 | [HC2Robot: Hyper-Connection Transformers with Predicted Foresight for Multi-Terrain Humanoid Parkour](https://arxiv.org/abs/2610.36825) | 论文（预印本，仅摘要） | 面向人形机器人跑酷的 Hyper-Connection Transformer（平均仿真通过率 97.60%）；这里的 HC 指 actor-critic 之间的信息通路。 | 架构 | 无 | 不适用 |
| R-M-23 | [Demystifying Manifold Constraints in LLM Pre-training](https://arxiv.org/abs/2605.04418) | 论文（预印本；上午扫描已精读） | 约束的是优化器里的权重流形（MACRO 优化器），不是残差混合；上午的扫描已判定与 mHC 无关。 | 训练 | 无 | 不适用 |
| R-M-24 | [From Expert Reduction to Behavioral Divergence: Tracing Numerical State through Sparse MoE Inference](https://arxiv.org/abs/2607.28097) | 论文（预印本，仅摘要） | 在原生 DeepSeek-V4-Flash 上研究 MoE 归约顺序导致的数值状态分叉，并把 post-mHC 状态确认为 token 内边界、完整持久状态确认为跨 token 的续写边界；主题是数值确定性，不是 mHC 优化。 | 推理系统 | 算子 | 不适用 |
| R-M-25 | [Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width](https://arxiv.org/abs/2610.41711) | 论文（预印本，仅摘要）；arXiv 上没有 HTML 全文 | 把残差宽度与计算宽度解耦：块内是标准的 d 维 PreNorm 层，块之间用更宽的 D 维 PostNorm 外层残差连接，读写投影只在块边界出现。 | 架构 | 无 | 不适用 |
| R-M-26 | [Rewirable Circuits in Transformers with Loom Attention](https://arxiv.org/abs/2611.30634) | 论文（预印本，仅摘要） | 在向量残差流之外增加一条按 token 存储的矩阵记忆流，把控制与内容分开；摘要称 LoomFormer 与训练 3 倍以上算力的 Transformer 持平，并匹敌训练 1.7–2.8 倍算力的 HC / mHC、AttnRes 等残差流基线。 | 架构 / 训练 | 无 | 不适用 |
| R-M-27 | [How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](https://arxiv.org/abs/2604.21106) | 论文（预印本，仅摘要） | 循环语言模型的等深度缩放律：一次循环约等价于 0.46 份独有 block 的参数（φ = 0.46）；摘要称加上 hyper-connections 后 φ 升到 0.65。 | 架构 / 训练 | 无 | 不适用 |
| R-M-28 | [Geometric and Dynamic Scaling in Deep Transformers](https://arxiv.org/abs/2601.01014) | 论文（预印本，仅摘要） | 把深层 Transformer 的表示塌缩解释为几何问题，提出用流形约束的 hyper-connections 把残差更新限制在局部切方向上，并配合 deep delta learning。 | 架构 / 训练 | 无 | 不适用 |
| R-M-29 | [uHC: Uncoupled Hyper-Connections](https://openreview.net/forum?id=Qnj7Lf8Bz2) | 论文（ICLR 2027 投稿，评审中） | 认为现有 HC 的瓶颈在残差流与变换块之间的耦合接口（读出模式跨维度共享、写更新跨流对齐），提出分组读出等改造，不改 Transformer 块本身。 | 架构 / 训练 | 无 | 不适用 |
| R-M-30 | [ITO-HC: Identity-Centered Tanh Off-Diagonal Hyper-Connections](https://openreview.net/forum?id=nKRfYmPtP2) | 论文（ICLR 2027 投稿，评审中） | 以单位阵为中心、与输入无关的残差 mixer：对角恒为 1，非对角为有界的带符号修正；保留 mHC 式的动态 pre / post 路由。 | 架构 / 训练 | 算子 | 不适用 |
| R-M-31 | [Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention](https://openreview.net/forum?id=0I9lZG51qk) | 论文（ICLR 2027 投稿，评审中） | 指出双随机约束下流的均值分量不会被衰减；在 mHC 的读写映射之外加入显式的保留控制。 | 架构 / 训练 | 无 | 不适用 |
| R-M-32 | [One Marginal Is Enough: The Price of Balanced Routing in Hyper-Connections](https://openreview.net/forum?id=1BC0eYN2uS) | 论文（ICLR 2027 投稿，评审中） | 行和或列和只约束一个，就能把乘积的谱范数在任意深度限制在 √n；第二个边际只把界收紧到 1，却让 mixer 无法复制某一条流。 | 架构 / 训练 | 算子 | 不适用 |
| R-M-33 | [DAHC: Differentiation-Augmented Hyper-Connections via Structured Transformations](https://openreview.net/forum?id=WPJBndL3Uk) | 论文（ICLR 2027 投稿，评审中） | 在 mHC 中，流的分化在训练中逐步出现；用流索引的因果变换替换复制式初始化，并在深度上逐层构造分化候选。 | 架构 / 训练 | 无 | 不适用 |
| R-M-34 | [Structured mHC: Objective-Guided Residual Mixing over the Birkhoff Polytope](https://openreview.net/forum?id=yLMqJQ5QTD) | 论文（ICLR 2027 投稿，评审中） | 把“在 Birkhoff 多面体里按什么目标选 mixer”当作设计变量，用固定步数的一阶原始-对偶方法计算 mixer。 | 架构 / 训练 | 算子 | 不适用 |
| R-M-35 | [Decoupled Semantic Routing: Role-Specific Residual Stream Readout for Attention](https://openreview.net/forum?id=ItHTmPjvIb) | 论文（ICLR 2027 投稿，评审中） | 在训练好的 mHC 模型上发现 Q / K 与 V 偏好不同的流混合，于是给注意力的每种角色各算一份混合；在 1B / 3B 模型上验证。 | 架构 / 训练 | 无 | 不适用 |
| R-M-36 | [MV-HC: Multi-View Hyper-Connections for Language Models](https://openreview.net/forum?id=ZaJDPN5xJY) | 论文（ICLR 2027 投稿，已撤回） | 用同一输入的不同 tokenize 视图初始化不同的超流，经 KromHC 式混合传播。 | 架构 / 训练 | 无 | 不适用 |
| R-M-37 | [Do Hyper-Connections Transfer to Reinforcement Learning? Sphere-Constrained Mixing and the Geometry of Depth](https://openreview.net/forum?id=dzXT0zmzQn) | 论文（ICLR 2027 投稿，已撤回） | 把 hyper-connections 搬到 on-policy RL 会劣化 PPO，提出球面约束的混合。 | 训练 | 无 | 不适用 |
| R-M-38 | [Birkhoff-Exact Hyper-Connections: Exact Spectral Stability for Deep Residual Networks](https://openreview.net/forum?id=jpIjkN1B1Q) | 论文（Sci4DL 2026 workshop） | 用 Birkhoff–von Neumann 定理构造精确双随机的混合矩阵（谱半径恰为 1），面向数百层以上的极深网络。 | 架构 / 训练 | 算子 | 不适用 |
| R-M-39 | [On the Mixing Trade-off for Expressive Hyper-Connections: A Geometric Contraction](https://openreview.net/forum?id=NH0KjaJepH) | 论文（ICLR 2027 投稿，评审中） | 揭示残差矩阵贴近 Birkhoff 多面体顶点（欠混合）与聚到均匀重心（过混合）之间的权衡，用几何收缩调节；摘要与 cmHC（arXiv:2611.27193）一致，应为同一工作的会议投稿。 | 架构 / 推理系统 | 算子 | 不适用 |
| R-M-40 | [Hyper-Connections for Adaptive Multi-Modal MRI Brain Tumor Segmentation](https://openreview.net/forum?id=hM8ypMH00F) | 论文（CoRR 2026 记录） | 把 Hyper-Connections 用于多模态 MRI 脑肿瘤分割；仅题名，摘要未读取。 | 架构 | 无 | 不适用 |
| R-M-41 | [NucEngram: Conditional n-gram Memory for DNA Language Models](https://arxiv.org/abs/2612.08990) | 论文（预印本，仅摘要） | 把条件 n-gram 记忆用于双向 DNA 编码器：重叠的 n-gram 经冻结哈希映射到可学习查表，检索到的行门控进浅层；摘要称记忆让参数量翻倍以上、每 token 算术量只增加约 2%，在 18 个 Nucleotide Transformer 任务上平均 MCC 高 8–15%（0.5–10% 标注）。 | 架构 | 无 | 不适用 |
| R-M-42 | [V-Engram: Trigger-Indexed External Memory for Modular Text-to-Image Personalization](https://arxiv.org/abs/2609.37198) | 论文（预印本，仅摘要）；ICLR 2027 投稿 | Stable Diffusion 3.5 里的触发词索引外部记忆：每个概念一个触发词，检索到的概念记忆以相对残差进入冻结的文本编码器与 MMDiT；摘要称整体匹敌 DreamBooth-LoRA。 | 架构 | 无 | 不适用 |
| R-M-43 | [MoME: Mixture-of-Memory Embeddings for Context-Aware Sparse Lookup](https://arxiv.org/abs/2609.15126) | 论文（预印本；已精读，见 papers/mem-scan/notes/read/E2/2609.15126.md） | 把 token 索引记忆表的每行扩成 M 个槽，用隐状态逐头 top-K 选槽再加权注入注意力 value 流；只在 ≤1.4B 的自训小模型上验证，收益很小且随规模消失（d24 上验证 bpb 0.6990，Bigram 基线 0.6943），qwen3_4b 的每步时延 +0.509 ms（Bigram 基线 +0.088 ms）。 | 架构 / 训练 | 无 | 不适用 |
| R-M-44 | [NGM: A Plug-and-Play Training-Free Memory Module for LLMs](https://arxiv.org/abs/2605.16893) | 论文（预印本；已精读，见 papers/mem-scan/notes/read/E2/2605.16893.md） | 零参数、免训练的 N-gram 记忆：把骨干冻结词嵌入按尾随窗口取平均当作记忆，余弦相似度经 ReLU 门以固定尺度 0.1 加到第 2、15 层 MLP 之后的残差流；Qwen3 0.6B–8B 上十项均值提升 0.98–1.72 pp，单卡 RTX 5090 上 decode 开销 1.9–2.3%。与 Engram 只是结构相似，没有表。 | 架构 / 推理系统 | 无 | 不适用 |
| R-M-45 | [Unleashing the Power of Equality Saturation for Tensor Program Superoptimization (EquiForge)](https://arxiv.org/abs/2609.12330) | 论文（预印本；已精读，见 papers/mem-scan/notes/read/H3/2609.12330.md） | 等式饱和的张量程序超级优化器：联合搜索代数重写与分块实现并生成 Triton kernel；张量程序基准几何平均加速 1.32×，其中一个合成的 mHC 层（4 流、hidden 512、batch 16、1K 上下文，A100 与 RTX 5090）整层比 torch.compile 快 5.84×。对照物是 torch.compile 而不是任何融合 mHC kernel，与 DeepSeek 的 mHC 权重和规模无关；未给出代码链接。 | 推理系统 | 算子 | 高 |

## 7. 三个维度的汇总

### 7.1 高预研价值：下一代模型会往哪走

| 方向 | 代表工作 | 关键证据 | 对下一代 / 引擎的含义 |
|---|---|---|---|
| Engram 铺到更多站点 | E10、E18；R-M-11 | Many Sites 等参数质量优于 Engram，但每 token 读表量高十几倍；Chorus 用小 87% 的表超过 Engram | 引擎需要 per-layer 表的抽象与更大的预取带宽；第 1 层窗口问题会更尖锐 |
| 表的字节表示与查表解耦 | E26、E05、E06 | 全部免重训：202.7 → 50.7 GB（KL 0.0401）；23.6 → 3.04 GiB/卡；表内存 −46.7% | 行格式与解码 kernel 会成为推理引擎的一部分 |
| 表可写 | E21、E12、E19、E20 | 原子可写、可复现，但不可组合；V4.1-Flash 上一阶写入未打通 | 行级覆盖层与请求期换入换出；批处理下要改查表 kernel |
| 跨 tokenizer / 跨模态的地址源 | E15、E17、E27；R-M-01、R-M-02、R-M-41 | 字节级哈希可跨 tokenizer 复用冻结表；隐状态二进制码让图文共用一套查表 | 地址不再只依赖 token ID，预取粒度与逐序列状态都要变 |
| 工业界采用 | E28；E12 | Youtu-VL 2.0 沿用 V4.1-Flash 的 FP8 按行分片与 Momentum + Sinkhorn；LongCat-Flash-Lite 有 31.4B 参数在 N-gram 嵌入 | Engram 正在成为 V4.1 之外的选择；vLLM 已为 Qwen4Exp 留了 PLE 表的接口（W10） |
| mHC 去掉 Sinkhorn | H03、H12–H18；R-M-30、R-M-34、R-M-38 | 置换凸组合、Kronecker 积、正交群、闭式双随机等多种闭式参数化，小模型上与 mHC 持平 | 若下一代采用，推理端每个站点只剩 matmul 加 softmax |
| mHC 去掉残差混合 | H07、H20、H26；H05 | 固定单位阵后质量不降；V4-Flash 上后半段取单位阵 PPL +1.9% | 读写路由才是收益来源；单位阵近似是免重训的推理期选项 |
| 更多流 | H08、H10、H09；R-M-29 | xHC 用 16 条流；TPHC 处理 TP 下的写回语义；GHC 做分组读写 | 残差状态更宽，融合 kernel 与片上缓存要重新设计 |
| 残差通路的竞争方案 | H11、H29、H30；R-M-25、R-M-26 | MSAR、Depth Memory、Latent Lattice、HiRes、Loom 在小模型上与 mHC 竞争 | 与 mHC 正交或竞争；有的带来固定尺寸的逐 token 状态 |
| 系数与乘子的训练细节 | W01、H25 | Single-Pass 把输入混合系数移位一个 block；Motif 3 把 post 乘子从 2 退火到 1 | 融合 kernel 必须对齐系数移位；post 乘子是可训练的超参，不该硬编码 |

### 7.2 高框架优化价值：今天就能排期

| 优化点 | 证据 | 已测收益（均为他人的平台） | vLLM / Ascend 落点 |
|---|---|---|---|
| Mega-mHC 融合 | W06、W13、W14 | kernel 1.14–1.51×；E2E C32 输出吞吐 +3.7–5.0%（GB200 TP4） | 上游已有；昇腾等 PR #24151 |
| 按层削减 Sinkhorn 迭代 / 单位阵跳过 | H05、H24 | 免重训；V4-Flash 上 PPL +1.9%、均分不变；20 次迭代只够视野约 7 层 | Python 层改动；需先在 V4.1-Flash 权重上统计 |
| Engram 表训练后量化 | E05、E06、E26 | 23.6 → 3.04 GiB/卡；表内存 −46.7%；202.7 → 50.7 GB 且 prefill 64.66 → 13.27 s | 需要 Ascend C 解码 kernel；可先做离线评估 |
| 按预取窗口放表 | E04 | host 内存 212 → 34 GiB，TPOT 最多慢 1.4%（4× H200，SGLang） | 对照 `multistream_engram_overlap` 的调度 |
| 共享 host 表与大页 | W09、W15、W16 | THP 使 prefill 查找 kernel 最高快 10×；2 MB 页 +2.8%；host 内存 −75% | 昇腾已有；大页是前提条件 |
| 取数路径的工程形态 | E24 | 19.73 GB 的表卸载后 decode 吞吐距 dense 1.5% 以内（B200） | Engram 取数与 ACL Graph 路径 |
| 哈希与 gather 的自定义算子 | E09、W15 | Trainium 上哈希 1.79×、表检索最高 4.95× | 昇腾已有 Triton 版 INT8 gather；可继续优化 |
| 系数多流重叠与 TP all-reduce 融合 | W07 | TP4 固定前向 −4.3%（T = 6–8）；融合后 B1 前向 −12.8%（GB200×4） | 只在 TP 切分下有意义；950DT 推荐配置是 TP1，优先级低 |

### 7.3 Ascend 迁移优先：P0 / P1 / P2

| 优先级 | 项目 | 依赖 / PR | 当前状态（2026-12-10 前后的记录） | 风险 / 备注 |
|---|---|---|---|---|
| P0 | MegaMHC 融合 | RFC #24571 第 1 步 / #24151；CANN `mega_mhc`；DeepGEMM-Ascend | #24151 Open、有冲突（12-05 的记录）；本机 vLLM-Ascend 是 torch 回退 | 接口要对齐 Single-Pass 的系数移位、pre-norm 与 FP8 转换；Sinkhorn 在 CANN 算子里仍是保留项 |
| P0 | Engram 取数路径实测 | 已有的 host 共享表、RDMA、INT8 查表（W15） | 实现已有；昇腾上没有预取窗口、带宽数据 | 先量第 1、14 层的窗口，再谈优化 |
| P1 | 表量化评估 | E05、E06、E26 的离线编码 | 论文给的是 H200 或未说明平台的 GPU 结果 | 编码可在 GPU 上做，昇腾只需解码 kernel |
| P1 | mHC 混合矩阵按站点统计 | H05、H24 的诊断量 | 没有人在 V4.1-Flash 权重上做过 | 20 层编码器加 20 层解码器的深度剖面未必同 V4-Flash |
| P1 | Cross-DP Engram | RFC #24571 第 3 步 / #24606 | Open；checkpoint 精度与 decode 吞吐未完成（12-05 的记录） | 表按行切进各 rank 的 HBM，与 host 共享表是两条路线 |
| P2 | 行级编辑 / 每用户覆盖 | E21、E12 | 只有小表串行实现的数字 | 批处理下需要按序列叠加覆盖行 |
| P2 | 多层 Engram 站点的抽象 | E10、E18 | V4.1-Flash 只有两层 | 架构上预留 per-layer 表，不必现在实现 |
| 不做 | CXL 池化、CXL 分层、SSD 分层 | E02、E03、E07 | 依赖昇腾没有的硬件 | 只借鉴放置规则 |


## 8. 信息缺口

- **昇腾上没有 V4.1-Flash 的 mHC / Engram 性能分解。** 所有收益数字都来自 NVIDIA 的 GB200 / B200 / B300 / H200 / H800 / A100 / RTX、AMD 的 MI350X、CXL 原型或昇腾 910C 上别人的形状；本补充也没有上真机。
- **在真实 V4.1-Flash 权重上做实验的论文很少。** Engram 侧是 E01、E04、E05、E06、E26 与两篇写入复核（E19、E20）；mHC 侧一篇也没有，最接近的是 V4-Flash 上的华为诊断（H05）。其余架构工作全部是自训小模型。
- **免重训近似的结论没有在本模型上验证。** 单位阵近似（H05）与迭代预算（H24）都需要在 V4.1-Flash 权重上重新统计；DepthBench 的负面结果（H31）也只到 400M。
- **Mega-mHC 在非 NVIDIA 平台上没有实测。** cmHC 的对照是 CANN 自带的 mHC 算子而不是 Single-Pass 版，且只测了 B=1、S=4096 的类 prefill 形状；ROCm 侧的 HIP Mega-MHC 在 MI350X 上有实测（W08），但对照的是 Triton 接缝，不是 DeepGEMM 的 Mega-mHC。
- **写入 / 编辑一线在 V4.1-Flash 上只有零星记录。** 一阶写入路径没有打通（E19、E20）；User as Engram（E21）没有批处理基准。
- **DeepSeek 团队及成员以个人名义发表的相关论文：没有发现。** 按 14 位作者名加 “DeepSeek-AI” 检索到 143 条，逐一看过标题，没有与 Engram / mHC 相关的新工作。
- **前向引用没有系统获取。** Semantic Scholar 与 OpenAlex 的接口被公司代理拦截，没有绕过；改用 arXiv、Hugging Face 论文搜索与 OpenReview 三路检索替代，引用图谱仍是方法上的缺口。
- **部分 PR 的状态是转述。** vLLM-Ascend 的各个 PR（#24151、#24606、#21623 / #20612 等）本次没有重新打开，状态来自雷达与扫描报告 12-05 至 12-10 的记录；vLLM 的 #56255 与 SGLang 的 #24355 正文也没有读到。
- **版本与评审状态。** vLLM-Ascend 的 release notes 以 v0.34.0rc1（2026-12-03）为准，之后是否出了新版本本次没有核对；第 6 章里标为 ICLR 2027 投稿的 12 条（其中 2 条已撤回）仍在评审中；全部论文都没有经过独立复现。


## 9. 下一步追踪

**仓库 / PR**

- vLLM-Ascend：RFC #24571 及其第 1–3 步的 PR（#24151、#24148、#24606）；CANN 的 `cann_ops_transformer/ops/mhc/`（看 Sinkhorn 保留项是否放开）。
- vLLM 上游：issue #57448 里 Engram 与 mHC + AllReduce 两项；PR #57603 / #57643（多流重叠与 all-reduce 融合）；SM90 的 BF16x3 mHC prenorm（#60777 及其后继）。
- DeepSeek 官方仓库：DeepGEMM / DeepGEMM-Ascend 的 Mega mHC、TileKernels 的 mHC 与 Engram kernel、DeepInfer 的 Engram 并行组、DeepEP 的 zero-SM Engram 原语。
- 社区：Two-Bit CP 是否开源解码 kernel；User as Engram 是否补批处理基准；Lngram v2 是否放出代码。

**作者 / 团队**

- DeepSeek-AI：Engram（Xin Cheng 等）、mHC（Zhenda Xie 等）的后续论文与 V4.1 / V5 报告。
- 华为：V4-Flash 上的 mHC 诊断（Pengxiang Zhao 等）；中国电信星辰 AGI Lab 的 cmHC（昇腾 C 融合算子）。
- 学术与工业界：Imperial College London（KromHC、TEMPER、Tensorizing Engram）、上海科技大学（TPHC）、ELLIS Institute Tübingen（Depth Memory、DepthBench）、MIT（Hyperloop、Latent Lattice）、ByteDance Seed（Hyper-Connections、Frac-Connections）、Microsoft（SlackTier）、Dnotitia / KAIST（Two-Bit CP）、Pine AI（User as Engram）、快手（Lngram v2）。

**会议 / 期刊**

- ICLR 2027（评审结果出来后核对第 6 章的 12 条投稿）、ICML 2027、MLSys 2027（Engram 表的服务化、mHC 的系统实现）。
- OSDI / NSDI / ASPLOS 2027：大表的分层内存与跨实例共享。
- ACL ARR：条件记忆的编辑与适配。


## 附录 方法与复现

**检索（2026-12-10）。**

- arXiv API（`export.arxiv.org`）：下列 39 条检索式，按提交日期倒序、每页 100 条、逐页取完；E11 一条例外。
- Hugging Face 论文搜索：57 条语义检索式（关键词见 `papers/mem-scan/_raw/hf_queries.txt` 与 `hf_queries_r2.txt`），每条取 120 条。
- OpenReview：5 组关键词，用来补会议投稿与收录状态（`_raw/openreview/`）。
- 继承上午两轮扫描留下的 155 份 arXiv 原始响应（2247 条），不重复请求。
- 四路合计去重 7,216 条，原始响应与解析脚本都在 `papers/mem-scan/_raw/` 与 `_scripts/`。

| 检索式 | 表达式 | 命中 | 备注 |
|---|---|---|---|
| E01 | `abs:engram AND (cat:cs.CL OR cat:cs.LG OR cat:cs.DC OR cat:cs.AR OR cat:cs.AI OR cat:cs.NI OR cat:cs.CV OR cat:cs.RO OR cat:cs.NE)` | 62 |  |
| E02 | `abs:"conditional memory"` | 62 |  |
| E03 | `(abs:"conditional memory" OR abs:"lookup memory" OR abs:"memory lookup" OR abs:"sparse lookup" OR abs:"conditional lookup") AND LLM` | 34 |  |
| E04 | `(abs:"memory layers" OR abs:"memory layer") AND LLM` | 60 |  |
| E05 | `(abs:"product-key" OR abs:"product keys" OR abs:"product key") AND abs:memory` | 14 |  |
| E06 | `(abs:"embedding table" OR abs:"embedding tables") AND LLM AND (abs:offload OR abs:offloading OR abs:serving OR abs:inference OR abs:sharding OR abs:shard OR abs:CXL OR ab…` | 20 |  |
| E07 | `abs:"n-gram" AND LLM AND (abs:memory OR abs:lookup OR abs:hash) AND (abs:inference OR abs:efficient OR abs:sparse OR abs:serving)` | 31 |  |
| E08 | `(abs:"sparse memory" OR abs:"key-value memory" OR abs:"memory tokens" OR abs:"memory-augmented") AND LLM AND (abs:inference OR abs:serving OR abs:efficient OR abs:scaling…` | 214 |  |
| E10 | `abs:memory AND abs:CXL AND LLM` | 41 |  |
| E11 | `(abs:"train-free" OR abs:"training-free") AND abs:memory AND LLM` | 491 | （只取前 200 条） |
| E12 | `(abs:"table lookup" OR abs:"look-up table" OR abs:"lookup table" OR abs:"lookup tables") AND LLM AND (abs:sparse OR abs:memory OR abs:conditional)` | 50 |  |
| E13 | `(ti:memory AND ti:layer) OR (ti:memory AND ti:layers) OR ti:"memorizing transformers" OR ti:"memory transformer" OR (ti:lookup AND (ti:LLM OR ti:LLMs OR ti:"language mode…` | 183 |  |
| E16 | `abs:sparse AND abs:lookup AND LLM AND (abs:token OR abs:tokens) AND (abs:memory OR abs:table)` | 17 |  |
| E17 | `abs:hash AND abs:"n-gram" AND LLM AND (abs:embedding OR abs:table OR abs:memory)` | 13 |  |
| E18 | `abs:prefetch AND abs:table AND (abs:LLM OR abs:LLMs OR abs:"language model") AND (abs:embedding OR abs:memory OR abs:layer)` | 5 |  |
| E21 | `abs:memory AND (abs:"scaling law" OR abs:"scaling laws") AND (abs:lookup OR abs:retrieval) AND abs:"language model"` | 5 |  |
| E23 | `(abs:"conditional computation" OR abs:"conditional sparsity" OR abs:"sparse activation") AND abs:memory AND LLM` | 46 |  |
| E24 | `(abs:"memory" AND (abs:"n-gram" OR abs:"ngram" OR abs:"n-grams") AND abs:"sparse" AND LLM AND (abs:parameters OR abs:parametric))` | 2 |  |
| E25 | `(abs:"Engram" OR abs:"conditional memory") AND (abs:"V4.1" OR abs:"V4-Flash" OR abs:"DeepSeek-V4" OR abs:"DeepSeek V4" OR abs:"DeepSeek-V3" OR abs:"MLA")` | 8 |  |
| H01 | `HC` | 156 |  |
| H02 | `abs:"manifold-constrained"` | 118 |  |
| H03 | `ti:"hyper-connection" OR ti:"hyper-connections" OR ti:hyperconnection OR ti:hyperconnections OR ti:mHC` | 76 |  |
| H04 | `abs:mHC AND LLM` | 19 |  |
| H05 | `HC AND (abs:inference OR abs:kernel OR abs:serving OR abs:quantization OR abs:latency OR abs:throughput OR abs:speculative OR abs:quantized)` | 41 |  |
| H06 | `(abs:"residual stream" OR abs:"residual streams" OR abs:"depth mixing" OR abs:"stream mixing") AND (abs:"hyper-connection" OR abs:"hyper-connections" OR abs:"multiple res…` | 14 |  |
| H07 | `abs:Sinkhorn AND (abs:transformer OR abs:"language model" OR abs:LLM OR abs:"neural network") AND (abs:residual OR abs:"hyper-connection" OR abs:"doubly stochastic" OR ab…` | 32 |  |
| H08 | `HC AND (abs:quantization OR abs:quantized OR abs:FP8 OR abs:INT8 OR abs:"low-precision" OR abs:"low precision" OR abs:"mixed precision")` | 4 |  |
| H09 | `HC AND (cat:cs.DC OR cat:cs.AR OR cat:cs.PF)` | 5 |  |
| H10 | `HC AND (abs:"mixture of experts" OR abs:MoE OR abs:"expert parallel" OR abs:"expert parallelism")` | 12 |  |
| H11 | `HC AND (abs:"state space" OR abs:SSM OR abs:Mamba OR abs:"linear attention" OR abs:RWKV OR abs:recurrent OR abs:"recurrence")` | 8 |  |
| H12 | `HC AND (abs:"tensor parallel" OR abs:"pipeline parallel" OR abs:"model parallel" OR abs:"sequence parallel" OR abs:"all-reduce" OR abs:"allreduce" OR abs:"communication o…` | 3 |  |
| H13 | `HC AND (abs:"reinforcement learning" OR abs:agent OR abs:reasoning OR abs:"post-training" OR abs:"fine-tuning" OR abs:finetuning OR abs:"supervised fine-tuning")` | 25 |  |
| H14 | `HC AND (abs:theory OR abs:theoretical OR abs:expressivity OR abs:initialization OR abs:stability OR abs:stable OR abs:"gradient flow" OR abs:"representational collapse" O…` | 60 |  |
| H15 | `HC AND (abs:Ascend OR abs:NPU OR abs:CANN OR abs:AMD OR abs:MI300 OR abs:MI355 OR abs:ROCm OR abs:Trainium OR abs:TPU OR abs:"non-NVIDIA")` | 1 |  |
| H16 | `abs:DeepSeek AND HC` | 5 |  |
| H17 | `(abs:mHC OR abs:"manifold-constrained") AND LLM AND (abs:training OR abs:pretraining OR abs:"pre-training" OR abs:"language modeling" OR abs:"perplexity")` | 24 |  |
| A01 | `au:"DeepSeek-AI" OR au:"DeepSeek AI" OR au:"Zhenda Xie" OR au:"Yixuan Wei" OR au:"Huanqi Cao" OR au:"Chenggang Zhao" OR au:"Shangyan Zhou" OR au:"Zhean Xu" OR au:"Jingyan…` | 143 |  |
| X01 | `abs:"V4.1-Flash"` | 89 |  |
| X02 | `abs:"DeepSeek-V4" AND (abs:engram OR abs:"conditional memory" OR abs:mHC OR abs:"hyper-connection" OR abs:"hyper-connections" OR abs:"manifold-constrained")` | 5 |  |

表中 HC 代表 `(abs:"hyper-connections" OR abs:"hyper-connection" OR abs:"hyperconnections" OR abs:"hyper connections" OR abs:"hyperconnection")`，LLM 代表 `(abs:LLM OR abs:LLMs OR abs:"language model" OR abs:"language models")`；完整表达式见 `papers/mem-scan/_scripts/pool_build.py`。

**去重基准。** 雷达的 104 个 arXiv 编号；108 篇扫描报告及其笔记里出现过的全部编号；注意力补充检索的两份候选池。三处都没有的才算“本次新增”。

**筛选与精读。** 标题加摘要用正则打标签（hyper-connection / mHC、Engram / conditional memory、n-gram 嵌入、记忆层、残差流），再人工分级：直接相关并下载全文的共 24 篇（2 篇在 arXiv 上没有 HTML 版，只进了扩展池），其余由精读代理按统一模板写笔记，每条数字附英文原句与行号；只在摘要层面相关的其余条目进扩展召回池。本次新精读 22 篇，写成 19 张新卡（Engram 10 + mHC 9），另 3 篇经判断关系偏弱，只进了扩展池。

**核对。** `_scripts/check_numbers.py` 把卡片里手写字段（实验对象、迁移说明、新卡摘要）中的每个数字逐个到阅读笔记与论文全文回查，对不上的只有 PR 编号与会议年份这类不在论文里的数字；`_scripts/build_report.py` 检查表格列数、代码围栏、标题前空行与卡片字段的取值范围。卡片摘要若来自上午的笔记，取的是笔记的“一句话”原文。

**过程中的两次中断。** (1) 12-10 20:45 我误启动了两个检索进程，arXiv API 立即返回 429，此后约 45 分钟被限流；改为单进程、请求间隔 5 秒、遇 429 退避 90 秒乘次数后才完成。(2) 12-10 21:54 账户达到 5 小时用量上限，6 个子代理中断，12-11 09:40 续做；中断前落盘的笔记全部完整，续做的只有 E2 组的 4 篇、H3 组的 3 篇与网页核对的 5 页。12-11 10:02 网页核对代理再次触发账户速率限制，5 页里读完 3 页，剩下 vLLM #56255 与 SGLang #24355 没有再读。

**复现。** `python3 -I _scripts/pool_build.py _raw/xml _raw/pool.json` → `hf_search.py` → `screen.py` → `make_meta.py`；`fetch_papers.sh` 与 `digest.py` 取全文；`build_report.py` 生成本文。

