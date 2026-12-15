# DeepSeek V4.1 技术雷达

> 面向 vLLM / vLLM-Ascend 的模型演进与推理系统优化全景扫描
> 截止日期：2026-12-11 · 70 条主卡 + 36 条扩展召回 + 37 篇 Indexer 专题增补 + 28 篇 Engram/mHC 专题增补 · 71 篇本地精读笔记

## 原始检索任务（Prompt）

```text
扫描全网寻找与 DeepSeek V4.1、V4.1-Flash、DeepSeek 下一代模型演进方向相关的优化论文、技术报告、官方博客、release notes、工程博客。目标有两个：一是为 vLLM / vLLM-Ascend 框架侧优化提供思路；二是提前预研 DeepSeek 下一代模型架构与推理系统演进方向。不要收窄搜索边界，允许覆盖模型架构、训练/推理系统、算子、显存、通信、服务化等方向；先广谱召回，再按相关性和可迁移性分级。

围绕但不限于以下关键词进行查找和分析：

1. 模型架构与训练：
核心架构演进：DeepSeek V4.1 / V4.1-Flash 模型定义、下一代模型演进方向
注意力机制：CED (Causal Encoder-Decoder) 、CSA2 (Compressed Sparse Attention 2) 、SWA (Sliding Window Attention) 、HCA 、MLA 、Indexer Top-K 稀疏 Attention 、Hierarchical Sparse Indexer
记忆与连接机制：Engram 条件记忆、mHC (Manifold-Constrained Hyper-Connections) 架构
稀疏专家架构：MoE 架构演进（384×top-6 等规模变化）
预测与生成范式：MTP / 多 Token 预测（作为训练/模型目标）、DSpark 草稿头（作为模型内嵌组件）

2. AI Infra 与推理框架：
算子与 Kernel 优化：FlashMLA、Mega-mHC / Mega-Attention / Mega-Gate 融合算子、fused MoE kernel、DeepGEMM、DeepSelect
KV Cache 管理与压缩：PagedAttention、Prefix Cache、FP4 KV Cache、跨层 KV 复用（CSA2 的存储侧）、SWA Bounded Replay、KV offloading / Pool / 逐层预取
批处理与调度：chunked prefill、continuous batching、DeepInfer 异步调度、结构化输出
投机解码（系统实现）：DSpark（作为 DeepInfer/SGLang 的投机解码后端）、置信度调度验证、Eagle
并行与通信：EP / Wide-EP / EPLB、冗余专家、all-to-all、Attention DP、DeepEP 通信库
PD 分离与 KV 传输：（保留，V4.1 的系统级话题）
推理框架与系统：DeepInfer（开源推理引擎）、vLLM / SGLang 适配、Engram table offloading / 跨节点分片

3. vLLM / vLLM-Ascend 落地视角（筛选优先级最高）：上述优化在 vLLM 或 vLLM-Ascend 中是否有对应实现、PR、issue、roadmap 或社区讨论；是否涉及 CANN / Ascend C 自定义算子、HCCL、NZ 格式、Ascend quantization、AscendStore、PCP/DCP 下的 KV 管理、FlashComm 兼容性。此层用于标注迁移价值，不作为召回过滤条件。

重点关注：DeepSeek 团队及成员论文、DeepSeek 官方技术报告、vLLM 官方 blog/PR、vLLM-Ascend release notes，以及上述论文/报告的被引文献和参考文献中与模型演进或 infra 优化相关的条目。对无法验证或公开信息不足的条目，标注“未证实/信息缺口”，不要臆造。

输出格式：汇总有效论文、技术报告、PR、工程博客的标题、链接、摘要，每条额外注明来源类型（论文/官方技术报告/vLLM PR/工程博客/其他）；与 DeepSeek 模型演进的关系（架构/训练/推理系统/无）；对框架侧优化的价值点（KV/算子/通信/调度/量化/服务化/无）；对 vLLM / vLLM-Ascend 的潜在启示与迁移成本（高/中/低/不适用，并给 1–2 句理由）；是否涉及 DeepInfer / DeepEP / DSpark / Engram / mHC 等 DeepSeek 系统栈组件。

最后按“高预研价值”“高框架优化价值”“Ascend 迁移优先”三个维度做简短汇总，并指出信息缺口和下一步建议追踪的团队/仓库/会议。
```

## 一句话结论

DeepSeek-V4.1-Flash 把 **Causal Encoder–Decoder、CSA2 跨层复用、FP4 KV、196B Engram、Single-Pass mHC 与 DSpark** 放进同一个模型。它不再只是“更大的 MoE”，而是一组会改变 KV 布局、层调度、host 内存与验证策略的架构约束。vLLM 上游已在三周内拿到 5.3× 吞吐，vLLM-Ascend 则刚把 950DT 的 9 步迁移路线写进 RFC #24571。

## 先看结论

1. **非对称激活是服务契约变化**：prefill 只跑 20 层编码器（8B/token），decode 跑 40 层（16B/token）；PD 两侧必须分开调参与容量规划。
2. **KV 不再按 token 线性增长**：CSA2 的 Full/Reindex/Reuse 三态、跨层共享主 KV/indexer K、FP4 主 KV 与 890 B/token，使“每层一份 KV”的 PagedAttention 假设失效。
3. **Engram 把 196B 参数搬到 host**：HBM 不再是唯一战场；瓶颈转为 host 大页、PCIe/UB 带宽、跨 DP/P/D 表共享与第 1 层约 0.3 ms 的预取窗口。
4. **DSpark 取代 MTP**：置信度头 + 硬件感知调度器为每个请求动态选验证长度，与 CUDA Graph、ZOS、recompute scheduler 耦合。
5. **vLLM 的收益主要来自 kernel 融合与 host 表**：Mega-mHC / Mega-Gate / MegaAttention / DeepSelect、SWA replay + breakable graph、Engram 异步预取/2MB 页、DEP32 CPU 侧修复。
6. **Ascend 顺序已由 RFC #24571 写死**：DeepGEMM → FlashMLA → Engram；最大限制是原生 FlashMLA 目前只支持 TP=PP=PCP=DCP=1。
7. **V4.1 Pro 未发，V5 的 Ascend 训练传闻仍是 2027**：截至 2026-12-10，最新权重是 V4.1-Flash-1017；V5 采用 Ascend 950 训练的说法来自供应链媒体，DeepSeek 与华为均未确认。

## 模型速览：V3.2 → V4 → V4.1

| 维度 | V3.2（2025-12） | V4（2026-04） | V4.1-Flash（2026-09） |
|---|---|---|---|
| 定位与规模 | V3.1-Terminus + DSA | V4-Pro 1.6T/49B；V4-Flash 284B/13B | 552B 骨干 + 196B Engram；prefill 8B / decode 16B |
| 注意力 | DSA：lightning indexer 做 token 级 Top-k（训练 k=2048），主注意力走 MLA 的 MQA 模式 | CSA（m=4，重叠压缩，Top-k 512/1024）+ HCA（m′=128，稠密）逐层交错；SWA 128 | CED：20 编码器 + 20 解码器；CSA2（压缩比 2/1，跨层共享主 KV 与 indexer K，Full/Reindex/Reuse，分层索引器）；SWA 128 |
| KV Cache | MLA latent + indexer K；128K 上下文 | FP8/BF16 混合 KV；1M 上下文；V4 KV 约为 BF16 GQA8 的 2% | FP4 主 KV + FP8 SWA；890 B/token；persistent KV 约为 V4-Flash 的 1/8 |
| MoE | DeepSeekMoE（V3 系） | 1 shared + 256/384 routed，top-6；前 3 层 hash 路由 | 1 shared + 384 routed，top-6；FP4 专家权重 |
| 残差连接 | 标准残差 | mHC：n=4，Birkhoff 双随机 + Sinkhorn | Single-Pass mHC + Mega-mHC 单 kernel |
| 投机解码 | —（V3.2 报告未展开） | MTP 深度 1 | 无 MTP；DSpark 半自回归草稿 + 置信度调度验证（block=5） |
| 上下文 | 128K | 1M | 1M |
| 系统 / 部署 | H800 线上服务 | EP/EPLB、TileLang、确定性 kernel | EPD 分离、3FS KV、ENP、Wide-EP；DeepInfer |


## A. DeepSeek 官方模型与系统栈

### O1. [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

- **来源 / 日期**：官方技术报告 · 2026-09-17
- **摘要**：V4.1 的官方技术报告。552B 骨干 + 196B Engram 参数；40 层 Causal Encoder–Decoder，prefill 激活 8B、decode 激活 16B；纯 CSA2（Full/Reindex/Reuse 三种逐层模式）+ FP4 主 KV，全局 KV 890 B/token；SWA 不持久化、用 Bounded Replay 兜底；Single-Pass mHC + Mega-mHC；DSpark 取代 MTP。预训练 45T 多模态 token，1M 上下文。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度 / 量化 / 服务化
- **DeepSeek 栈组件**：Engram / mHC / DSpark
- **迁移成本：高**。模型结构、KV 布局、逐层执行模式都与 V3/V4 不同，引擎必须按层分派 kernel 与缓存。vLLM 与 vLLM-Ascend 已有 V4.1 专用实现，但新算子与 host 表仍是高成本项。

### O2. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

- **来源 / 日期**：官方技术报告 · 2026-04-26
- **摘要**：V4 是 V4.1 的直接前身：CSA（4× 重叠压缩 + Top-K 稀疏）+ HCA（128× 重度压缩、稠密）交错，mHC 残差、MTP 深度 1、FP8/BF16 混合 KV；V4-Pro 1.6T/49B、V4-Flash 284B/13B，1M 上下文。报告把混合注意力的 KV 管理、SWA 持久化策略、EP 通信重叠写成了系统章节。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 算子 / 通信 / 调度 / 量化
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。V4 已由 vLLM/vLLM-Ascend 支持，HCA 与 MTP 路径仍是存量模型的基本盘；对 V4.1 的迁移价值主要是混合 KV 管理与层模式分派经验。

### O3. [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)

- **来源 / 日期**：官方技术报告 · 2025-12-02
- **摘要**：DSA（DeepSeek Sparse Attention）的正式报告：lightning indexer 做 token 级 Top-k，主注意力只在 MLA 的 MQA 模式 KV 上计算，核心注意力 O(L²)→O(Lk)；训练时 k=2048、128K 上下文。V4/V4.1 的 CSA/CSA2 都建立在这条线上。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：低**。DSA 的 indexer + 稀疏 MLA 接口已经沉淀到 vLLM 与 Ascend 实现中；对 V4.1 主要是理解 indexer 语义与 Top-k 训练/推理一致性，不构成新增迁移成本。

### O4. [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram)](https://arxiv.org/abs/2601.07372)

- **来源 / 日期**：官方论文 · 2026-01-12
- **摘要**：提出 conditional memory 作为 MoE 之外的第二条稀疏轴：N-gram 哈希查表 + 上下文门控 + mHC 多分支融合；寻址只依赖 token ID，100B 表放 host DRAM、异步预取，端到端吞吐损失 <3%；最优分配约 20–25% 稀疏参数给 Engram。V4.1 把表按 FP8 存储，查找行经 RDMA 直通 GPU。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度 / 量化 / 服务化
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：中**。vLLM 已有 --engram-config（cpu_offload / dp_shared_memory / THP）；Ascend 已实现共享 host 表与 RDMA。难点不在模型接入，而在大页、跨节点分片与预取窗口。

### O5. [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)

- **来源 / 日期**：官方论文 · 2025-12-05
- **摘要**：把 Hyper-Connections 的残差混合矩阵投影到 Birkhoff 双随机流形（Sinkhorn 20 次迭代），恢复恒等映射的数值稳定性；n=4 时训练 wall-time 开销 6.7%，并给出融合 kernel、重计算与 DualPipe 方案。V4/V4.1 的 mHC 与 Single-Pass/Mega-mHC 均源于此。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子 / 通信
- **DeepSeek 栈组件**：mHC
- **迁移成本：高**。推理侧需要 Mega-mHC 级别的融合 kernel 才能拿到收益；Ascend 侧必须等 DeepGEMM-Ascend 提供对应算子，否则会退化为多个小 kernel 串行。

### O6. [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147)

- **来源 / 日期**：官方论文 · 2026-07-06
- **摘要**：半自回归投机解码：DFlash 式并行草稿骨干（3 层、SWA 128）+ Markov head 建模块内依赖 + 置信度头估计前缀存活概率；调度器按引擎吞吐曲线为每个请求动态选验证长度，输出无损。V4.1 用它取代 MTP，生产 block=5。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：调度 / 算子
- **DeepSeek 栈组件**：DSpark
- **迁移成本：中**。动态验证长度与 CUDA Graph、ZOS 天然冲突；vLLM 用“两步前置信度”的异步容量估计绕开。Ascend 已实现 adaptive verification，但需要与 recompute scheduler、DSpark draft graph 对齐。

### O7. [DeepSeek-V4.1-Flash 官方发布说明（news260910）](https://api-docs.deepseek.com/news/news260910/)

- **来源 / 日期**：官方 Release Notes · 2026-09-10
- **摘要**：2026-09-10 发布 V4.1-Flash：552B MoE、MIT 开放权重、1M 上下文、原生视觉；API 名 deepseek-flash，V4-Pro 流量一度计划迁移到 Flash。给出定价、KV 压缩（HBM 1/4、SSD 1/8）与基准分数。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：服务化 / KV
- **DeepSeek 栈组件**：Engram / mHC / DSpark
- **迁移成本：低**。发布信息本身不改代码；价值在于确认 API/权重版本与 KV 口径，避免把 V4 的 FP8 KV 数字套到 V4.1 的 FP4 上。

### O8. [DeepSeek-V4.1-Flash-1017 增量更新](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

- **来源 / 日期**：官方模型卡 / 更新 · 2026-10-17
- **摘要**：2026-10-17 增量更新：自反馈 RL 训练，Terminal-Bench 4.0 31.2→42.3、DeepSWE 74.2→77.0、Agent's Last Exam 31.8→35.4；价格不变，权重同步到 HF/ModelScope。是当前 vLLM-Ascend 950DT 路径使用的 1017 checkpoint 来源。
- **与 DeepSeek 演进的关系**：训练 / 推理系统
- **框架侧价值点**：服务化
- **DeepSeek 栈组件**：Engram / DSpark
- **迁移成本：低**。Ascend 文档与 RFC 都以 1017 权重为基线；升级时主要核对 Engram 表格式、DSpark draft 参数与量化版本是否匹配。

### O9. [DeepSeek V4 Preview Release](https://api-docs.deepseek.com/news/news260424)

- **来源 / 日期**：官方 Release Notes · 2026-04-24
- **摘要**：2026-04-24 V4 预览发布说明：V4-Pro/Flash 双模型、1M 上下文、CSA/HCA 混合注意力、mHC；为后续 V4.1 的 CED 与 CSA2 定下基线。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 服务化
- **DeepSeek 栈组件**：mHC
- **迁移成本：低**。V4 预览信息用于区分“V4 存量优化”与“V4.1 新增优化”；Ascend 上 V4 Pro/Flash 仍在支持列表中，不能直接套用 V4.1 的 CED 配置。

### O10. [DeepInfer: DeepSeek 生产推理框架（开源）](https://github.com/deepseek-ai/DeepInfer)

- **来源 / 日期**：官方代码仓库 + 工程博客 · 2026-10
- **摘要**：DeepSeek 生产推理框架，Apache-2.0 开源；单集群日均 155T token。E/P/D 三级分离、四类负载均衡器、三层 KV（HBM/主机 DRAM/3FS ~100PiB、TTL 3–7 天）、Engram 独立并行组（ENP）与 RDMA 预取；另有零开销异步调度、结构化输出与 batch-invariant 推理。主要基于 vLLM 演进；KV 存储、PD 编排、跨副本 LB 未开源。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度 / 服务化
- **DeepSeek 栈组件**：DeepInfer / Engram / DeepEP / DSpark
- **迁移成本：中**。代码不能直接移植，但调度/缓存/负载均衡设计是 vLLM-Ascend 的对照系；尤其 ENP、3FS KV、四类 balancer 与 SWA replay 的生产口径。

### O11. [DeepEP EPv2 与 DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP)

- **来源 / 日期**：官方代码仓库 · 2026-04 / 2026-09
- **摘要**：EPv2 重构为 NCCL Gin 后端、全 JIT、header-only，支持 EP2048；SM 占用从 24 降到 4–6，新增 zero-SM Engram/PP/CP 原语。DeepEP-Ascend 面向 950DT，HCCL/URMA，EP8 dispatch ~373–375 GB/s。
- **与 DeepSeek 演进的关系**：推理系统 / 训练
- **框架侧价值点**：通信 / 调度
- **DeepSeek 栈组件**：DeepEP / Engram
- **迁移成本：高**。通信库是 Ascend 侧的深水区：vLLM-Ascend 已有 DeepEP 风格路径，但 EPv2 的 zero-SM Engram、PP/CP 原语尚未对齐；RFC #24571 Step 3 依赖这条线。

### O12. [DeepGEMM / DeepGEMM-Ascend 与 Mega kernels](https://github.com/deepseek-ai/DeepGEMM)

- **来源 / 日期**：官方代码仓库 · 2026-09-10
- **摘要**：统一 FP8/FP4/BF16 GEMM 与 fused MoE 库，支持 fine-grained/blockwise scaling；2026-09 增加 Sparse Indexer、Mega Gate、Mega mHC、DeepJIT；Mega MoE 把 EP dispatch、FP8×FP4 GEMM、SwiGLU、combine 融成单 kernel。DeepGEMM-Ascend 与 NVIDIA 版 API 兼容，950DT 上 dense GEMM 报告 99.8% 利用率。
- **与 DeepSeek 演进的关系**：推理系统 / 训练
- **框架侧价值点**：算子 / 通信 / 量化
- **DeepSeek 栈组件**：mHC / DeepEP
- **迁移成本：高**。vLLM 的 Mega-mHC/Mega-Gate/MegaMoE 都走 DeepGEMM；Ascend 侧必须用 DeepGEMM-Ascend 才能复现，且 UE8M0 int16 打包、NZ 布局与 NVIDIA 不同。

### O13. [FlashMLA](https://github.com/deepseek-ai/FlashMLA)

- **来源 / 日期**：官方代码仓库 · 2025–2026
- **摘要**：DeepSeek 的 MLA 注意力 kernel 库：fused RoPE、稀疏 MLA、MegaAttention；V4.1 路径用 528 B SWA + 288 B C1/C2 packed KV，并出现 v41_h128 kernel（128 query heads）为更大模型铺路。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **DeepSeek 栈组件**：无
- **迁移成本：高**。Ascend 原生 FlashMLA 路径（RFC #24599）目前只支持 TP=PP=PCP=DCP=1，是 A5 多卡部署的最大限制；现有 qsmla/mixed-quant 路径可支持 TP/PP/PCP，但性能与融合度不同。

### O14. [DeepSelect](https://github.com/deepseek-ai/DeepSelect)

- **来源 / 日期**：官方代码仓库 · 2026-09 / 2026-11
- **摘要**：DSA 的 Top-K 与 sampler 高性能实现，CUDA + Ascend，topk=512 主优化；相对 torch.topk 2–20×。Ascend 侧 v1.1.0 增加 fp32 TopK，是 RFC #24571 Step 6 替换 QLI 的基础。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：无
- **迁移成本：中**。接口是逻辑 Top-K + valid lengths，替换风险较低；Ascend 侧已有 QLI 回退与 DeepSelect 计划，主要成本在 page 边界、padded rows 与 graph replay 的正确性。

### O15. [TileKernels](https://github.com/deepseek-ai/TileKernels)

- **来源 / 日期**：官方代码仓库 · 2026-09-30
- **摘要**：TileLang 写的算子库：MoE routing、量化、Engram gate、mHC Sinkhorn、RoPE 等；同一个 Python API 支持 NVIDIA 与 Ascend 950（CANN 9.2+），是 DeepSeek 内部训练/推理在用的 kernel 集合。
- **与 DeepSeek 演进的关系**：推理系统 / 训练
- **框架侧价值点**：算子 / 量化
- **DeepSeek 栈组件**：Engram / mHC
- **迁移成本：中**。Ascend 后端与 CANN 9.2+ 绑定，可作为 mHC/Engram 算子的参考实现；但 vLLM-Ascend 的生产路径主要走 CANN/DeepGEMM-Ascend，不是直接调用 TileKernels。

### O16. [DeepSeek-V4.1-Flash 模型卡与 vLLM Recipes](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

- **来源 / 日期**：官方模型卡 / 部署配方 · 2026-10-17
- **摘要**：官方模型卡与 vLLM Recipes 部署页：552B/1M、CED、CSA2、FP4 KV、Engram、DSpark 的权威规格；给出 GPQA 90.9 等参考分数与多硬件启动命令，是 Ascend 侧精度/配置对照的基线。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：服务化
- **DeepSeek 栈组件**：Engram / mHC / DSpark
- **迁移成本：低**。主要用于配置对照与精度基线；Recipes 的 NVIDIA 并行/量化参数不能直接搬到 Ascend，需按官方 Ascend 教程重算。

## B. 架构与推理系统预研

### P1. [Looping Deeper Without Growing the KV Cache: Recurrent Depth for Causal Encoder–Decoders](https://arxiv.org/abs/2611.13378)

- **来源 / 日期**：论文（预印本） · 2026-11-09
- **摘要**：把循环深度接到 CED：循环应放在编码器（循环核包含全局 KV source 层），随机轮数训练使各轮 KV 收敛到不动点，推理只存最后一轮 KV；T=8 时每 token KV 为逐层逐轮基线的 1/36.8，但相对不循环 CED 吞吐约 1/4。质量只在 ≤340M 模型验证，552B 未验证。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：高**。如果 DeepSeek 下一代沿用 CED，循环深度是最值得预研的架构变量；引擎侧要支持“只保留最后一轮 KV”的缓存语义与循环层调度，当前 vLLM 没有对应抽象。

### P2. [IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](https://arxiv.org/abs/2603.12201)

- **来源 / 日期**：论文（预印本） · 2026-03-12
- **摘要**：DSA indexer 只保留在少数 Full 层，其余 Shared 层复用最近 Full 层的 Top-K，最多省 75% O(L²) indexer 计算，质量基本不降。是 V4.1 CSA2 Reuse 模式的直接先例。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：低**。V4.1 已在模型内实现 Reuse 模式，引擎只需按层模式复用索引；真正可迁移的是“Full/Reindex/Reuse 三态”的调度抽象，vLLM 已有雏形。

### P3. [You Only Index Once (YOIO): Cross-Layer Sparse Attention with Shared Routing](https://arxiv.org/abs/2606.06467)

- **来源 / 日期**：论文（预印本） · 2026-06-04
- **摘要**：YOCO 式共享 KV 上，单头 indexer 只算一次 token 级 Top-K，所有 cross-decoder 层复用同一路由；把跨层共享从内存扩展到路由。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：中**。与 V4.1 CED + CSA2 的“共享主 KV / 复用 Top-K”同构；可作为 Ascend 侧 decoder replay 与 indexer 复用的设计参考。

### P4. [HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing](https://arxiv.org/abs/2602.03560)

- **来源 / 日期**：论文（预印本） · 2026-02-05
- **摘要**：full 层后接 N 个稀疏层；稀疏层的 Top-K 块索引与全局 KV 都取自前一个 full 层，full 层充当 oracle，稀疏层不额外算选择/不额外占 KV。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：中**。把“稠密层做 oracle、稀疏层复用”推到极致；对 Ascend 的启发是减少每层 indexer 与 KV 写入，但需要模型训练配合，不能直接改现有 checkpoint。

### P5. [HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention](https://arxiv.org/abs/2603.28458)

- **来源 / 日期**：论文（预印本） · 2026-03-30
- **摘要**：两级层次索引：先对 mean-pool 块打分选 top-m 块，再在候选块内用原 indexer 选 top-k token；training-free、接口不变，每层 indexer 从 O(L²) 降到 O(L²/B + LmB)。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：低**。training-free 且输出接口不变，适合在 Ascend 上做 indexer 加速的 first patch；与 V4.1 的 Hierarchical Sparse Indexer 思路一致。

### P6. [Multi-layer Indexer: Overlapping Selection and Attention in DeepSeek Sparse Attention](https://arxiv.org/abs/2611.03768)

- **来源 / 日期**：论文（预印本） · 2026-11-02
- **摘要**：第 ℓ 层 attention 直接消费上一层刚算出的 Top-K，同时把本层 indexer 放到第二条 CUDA stream 与 attention/MoE 并行，去掉 decode 的“先选后注意”串行依赖；无需重训。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：中**。与 vLLM 的 mHC side-stream 重叠是同一类“旁路流”优化；Ascend 上需要双 stream 与 graph replay 支持，收益取决于 indexer 占比。

### P7. [LiteTopK: Exploiting the Curse of Dimensionality for a Fused Indexer-TopK Kernel](https://arxiv.org/abs/2607.11976)

- **来源 / 日期**：论文（预印本） · 2026-07-13
- **摘要**：利用 indexer 分数集中/长尾，在算分 kernel 里边算边过滤，只物化过阈值候选，再在幸存者中选 Top-K，避免把整张 [B,S,H,T] 分数矩阵写回 HBM。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **DeepSeek 栈组件**：无
- **迁移成本：中**。与 DeepSelect 竞争同一位置；Ascend 上可参考其“边算边筛”思路降低 HBM 带宽，但阈值分布依赖模型，需要按 V4.1 重新标定。

### P8. [LatentIndex: Cross-Layer Sharing with Layer-Specific Selection for Sparse Attention](https://arxiv.org/abs/2610.04635)

- **来源 / 日期**：论文（预印本） · 2026-10-03
- **摘要**：每 G 层共用一份由组首层隐状态投影出的 latent index cache，各层用自己的 decoder 独立打分/选 Top-K；配 hierarchical selection 进一步省 decode 打分。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子
- **DeepSeek 栈组件**：无
- **迁移成本：中**。与 V4.1 CSA2 的“共享 indexer K + 各层重打分”最接近；Ascend 侧可用来减少 indexer K 的重复存储，但需要模型结构支持。

### P9. [MLIPS: Multi-Layer Indexer Pool Sharing](https://arxiv.org/abs/2610.27438)

- **来源 / 日期**：论文（预印本） · 2026-10-20
- **摘要**：producer 层跑完整 indexer，除自己的 Top-K 外发布更大的 Top-M 候选池；后续 h 个 consumer 层只在池内重打分。不改 checkpoint，可与 CSA2 的 Reindex 组合。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：低**。不改模型、只改调度，是 Ascend 侧风险最低的 indexer 复用方案之一；可与现有 Reuse 模式叠加，先做 profile 再决定池大小。

### P10. [StreamIndex: Memory-Bounded Compressed Sparse Attention via Streaming Top-k](https://arxiv.org/abs/2605.02568)

- **来源 / 日期**：论文（预印本） · 2026-05-04
- **摘要**：指出 CSA 长上下文真正的 HBM 瓶颈是 indexer 打分写出的 [B,S,H_I,T] FP32 中间量；用融合 head-sum 的 Triton 打分核 + 分块 partition-merge Top-K 把峰值显存降到 O(B·c_S·c_T)。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **DeepSeek 栈组件**：无
- **迁移成本：中**。直接对应 V4.1 prefill indexer 的显存峰值；Ascend 上可用类似的分块 + 流式 Top-K 降低 workspace，但要适配 CANN 的 UB/L1 预算。

### P11. [IndexerStage: Staging Indexer-K across Memory Tiers for Sparse-Attention LLM Serving](https://arxiv.org/abs/2611.28625)

- **来源 / 日期**：论文（预印本） · 2026-11-21
- **摘要**：把 Indexer-K 按不可变页外置到 NVLink 对端 GPU 的 HBM，每 step 按层用固定地址执行缓冲流式搬回；原生 score/top-k/attention kernel 不改，用内存+传输预算联合准入做大 batch。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：高**。思路可平移到 Ascend 的 HCCL/UB 对端 HBM，但需要 Ascend 侧的点对点内存访问与固定地址执行缓冲；短期更适合做预研而非生产。

### P12. [IndexServe: Disaggregating the Indexer as a Service for Efficient Sparse-Attention LLM Serving](https://arxiv.org/abs/2611.41127)

- **来源 / 日期**：论文（预印本） · 2026-11-30
- **摘要**：把 Indexer-K 的存储与 scan/select 计算从 decode 实例剥离，做成超节点上的共享 Indexer Service；每层每步只传约 16 KiB 定长 payload，并在图 replay 内远程调用；在 Ascend A3 + vLLM Ascend sparse offloading 上验证。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：高**。这是本批论文里与 Ascend 最贴合的一篇：已在 A3/CloudMatrix384 上验证。可作为 RFC #24571 之后的“Indexer 服务化”预研，但依赖超节点共享内存语义。

### P13. [Twindex: Index Cache Offloading with Coarse-to-Fine Selection](https://arxiv.org/abs/2611.25078)

- **来源 / 日期**：论文（预印本） · 2026-11-18
- **摘要**：主 KV 下放 host 后 indexer cache 成为 HBM 瓶颈（1M 时占 V4.1 每请求 HBM 的 75%）；HBM 只留 compact copy，先选候选，再在 host 原始行上精选 top-k。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：中**。直接量化了 V4.1 的 indexer K 内存压力；Ascend 的 host KV pool 可复用“compact copy + 候选 + 精选”两级结构，但要注意 host 带宽。

### P14. [XPool: A Zero-Redundancy, Near-Zero-Overhead Multi-Tier KV Pool](https://arxiv.org/abs/2612.05921)

- **来源 / 日期**：论文（预印本） · 2026-12-03
- **摘要**：把 GPU-as-Cache 的多层 KV 改成 GPU-as-Capacity：每个 main KV 条目稳态只驻留一个 tier，容量从 C 变 C+G；用 decode CUDA Graph 内 token 级 KV 管理与 PCIe Manager 把双向交换藏到 MoE 后面。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **DeepSeek 栈组件**：无
- **迁移成本：高**。对 Ascend 的 KV Pool 设计是重要反例：当前 Memcache/Mooncake 多为“host 全量 + GPU 热副本”，XPool 的零冗余思路可省 HBM，但需要细粒度迁移与 graph 内管理。

### P15. [AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k](https://arxiv.org/abs/2612.01233)

- **来源 / 日期**：论文（预印本） · 2026-12-01
- **摘要**：按 attention coverage 给每层只配需要的 indexer head 数（V3.2 平均 15.6/64），并把 key 打分与精确 top-k 融成单遍 kernel；vLLM 插件，8×H200 TTFT 最高 1.52×（原生窗口）/1.76×（1M）。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：中**。以 vLLM 插件形式实现，迁移路径清晰；Ascend 侧可先做 per-layer head 配置的离线标定，再决定是否改 kernel。

### P16. [Pooling Engram Conditional Memory in Large Language Models using CXL](https://arxiv.org/abs/2603.10087)

- **来源 / 日期**：论文（预印本） · 2026-03-10
- **摘要**：把 Engram 表从每机一份 host DRAM 搬到 CXL 交换机共享内存池，多机共享一份；Engram 的 KB 级细粒度只读访问适合 CXL load/store，SGLang 端到端吞吐接近 DRAM。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。CXL 池化是 Engram 的长期方向，但当前 Ascend 平台没有对应 CXL 语义；短期应关注 host DRAM 共享 + RDMA，而不是直接照搬。

### P17. [Scaling Engram Inference with Tiered CXL Memory and Cross-Block Execution (FlexEngram)](https://arxiv.org/abs/2611.37738)

- **来源 / 日期**：论文（预印本） · 2026-11-27
- **摘要**：FlexEngram 按 block 访问窗口把 Engram 行分层放 CXL-DRAM/CXL-PCM，多实例共享；用更早一层隐状态提前执行依赖隐状态的 gate/conv，与 backbone 后续 block 并行。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。分层介质与跨 block 提前执行的思想可借鉴到 Ascend 的 host/SSD 分层，但 CXL-PCM 硬件不在当前路线图内。

### P18. [Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines (SlackTier)](https://arxiv.org/abs/2611.13413)

- **来源 / 日期**：论文（预印本） · 2026-11-10
- **摘要**：在发布版 V4.1-Flash 上实测两张 Engram 表的预取窗口：第 1 层约 0.3 ms、第 14 层约 9.3 ms，相差 30×；提出按 per-layer prefetch deadline 放表，SlackTier 把查找在 step 开始发出并包进 decode CUDA graph。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。这是 Ascend 上最可直接落地的 Engram 优化：第 1 层窗口极短，必须在 step 开始就发预取；vLLM-Ascend 已有 multistream_engram_overlap，可对照其 deadline 调度。

### P19. [Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory (GateRQ)](https://arxiv.org/abs/2610.35985)

- **来源 / 日期**：论文（预印本） · 2026-10-26
- **摘要**：Engram 量化误差应按 gate 加权：高频 n-gram 的 gate 小、长尾实体 gate 大，“高频多给比特”会适得其反；每行存 3 级 1-bit 残差码，第 1 级留 GPU 算 gate，只对高排名查找读更深一级；V4.1-Flash 表显存 23.6→3.04 GiB/卡。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：量化 / KV / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。Ascend 上 Engram 表以 INT8/FP8 存放，GateRQ 的“按 gate 分配精度”可显著降 host/PCIe 压力；但需要自定义解压 kernel，短期可先做离线量化评估。

### P20. [Many Sites, Rich Gates / Chorus: 把 Engram 从两层扩展到多层](https://arxiv.org/abs/2612.13575)

- **来源 / 日期**：论文（预印本） · 2026-12-08
- **摘要**：两条把 Engram/PLE 从两层扩展到多层的路线：Many Sites 让几乎所有层用本层隐状态逐通道 gate 读取共享哈希表，等参数质量优于 Engram，但每 token 读表量高十几倍；Chorus 全网络只保留一组 n-gram 表 + 逐层 gate，用小 87% 的表超过 Engram。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：高**。如果下一代模型把 Engram 铺到更多层，host 读带宽与预取窗口会成为主瓶颈；当前 V4.1 只有两层，Ascend 实现不必立即支持多层，但应在架构上留出 per-layer table 的抽象。

### P21. [HyperDFlash: Hyper-Connection-Aligned Block Speculative Decoding](https://arxiv.org/abs/2606.26744)

- **来源 / 日期**：论文（预印本） · 2026-06-25
- **摘要**：把 DFlash 式块并行草稿器适配到 V4 的 mHC 残差流：用 LM head 前“折叠前”的多路残差作条件，并用继承 hc_head 权重的门控约简器折叠，配前两位置 KL 蒸馏。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：mHC / DSpark
- **迁移成本：中**。V4.1 的 DSpark 草稿器也跑在 mHC 上；HyperDFlash 的“折叠前残差作条件”可用来提升接受率，但需要改 draft 模型与训练。

### P22. [Adapting Tree-Structured Speculative Decoding to DeepSeek-V4](https://arxiv.org/abs/2609.24698)

- **来源 / 日期**：论文（预印本） · 2026-09-21
- **摘要**：在 SGLang V4-Flash 流水线实现 EAGLE-3/MTP 风格树形投机，关键是在多候选分支间保持 CSA/HCA 在线压缩状态一致；同验证预算下接受长度 +11.0–18.6%，吞吐最高 +18.5%。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：调度 / 算子
- **DeepSeek 栈组件**：DSpark
- **迁移成本：中**。V4.1 用 DSpark 而非 MTP，但“多分支共享压缩状态”的问题同样存在；Ascend 若要做树形验证，需先解决 packed KV 与 replay 的分支一致性。

### P23. [DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity](https://arxiv.org/abs/2611.34776)

- **来源 / 日期**：论文（预印本） · 2026-11-25
- **摘要**：块并行草稿器不建自己的上下文 KV，直接读配对目标层已缓存的 KV latent，并沿用该层 indexer 的 Top-K（KV sharing + Index sharing）；长上下文下草稿成本不随长度增长。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：DSpark
- **迁移成本：中**。与 V4.1 “DSpark 草稿器自带 128 SWA、不共享目标 Top-K”相反，DFly2 指出共享可大幅降草稿成本；Ascend 上可评估在 DSpark 中复用目标 KV 的可行性。

### P24. [Move the Query, Not the Cache: Cross-Instance Latent and Sparse Attention Redistribution](https://arxiv.org/abs/2606.01502)

- **来源 / 日期**：论文（预印本） · 2026-05-31
- **摘要**：当 query 与 KV 块不在同一卡时，MLA 的窄隐向量使“把 query 发过去、在持有者上算部分注意力再合并”通常比搬 cache 便宜 1–2 个数量级；给出 H100+IBGDA 上的代价模型与闭式判据。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：通信 / KV / 调度
- **DeepSeek 栈组件**：无
- **迁移成本：高**。对 Ascend 的 PCP/DCP 与 PD KV 传输是重要的替代思路：不一定搬 KV，可以把 query 送到 KV 所在 rank；但需要算子支持分布式部分注意力与 LSE 合并。

### P25. [On the Limitations of Non-GPU AI Accelerators for Large-Model Inference: Huawei Ascend Field Study](https://arxiv.org/abs/2607.08215)

- **来源 / 日期**：论文（预印本） · 2026-07-09
- **摘要**：在 16×Ascend 910 + CANN + vLLM-Ascend 0.13 上部署 V4-Flash 的 LLM-as-judge 与 VLM 负载，需要 12 个源码级补丁、关闭若干吞吐特性并加看门狗；归纳 8 类平台级局限，是 Ascend 迁移风险的实证清单。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：服务化 / 算子 / 通信
- **DeepSeek 栈组件**：无
- **迁移成本：不适用**。这是目前少有的 Ascend 实证研究，虽然版本较旧（0.13），但 8 类局限在 950 上仍值得逐条核对；可作为迁移风险检查表。

### P26. [Can KV Cache Be Reused Across Model Updates? A DeepSeek-V4-Flash Case Study](https://arxiv.org/abs/2611.14051)

- **来源 / 日期**：论文（预印本） · 2026-11-10
- **摘要**：模型只做后训练滚动更新时，新模型直接消费旧模型 prefix KV：检索类任务兼容性随前缀变长下降，自然文本续写基本稳定；V4.1-Flash→1017 在 512–32K NIAH 接近 native，128K–512K 开始落后。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **DeepSeek 栈组件**：无
- **迁移成本：中**。Ascend 的 KV Pool/prefix cache 在模型热更新时需要失效策略；这篇给出“短前缀可复用、长前缀需重算”的边界，可作为缓存版本管理的依据。

## C. vLLM 工程落地

### V1. [DeepSeek-V4.1-Flash on vLLM: 5x Agentic Throughput Since Day 0](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)

- **来源 / 日期**：vLLM 工程博客 · 2026-10-07
- **摘要**：day-0 后三周：低并发 1.9×、150 TPS 约束下 5.3× 吞吐（AgentX）。关键：SWA bounded replay + breakable CUDA graph（TTFT ~30%↓）、Mega-mHC/Mega-Gate/MegaAttention/DeepSelect、mHC 多流重叠、Engram 异步预取/共享 host 表/THP。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度 / 服务化
- **DeepSeek 栈组件**：Engram / mHC / DSpark
- **迁移成本：中**。这是 vLLM 侧最完整的优化清单，可直接作为 Ascend 的对照表；但所有数字在 GB200/GB300 上测得，Ascend 收益需逐项重测。

### V2. [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer and Scales to GB300 NVL72](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)

- **来源 / 日期**：vLLM 工程博客 · 2026-10-23
- **摘要**：GB300 NVL72 + P/D + Wide-EP：954K tok/s/GPU @ P90 196 tok/s/user，7.9× 单机；decode 与 DeepInfer 差距 <6%。关键：DeepSelect prefill top-k、layer-20 replay、2MB Engram pages、EPLB（balancedness 0.35→0.94）、NIXL push、recursive-doubling CPU all-reduce、准入限流。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：通信 / 调度 / KV / 服务化
- **DeepSeek 栈组件**：Engram / mHC / DeepEP
- **迁移成本：中**。Wide-EP + PD 是 Ascend 大集群的直接参考；其中 CPU 调度修复（NIXL/all-reduce/准入）多为通用代码，理论上可移植，但 Ascend 没有 symm_mem 等价后端。

### V3. [DeepSeek-V4.1-Flash on Vera Rubin NVL72: 58x Throughput vs. GB300 NVL72](https://vllm.ai/blog/2026-11-12-deepseek-v41-flash-vera-rubin)

- **来源 / 日期**：vLLM 工程博客 · 2026-11-12
- **摘要**：Vera Rubin NVL72：1.7M tok/s/GPU @ 387 tok/s/user（58× GB300 同交互点）、峰值 2.52M、单用户 1810 tok/s；Rubin 双内存域 + SM107 packed FP4 + rack-wide Mooncake KV + Engram 表跨 tray 分片，prefix hit 96.5–97%。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 通信 / 服务化
- **DeepSeek 栈组件**：Engram / mHC / DeepEP
- **迁移成本：高**。大量优化依赖 Rubin 的双内存域与 SM107，Ascend 无法直接复用；可借鉴的是“rack-wide KV + Engram 表跨 tray 分片”的系统结构。

### V4. [vLLM issue #57448: [Model Support] DeepSeek V4.1 Tracking Issue](https://github.com/vllm-project/vllm/issues/57448)

- **来源 / 日期**：vLLM Issue · 2026-09-17
- **摘要**：V4.1 模型支持 tracking issue，列出 kernel 集成（MegaAttention #56935、sparse logits #56254、DeepSelect #56464、Mega-mHC #56962、Mega-Gate #56266、GVR2 #57109）、性能修复（MegaMoE padding #57204、DSpark #57432）与其它优化（SWA replay、ViT graph、GeMM-RS、AG、Engram、mHC+AllReduce）。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 通信 / 调度 / 量化
- **DeepSeek 栈组件**：Engram / mHC / DSpark
- **迁移成本：低**。这是 vLLM 上游 V4.1 工作的总索引，适合逐项对照 Ascend 的已实现/缺失；注意 checklist 的勾选状态不完整，需以 PR 为准。

### V5. [vLLM issue #56217: DeepSeek-V4.1-Flash Kernels Integration & Optimization Tracker](https://github.com/vllm-project/vllm/issues/56217)

- **来源 / 日期**：vLLM Issue · 2026-09-10
- **摘要**：V4.1 kernel 集成 tracker，2026-09-10 创建、10-27 以 completed 关闭；分工 DeepGEMM（Mega-Gate/Mega-mHC）、Sparse Indexer、DeepSelect、FlashMLA。后续追踪转入 #57448。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / KV
- **DeepSeek 栈组件**：无
- **迁移成本：低**。记录了 kernel 集成的分工与关闭时间，可用于判断哪些优化已进入上游；对 Ascend 的启示是“先接 DeepGEMM，再接 FlashMLA/DeepSelect”。

### V6. [vLLM PR #56962: Integrate Mega-mHC from DeepGEMM for DeepSeek V4.1](https://github.com/vllm-project/vllm/pull/56962)

- **来源 / 日期**：vLLM PR · 2026-09
- **摘要**：把 mHC 的 post step + delayed-pre step + RMSNorm 融成单 kernel，替换 TileLang 路径并保留 fallback；GB200 上比 TileLang 1.14–1.51×，H=7168/64 token 22.37→14.85 µs；E2E TP4 C32 输出吞吐 +3.7%/5.0%。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：高**。Ascend 侧对应 RFC #24571 Step 1（#24151），需要 DeepGEMM-Ascend 提供 BF16/FP8 MegaMHC；否则只能保留多 kernel 串行，收益拿不到。

### V7. [vLLM PR #56266: Integrate Mega-Gate from DeepGEMM](https://github.com/vllm-project/vllm/pull/56266)

- **来源 / 日期**：vLLM PR · 2026-09
- **摘要**：融合 MoE router 的 gate GEMM、expert scoring、bias、top-k，去掉单独 top-k launch 与 score round-trip；中等 batch 1.18–1.31× kernel 加速。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：无
- **迁移成本：高**。Ascend 侧对应 RFC Step 2（#24148）；MegaGate 与 MegaMoE 通常一起接，单独接的收益有限，建议与 DeepGEMM-Ascend 版本节奏绑定。

### V8. [vLLM PR #56935 / #56254 / #56464: MegaAttention、Sparse MQA logits、DeepSelect](https://github.com/vllm-project/vllm/pull/56935)

- **来源 / 日期**：vLLM PR · 2026-09
- **摘要**：MegaAttention 单 launch + NVFP4 压缩 KV（比 FP8 小 45%，kernel 效率 1.45×）；Sparse MQA logits 固定 16K 候选（512K 上下文 14–23×）；DeepSelect 集成（top-k 2–20×）。三件套构成 V4.1 注意力/索引主路径。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 量化
- **DeepSeek 栈组件**：无
- **迁移成本：高**。Ascend 侧对应 RFC Step 5/6（#24599/#24482）；MegaAttention 的 NVFP4 KV 在 Ascend 上要换成 MXFP/INT8 路径，DeepSelect 可用 Ascend 版替代。

### V9. [vLLM PR #61868: DeepSeek-V4.1-Flash Specialized Decode on GB300](https://github.com/vllm-project/vllm/pull/61868)

- **来源 / 日期**：vLLM PR · 2026-10
- **摘要**：GB300 专用 decode 路径：TP4、DSpark 5 draft、FULL graph 最多 384 行；batch 1/8/32 decode step 快 18.3%/13.7%/11.3%。优化包括 MXFP8 注意力输入融合、MoE finalize 延迟、CuTe DSL MoE front + tcgen05 GEMM、split-K BF16、共享稀疏索引表、side-stream indexer/compressor。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度 / 量化
- **DeepSeek 栈组件**：DSpark / mHC
- **迁移成本：高**。NVIDIA 专用路径不能直接移植；Ascend 需要自己的 latency-specialized decode（RFC Step 7/8），但“按小 batch 特化 + 融合输入准备”的方法论可复用。

### V10. [vLLM PR #59894 / #62240 / #62359: Prefill 三项优化](https://github.com/vllm-project/vllm/pull/59894)

- **来源 / 日期**：vLLM PR · 2026-10
- **摘要**：prefill 三项：layer-20 replay（32K 新 token +19.9%）、共享 Engram host 表 2MB 页（+2.8%）、DeepSelect prefill top-k（32K +15.6%）；合计 4K–64K 区间 +35.6–43.9%。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。layer-20 replay 与 V4.1 的 CED 结构强绑定，Ascend 已支持 SWA bounded replay；2MB 大页与 DeepSelect 也都已在 Ascend 路线中，属于可优先复现的三项。

### V11. [vLLM PR #61121 / #61767 / #61725 + EPLB #62009 / #61395: DEP32 CPU 瓶颈](https://github.com/vllm-project/vllm/pull/61121)

- **来源 / 日期**：vLLM PR · 2026-10
- **摘要**：DEP32 CPU 瓶颈三修：NIXL push + UCX scatter-gather（141K→440K tok/s/GPU）、recursive-doubling CPU all-reduce（10.8→1.5 ms/step）、每步准入限流（460K→516K tok/s/GPU）；配套 EPLB symm_mem 后端（#62009）与 target/draft 异构专家 EPLB（#61395）。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：通信 / 调度 / 服务化
- **DeepSeek 栈组件**：DeepEP
- **迁移成本：中**。CPU 调度代码是通用的，Ascend 可直接受益；但 symm_mem 后端在 Ascend 上没有等价物，EPLB 仍需走 #23450 的 adapter 路线。

### V12. [vLLM PR #66497 / #68366: A100/H100 与 B300 DEP 专用 decode](https://github.com/vllm-project/vllm/pull/66497)

- **来源 / 日期**：vLLM PR · 2026-11
- **摘要**：把 V4.1 支持扩展到 A100/H100（SM80/SM90）与 B300 DEP2/4/8 专用 decode；说明 V4.1 优化不只在 GB300/Rubin，Hopper 上也有 opt-in 的 528/288 紧凑 KV 路线（#72338）。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 调度
- **DeepSeek 栈组件**：DSpark
- **迁移成本：中**。Ascend A2/A3 的算力与 Hopper 更接近，Hopper 路径的 528/288 KV 与专用 decode 更有参考价值；但 SM80/SM90 kernel 不能复用。

### V13. [vLLM Recipes: DeepSeek-V4.1-Flash](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)

- **来源 / 日期**：官方部署配方 · 2026-11
- **摘要**：官方 Recipes 给出 H100/H200/B200/GB200/GB300/B300/MI300X/MI325X/MI350X/MI355X 等启动命令与并行/量化/投机配置，是 Ascend 配置对照与回归基线。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：服务化
- **DeepSeek 栈组件**：Engram / DSpark
- **迁移成本：低**。用于查 NVIDIA 侧的推荐并行/量化组合；Ascend 的 DP/TP/EP 切分与 NVLink 拓扑不同，不能照搬。

## D. vLLM-Ascend 迁移现场

### S1. [vllm-ascend RFC #24571: DeepSeek V4.1 Flash Performance Roadmap on Ascend 950](https://github.com/vllm-project/vllm-ascend/issues/24571)

- **来源 / 日期**：vLLM-Ascend RFC · 2026-12-04
- **摘要**：Ascend 950 上 V4.1-Flash 的 9 步性能路线：DeepGEMM+MegaMHC → MegaMoE/MegaGate → Cross-DP Engram → BF16 LMHead → FlashMLA/KV/WoA/WoB → QLI→DeepSelect → target/draft slot metadata → attention input projections → 集成验证。给出依赖图、PR 范围与验证要求；核心限制是原生 FlashMLA 目前 TP=PP=PCP=DCP=1。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 通信 / 调度 / 量化
- **DeepSeek 栈组件**：Engram / mHC / DSpark / DeepEP
- **迁移成本：高**。这是 Ascend 侧最重要的单一文档，直接给出 P0/P1 顺序与验收标准。当前多项 PR 仍 Open/Draft，集成验证（真实 PD 精度、八节点 BS64）未完成。

### S2. [vLLM-Ascend v0.32.0rc1 Release](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.32.0rc1)

- **来源 / 日期**：vLLM-Ascend Release · 2026-11-10
- **摘要**：2026-11-10：新增 Ascend 950DT 对 V4.1-Flash 的模型执行支持；W8A8、DSpark 投机、SWA bounded replay、单/多机、P/D 分离、KV Cache Pool；torch.compile 与 SFA 正确性/性能改进。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：服务化 / 算子 / KV
- **DeepSeek 栈组件**：DSpark / mHC
- **迁移成本：中**。950DT 的首个可用版本，适合作为 A5 验证基线；但 950DT 是新一代硬件，CANN/驱动版本与 A2/A3 不同，不能混用镜像。

### S3. [vLLM-Ascend v0.34.0rc1 Release](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1)

- **来源 / 日期**：vLLM-Ascend Release · 2026-12-03
- **摘要**：2026-12-03：950DT 扩展 MXFP 量化；DSpark adaptive verification；1M 上下文；shared host Engram 表在 4 节点 A3 3P1D 降 host 内存约 75%；HiSparse host-backed KV offload；Mooncake V2 pull 默认 request 模式。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：量化 / KV / 调度 / 服务化
- **DeepSeek 栈组件**：Engram / DSpark / mHC
- **迁移成本：中**。v0.34 把 V4.1 的关键能力（自适应投机、共享 Engram、MXFP）补齐，是当前 Ascend 侧的推荐 RC；注意 RC 不承诺生产，CANN 9.3 升级需整体评估。

### S4. [vLLM-Ascend 文档：DeepSeek-V4.1-Flash 模型教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)

- **来源 / 日期**：vLLM-Ascend 文档 · 2026-12-01
- **摘要**：V4.1-Flash Ascend 教程：A2/A3/950DT 的硬件表、权重、镜像、单机/PD/PCP/Wide-EP 配置与 Limitations。明确 A3 单机 DP4/TP4、950DT DP8/TP1/EP8；Prefill 用 stair EPLB + 16 冗余专家，Decode 用 recompute scheduler；生产性能与任务级精度评估尚未完成。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：服务化 / 调度 / KV
- **DeepSeek 栈组件**：Engram / DSpark / mHC
- **迁移成本：低**。所有 Ascend 配置的第一手来源；其中“PD 示例不推荐生产”“无生产性能基线”是重要限制，做方案时要写进风险。

### S5. [vLLM-Ascend PR #22575: DeepSeek-V4.1-Flash 950DT 1P1D Recipe](https://github.com/vllm-project/vllm-ascend/pull/22575)

- **来源 / 日期**：vLLM-Ascend PR · 2026-11-20
- **摘要**：950DT 1P1D recipe：DP8/TP1 + EP、data-parallel multi-port external LB、MooncakeHybridConnector KV、FP8 1017 checkpoint、v0.32.0rc1-a5 镜像。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：服务化 / 通信
- **DeepSeek 栈组件**：DSpark
- **迁移成本：低**。可直接作为 950DT PD 的起点配置；但它是 recipe 不是生产验证，KV 传输与 LB 端口需按集群实际调整。

### S6. [vLLM-Ascend PR #21137: DSpark Adaptive Verification for DeepSeek-V4.1](https://github.com/vllm-project/vllm-ascend/pull/21137)

- **来源 / 日期**：vLLM-Ascend PR · 2026-11
- **摘要**：为 V4.1 增加 DSpark adaptive verification；后续 v0.34 把它作为默认能力，动态调 draft depth、不损精度，并降低 decode metadata 开销。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：调度 / 算子
- **DeepSeek 栈组件**：DSpark
- **迁移成本：中**。Ascend 已把 DSpark 动态验证做成正式能力；下一步是让它与 recompute scheduler、DSpark draft graph、PCP/DCP 元数据同时工作，而不是只在单机生效。

### S7. [vLLM-Ascend PR #21623 / #20612: Shared Host Engram Tables](https://github.com/vllm-project/vllm-ascend/pull/21623)

- **来源 / 日期**：vLLM-Ascend PR · 2026-11
- **摘要**：#21623 为 A3 共享 Engram 表加本地 host VMM；#20612 通过 RDMA 在 P/D 实例间共享 A2/A5 host 表。两者对应 RFC Step 3 的 Cross-DP Engram，也是 host 大页/内存池问题的来源。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度
- **DeepSeek 栈组件**：Engram / DeepEP
- **迁移成本：高**。跨 DP/P/D 共享 Engram 表是 Ascend 的独有难点：24 个 head 无法在 16 个逻辑设备间均分，必须 host 共享；大页不足会直接报 207001/EL0018。

### S8. [vLLM-Ascend PR #22988 / #22024: Layerwise KV Pool / Offload](https://github.com/vllm-project/vllm-ascend/pull/22988)

- **来源 / 日期**：vLLM-Ascend PR · 2026-11
- **摘要**：#22988 为 V4.1 启用 Mooncake layerwise pooling；#22024 支持 V4 layerwise KV offload。注意 A2 文档明确 V4.1 CED 混合注意力不支持 layerwise KV pool，必须 use_layerwise=false；AscendStoreConnector 用于 Memcache/远程 KV 池。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 服务化
- **DeepSeek 栈组件**：无
- **迁移成本：中**。V4.1 的 CED 结构对逐层 KV 存取不友好，A2 上只能非 layerwise；950DT/A3 的 layerwise 能力要按具体 attention backend 验证，不能一概而论。

### S9. [vLLM-Ascend PR #21442 / #21660 / #21953 / #22165 / #21830: 算子与布局适配](https://github.com/vllm-project/vllm-ascend/pull/21442)

- **来源 / 日期**：vLLM-Ascend PR · 2026-11
- **摘要**：Ascend 侧算子/布局适配：A3 融合 rotated Engram gate（#21442/#21660）、DSpark MXFP8 main_proj 与 DSA wo_a 布局（#21953）、V4/V4.1 wo_a NZ 模式（#22165）、A5 indexer QW prologue 自动开启（#21830）。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 量化
- **DeepSeek 栈组件**：Engram / DSpark
- **迁移成本：中**。这些是 Ascend 特有的 layout/quant 适配，直接决定 kernel 能否走快路径；NZ 模式与 MXFP8 的兼容性是 RL/权重重载时的常见坑。

### S10. [vLLM-Ascend PR #23017 / #19284 / #20374: MegaMoE Buffer、PP 与 PCP](https://github.com/vllm-project/vllm-ascend/pull/23017)

- **来源 / 日期**：vLLM-Ascend PR · 2026-11
- **摘要**：MegaMoE buffer 在 V4.1 DSpark 上共享（#23017）；MRV2 PP 任意层切分（#19284）；PCP prefill cache 行本地压缩（#20374）。这些是长上下文/多机部署的底座修复。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：通信 / KV / 调度
- **DeepSeek 栈组件**：DSpark
- **迁移成本：中**。PP 任意层切分对 V4.1 的 20+20 CED 结构很重要；PCP cache 压缩直接影响 1M 上下文 prefill。三者都是“没有就掉性能/掉正确性”的底座项。

### S11. [vLLM-Ascend PR #17927 / #16899 / #18081: V4.1 MRV2 与 torch.compile](https://github.com/vllm-project/vllm-ascend/pull/16899)

- **来源 / 日期**：vLLM-Ascend PR · 2026-10
- **摘要**：V4.1 在 Model Runner V2 上的支持（#16899/#17927）、torch.compile（#18081）；v0.30 起 V4.1 是旗舰模型，启动优化包括 in-place RoPE、复用 filtered RoPE lookups、去掉冗余 indexer/SP 拷贝。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：调度 / 算子
- **DeepSeek 栈组件**：Engram / DSpark
- **迁移成本：低**。MRV2 是 Ascend 后续所有优化的执行底座；如果仍跑 V1 runner，很多 V4.1 新特性（DSpark adaptive、Engram shared）不可用。

## E. 跨框架生态对照

### E1. [SGLang Cookbook: DeepSeek-V4.1](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1)

- **来源 / 日期**：生态工程文档 · 2026-12-04
- **摘要**：SGLang Cookbook 的 V4.1 页面：dsv4 后端、DSpark 三阶段 draft、Engram host placement/peer_read、SWA replay、PD/HiCache 配置；Ascend A3/A5 单元标注 Verification In Progress，且显式关闭多项 mHC/融合开关。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度 / 服务化
- **DeepSeek 栈组件**：Engram / DSpark / mHC
- **迁移成本：中**。SGLang 的 Ascend 单元是 vLLM-Ascend 的直接对照：TP16/A3、TP8/A5 的切分哲学不同，且关闭了 TileLang/DeepGEMM mHC 开关，说明 Ascend 融合算子仍未打通。

### E2. [TensorRT-LLM: DeepSeek-V4 on NVIDIA Blackwell](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.html)

- **来源 / 日期**：生态工程博客 · 2026
- **摘要**：NVIDIA 的 V4 Blackwell 优化博客：CSA/HCA 三类层、双 KV pool 统一 MLA kernel、per-query topk_lens、fused compressor、mHC 边界融合、CuTe DSL GEMM、MTP；CSA prefill 1.31×、HCA generation 1.21×（B200 FP8 KV）。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：mHC
- **迁移成本：低**。实现思路可交叉验证 V4 的 CSA/HCA 语义与 dual-pool KV 布局；具体 kernel 是 NVIDIA 专属，Ascend 不能复用。

### E3. [llama.cpp PR #24162: DeepSeek V4 Support](https://github.com/ggml-org/llama.cpp/pull/24162)

- **来源 / 日期**：生态 PR · 2026
- **摘要**：llama.cpp 为 V4 实现 CSA/HCA 双 cache 与 sparse attention；是独立于 vLLM/SGLang 的第三份开源实现，可用于交叉验证 KV 布局与 top-k 语义。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子
- **DeepSeek 栈组件**：无
- **迁移成本：低**。适合做正确性对照，不适合作为性能基线；其 [swa | compressed] 双 cache 结构可帮助理解 V4.1 的 528/288 布局。

### E4. [InferenceX / SemiAnalysis: DeepSeek-V4.1-Flash Benchmarks](https://inferencex.semianalysis.com/run/deepseek-v41-flash-on-gb300-nvl72)

- **来源 / 日期**：第三方基准 · 2026-11
- **摘要**：SemiAnalysis InferenceX 的 V4.1-Flash 基准页（GB300 NVL72、H200、MI325X 等），给出 vLLM/SGLang/Dynamo 的吞吐-交互曲线与成本；用于校准 vLLM 博客数字与 Ascend 对标。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：服务化
- **DeepSeek 栈组件**：无
- **迁移成本：低**。第三方口径比厂商博客更可比，但仍是 NVIDIA 平台；Ascend 需要自己的 InferenceX 式曲线，不能直接用这些数字做结论。

## F. 高预研价值：下一代模型会往哪走

| 方向 | 代表工作 | 关键证据 | 对下一代 / 引擎的含义 |
|---|---|---|---|
| CED 的下一步：循环深度 | Looped CED（2611.13378） | 循环放编码器、只保留最后一轮 KV；T=8 时 KV 为逐层逐轮基线的 1/36.8，但相对不循环 CED 吞吐约 1/4；质量仅在 ≤340M 模型验证 | 若下一代沿用 CED，循环深度比“继续加层”更省 KV；引擎需要“循环层 + last-round KV”的新缓存语义 |
| Engram 的内存层级 | CXL pooling（2603.10087）、FlexEngram（2611.37738）、SlackTier（2611.13413）、GateRQ（2610.35985） | 两张表预取窗口 0.3–9.3 ms；GateRQ 把表显存 23.6→3.04 GiB/卡；CXL 池化吞吐接近 DRAM | 下一代可能把 Engram 铺到更多层；Ascend 应先做 host 大页 + RDMA + per-layer deadline |
| 跨层索引复用 | IndexCache / YOIO / HySparse / LatentIndex / MLIPS | 最多省 75% indexer 计算；V4.1 的 Full/Reindex/Reuse 已在模型内落地 | 引擎要把“层模式”作为一等调度维度 |
| Indexer 卸载与服务化 | IndexServe（2611.41127）、IndexerStage（2611.28625）、Twindex（2611.25078）、XPool（2612.05921）、LeanSparse（2611.04671） | 1M 上下文时 indexer cache 占 V4.1 每请求 HBM 的 75%；IndexServe 在 Ascend A3 上验证 | 长上下文服务会把 indexer 从 decode 实例剥离；Ascend 超节点适合做共享 Indexer Service |
| 投机解码与稀疏注意力协同 | DSpark（2607.05147）、DFly2（2611.34776）、Tree SD V4（2609.24698）、HyperDFlash（2606.26744） | 树形接受长度 +11–18%；DFly2 让草稿成本不随长度增长；DSpark 生产 block=5 | 草稿器可能直接复用目标 KV/Top-K；引擎要支持多分支压缩状态与变长验证 |
| FP4 端到端 | V4.1 FP4 KV、DeepGEMM FP4、NVFP4/Rubin packed FP4 | 主 KV 890 B/token；NVFP4 比 FP8 KV 小 45% | FP4 正从专家权重扩展到 KV/indexer/attention；Ascend 需 MXFP/INT8 对应路线 |
| 系统栈整体开源 | DeepInfer、DeepEP EPv2、DeepGEMM-Ascend、TileKernels、DeepSelect | 155T token/day；EP2048；950DT dense GEMM 99.8% 利用率；EP8 dispatch 373–375 GB/s | 追踪 DeepSeek 仓库比追单篇论文更快 |
| 模型—框架协同设计 | V4.1 结论明确 model–harness co-design；Together Compiler（2611.14681） | 自动调优在 V4.1-Flash 上最多 +2.6× TPS | 下一代模型的“可服务性”会在训练时就决定 |

## G. 高框架优化价值：今天就能排期

| 优化点 | 证据 | 已测收益 | vLLM / Ascend 落点 |
|---|---|---|---|
| Mega-mHC | vLLM PR #56962 | 1.14–1.51× kernel；E2E C32 +3.7–5.0% | 已有 vLLM；Ascend 等 #24151 |
| Mega-Gate | vLLM PR #56266 | 1.18–1.31× kernel | 已有 vLLM；Ascend 等 #24148 |
| MegaAttention + NVFP4 KV | vLLM PR #56935 | 1.45× kernel；KV -45% | Ascend 走 MXFP8/INT8 + #24599 |
| DeepSelect | vLLM PR #56464 / #62240 | 2–20× top-k；prefill +15.6% | Ascend #24482 |
| SWA bounded replay + breakable graph | vLLM #56227 / #56752 / #59894 | TTFT -30%；prefill +10–23% | Ascend Prefill 已开，Decode 关 |
| Engram host table | vLLM #56512 / #57651 / #56926 / #62359 | 吞吐损失 <3%；2MB 页 +2.8% | Ascend #21623 / #20612 |
| DSpark specialized decode | vLLM PR #61868 | decode step -11–18% | Ascend #21137 + RFC Step 7 |
| Wide-EP + EPLB | vLLM #62009 / #61395 | balancedness 0.35→0.94 | Ascend #23450 |
| CPU 侧调度修复 | vLLM #61121 / #61767 / #61725 | 141K→440K tok/s/GPU；DP sync 10.8→1.5 ms | 通用代码，可移植 |
| PD + KV 传输 | NIXL / Mooncake / Memcache | 8P1D 每 GPU 141K→440K tok/s；A3 e2e 1.6–1.8× | Ascend #22988 / #22024 |
| FP4 / NVFP4 KV 量化 | V4.1 / DeepGEMM | KV -45–50% | Ascend MXFP/INT8 |
| PCP/DCP 元数据与 replay | vllm-ascend #20374 / #22453 | 1M 上下文 prefill；跨 PCP rank replay | Ascend 已有，需持续修 |

## H. Ascend 迁移优先：P0 / P1 / P2

| 优先级 | 项目 | RFC / PR | 当前状态 | 风险 / 备注 |
|---|---|---|---|---|
| P0 | DeepGEMM-Ascend + MegaMHC | RFC Step 1 / #24151 | Open，有 merge conflicts；BF16 参考通过 | 依赖 CANN 9.3 P257；先 BF16，再 FP8 handoff |
| P0 | MegaMoE + MegaGate | Step 2 / #24148 | Draft；CPU 测试通过，A5 dispatch/graph replay 待做 | 与 shared expert fusion（enable_fused_mc2=3）绑定 |
| P0 | FlashMLA MegaAttention + packed KV | Step 5/8 / #24599 | Open；projection cache 109 kernel；TP=1 only | 多卡 A5 的主限制；TP>1 需补 fused Wo 或标准 o_proj |
| P0 | DeepSelect / QLI replacement | Step 6 / #24482 | Open；C2 MQA 471.87→143.79 µs（BS64/128K） | page 边界、padded rows、graph replay |
| P0 | Cross-DP Engram | Step 3 / #24606 | Open；跨主机 lookup/ACLGraph 通过；checkpoint 精度待做 | 大页 207001/EL0018；RDMA/UB 共享 |
| P1 | DSpark adaptive verification | #21137 / v0.34 | 已合入 | 与 recompute scheduler、draft graph 对齐 |
| P1 | Mooncake/Memcache layerwise KV | #22988 / #22024 | 已合入/部分 | A2 V4.1 不支持 layerwise，必须 false |
| P1 | PCP/DCP 元数据 + replay | #20374 / #22453 | 已合入 | 1M 上下文与 PD 的关键路径 |
| P1 | NZ / MXFP8 布局 | #21953 / #22165 / #21830 | 已合入 | RL / 权重重载常见坑 |
| P1 | 动态 EPLB | #23450 | Open，有 conflicts | 先静态 stair + 冗余专家 |
| P2 | Indexer 卸载 / 服务化 | IndexServe / IndexerStage | 论文/原型 | 超节点共享 Indexer Service |
| P2 | CXL Engram | CXL pooling / FlexEngram | 无对应硬件 | 观察，不做产品承诺 |
| P2 | Looped CED | 2611.13378 | 模型未发布 | 预研 last-round KV 语义 |
| P2 | Tree SD | 2609.24698 | 论文 | 依赖 DSpark ABI 与 packed KV |
| P2 | Together Compiler | 2611.14681 | 论文 | 自动调优实验，不是短期项 |

## I. 信息缺口

- **V4.1 Pro 仍未发布**：没有 API ID、权重、定价页或发布日期；当前最新权重是 V4.1-Flash-1017。
- **V5 / V4.2 没有官方信息**：Command Code 的“V5 or V4.2”帖子不是 DeepSeek 官方；V5 用 Ascend 950 训练、2027 落地的说法来自供应链媒体，公司与华为均未确认。
- **CSA2 逐层模式没有文字表**：V4.1 技术报告把 Full/Reindex/Reuse 的逐层分配放在 Figure 3，工程上以 config.json / 官方 inference / SGLang 实现为准。
- **528 / 288 字节 KV 布局不是官方规范**：来自 SGLang 文档与 vllm-ascend RFC #24571，跨引擎对比显存前必须确认布局。
- **Ascend 没有生产性能基线**：文档只给 GPQA 精度（A3 92.42 / 950DT 91.92）；所有吞吐数字需注明来源。
- **原生 FlashMLA 只支持 TP=1**：RFC #24599 的 scope 是 TP=PP=PCP=DCP=1 且关闭 SP。
- **FlashComm1 与 SWA bounded replay 未打通**：Ascend 文档在 PD 配置中明确 `enable_flashcomm1: false`。
- **DeepInfer 只开源了“可开源的部分”**：KV 存储、E/P/D 编排、跨副本 LB 未开源，155T token/day 无法用这套代码复现。
- **Engram 的 CXL / 多层扩展仍是原型**：没有在 552B 生产模型上验证；V4.1 只有两层 Engram。
- **预印本质量参差**：本批 2026 年论文绝大多数未同行评审；预研价值 ≠ 生产可复现。
- **vLLM PR 的合并状态没有统一台账**：#57448 的 checklist 不完整，落地前需逐个查 state。
- **CANN / 硬件版本矩阵复杂**：v0.32 用 CANN 9.3 P257、v0.34 用 CANN 9.3.0；950DT 与 950PR 的 UB/内存配置不同。

## J. 下一步追踪

**仓库 / Issue**

- [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer)：调度、KV、ENP 的设计源头
- [DeepEP](https://github.com/deepseek-ai/DeepEP) / [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend)：EPv2 与 Ascend 通信
- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) / [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend)：Mega kernels
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA) / [DeepSelect](https://github.com/deepseek-ai/DeepSelect) / [TileKernels](https://github.com/deepseek-ai/TileKernels)
- [vLLM #57448](https://github.com/vllm-project/vllm/issues/57448) / [vllm-ascend #24571](https://github.com/vllm-project/vllm-ascend/issues/24571)

**团队 / 作者**

- DeepSeek-AI：Engram（Cheng Xin）、mHC（Xie Zhenda）、DeepGEMM（Zhao Chenggang）、DeepSelect（Qian Yi）、DeepInfer/系统栈
- vLLM / Inferact：WoosukKwon（V4.1 tracking）、ZJY0516（kernel tracker）、yaoyaoding（specialized decode）、Juntian777（Mega-mHC）
- vLLM-Ascend：GDzhu01（RFC #24571）、linfeng-yuan（#24151/#21830）、rikakuhi（950DT recipe）、wenshanchao（RoPE/DSpark 小 PR）
- Huawei CANN / Ascend：950DT、CANN 9.3、DeepGEMM-Ascend 适配
- LMSYS SGLang、NVIDIA TensorRT-LLM：跨引擎对照

**会议 / 期刊**

- ICML 2027、MLSys 2027：稀疏注意力、Engram、投机解码
- OSDI 2027、NSDI 2027、ASPLOS 2027：KV 池、PD 分离、Indexer 服务化
- SIGCOMM 2027：RDMA/UB、集群级 KV 传输
- NeurIPS 2026 已过；关注 arXiv cs.LG / cs.DC 每日更新
- ACL/EMNLP 2027：模型架构与长上下文评测（非系统主战场）

## K. 扩展召回池

| ID | 标题 | 来源 | 一句话 | 演进 | 价值 | 迁移 |
|---|---|---|---|---|---|---|

| A01 | [PowerAttention: Exponentially Scaling of Receptive Fields for Effective Sparse Attention](https://arxiv.org/abs/2503.03588) | 论文 | 把稀疏 mask 建成 DAG，每 token 只看 2 的幂次距离，d 层感受野可达 2^d，接近 SWA 复杂度。 | 架构 | KV/算子 | 低 |
| A02 | [PIVOT: Efficient Query-Group Indexing for Token-Level Sparse Attention](https://arxiv.org/abs/2607.24593) | 论文 | 把相邻 query 聚成 proxy 只扫一次全前缀，再组内重打分或复用 Top-K；training-free。 | 推理系统 | 算子/调度 | 中 |
| A03 | [ADIndex: Layer-Adaptive Sparse Attention Indexing via Group-Level Distillation](https://arxiv.org/abs/2611.12956) | 论文 | 按层标定 query 组大小与共享 token bank，用 8 个 group indexer 替代 64 头，再池内精选。 | 推理系统 | 算子/调度 | 中 |
| A04 | [MISA: Mixture of Indexer Sparse Attention for Long-Context LLM Inference](https://arxiv.org/abs/2605.07363) | 论文 | 把 indexer 头当 MoE expert 池，每 query 只激活 8 个头重打分，单查询代价 O(H·L)→O(h·L+H·M)。 | 推理系统 | 算子 | 中 |
| A05 | [LeanSparse: Memory-Efficient Serving for Native Sparse-Attention LLMs](https://arxiv.org/abs/2611.04671) | 论文 | indexer K 全史留 host，GPU 只存 32 B PQ 码粗筛，再取 2K 候选原 key 精筛 Top-512。 | 推理系统 | KV/调度 | 中 |
| A06 | [LongCat Recall Sparse Attention: Co-Designing Key Organization and Retrieval](https://arxiv.org/abs/2611.27233) | 论文 | indexer key 按时间桶→方向性分组→检索页三级组织，页级粗选后原 DSA 精排；已集成 SGLang。 | 推理系统 | KV/算子 | 中 |
| A07 | [Low-Bit N-Gram Embeddings for Language Models](https://arxiv.org/abs/2610.31646) | 论文 | 每表共享 codebook + 每行 16-bit scale，对已训练 V4.1-Flash 做 4/5/4-bit 后训练量化，省 46.7% 表内存。 | 推理系统 | 量化 | 中 |
| A08 | [TF-Engram: A Train-Free Engram with SSD-Backed Memory](https://arxiv.org/abs/2607.07388) | 论文 | 不训练 backbone，离线挖短语 + 冻结语义编码器，表放 GPU-DRAM-SSD 三级，用 early-exit 头预测候选并预取。 | 推理系统 | KV/调度 | 不适用 |
| A09 | [DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop](https://arxiv.org/abs/2610.36564) | 论文 | 748.5B V4.1-Flash 转 337.6 GiB 混合低比特 checkpoint，常驻 7.6 GiB，专家/Engram 行按需从 SSD 读。 | 推理系统 | 量化/调度 | 不适用 |
| A10 | [Exploiting Native Hardware Heterogeneity: Custom GPSIMD Operators for Engram on Trainium](https://arxiv.org/abs/2611.11820) | 论文 | 把 n-gram 哈希与稀疏表检索搬到 Trainium GPSIMD，decode 哈希 1.79×、表检索最高 4.95×。 | 推理系统 | 算子 | 不适用 |
| A11 | [A Collision-Free Hot-Tier Extension for Engram-Style Conditional Memory](https://arxiv.org/abs/2601.16531) | 论文 | 高频 n-gram 用 MPHF 建无冲突热层，长尾仍走多头哈希；严格等参数下质量无显著改善，吞吐降 11–12%。 | 架构 | KV/算子 | 不适用 |
| A12 | [Lngram: N-gram Conditional Memory in Latent Space](https://arxiv.org/abs/2605.24869) | 论文 | 不用 tokenizer ID，把隐状态二值化后做精确 2/3-gram 寻址，无哈希冲突，作为 attention 前残差分支。 | 架构 | KV/算子 | 不适用 |
| A13 | [Hyper-Connections](https://arxiv.org/abs/2409.19606) | 论文 | 用 (n+1)×(n+1) 可学习超连接矩阵取代残差，把隐状态扩成 n 份并做深度/宽度混合；mHC 的前身。 | 架构 | 算子 | 不适用 |
| A14 | [You Only Cache Once (YOCO)](https://arxiv.org/abs/2405.05254) | 论文 | self-decoder 只产一份全局 KV，cross-decoder 全部共享；KV 约省 L 倍，1M 上下文显存 12.4 GB。CED 的直接思想来源。 | 架构 | KV | 不适用 |
| A15 | [Native Sparse Attention (NSA)](https://arxiv.org/abs/2502.11089) | 论文 | 压缩/选择/滑窗三分支 + 可学习门控，块级选择与 kernel 协同设计；27B-A3B 上 64K 序列前向 9.0×。 | 架构 | KV/算子 | 低 |
| A15b | [EAGLE-3: Scaling up Inference Acceleration via Training-Time Test](https://arxiv.org/abs/2503.01840) | 论文 | 放弃特征预测、改为直接 token 预测 + 多层特征融合 + 训练时测试；兼容 EAGLE-2 动态树，最高 6.5×。 | 推理系统 | 调度/算子 | 中 |
| A15c | [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) | 论文 | 特征级自回归 + 提前一步 token 序列，无损投机采样；LLaMA2-70B 2.7–3.5×。 | 推理系统 | 调度/算子 | 低 |
| A16 | [FlashAttention-3](https://arxiv.org/abs/2407.08608) | 论文 | Hopper 上的异步/低精度 attention kernel，利用 TMA、WGMMA 与 warp specialization；FlashMLA 的同类基础。 | 推理系统 | 算子 | 低 |
| A17 | [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180) | 论文 | 把 KV cache 分页管理，消除碎片与预留，支撑连续批处理与 prefix sharing；vLLM 的起点。 | 推理系统 | KV/调度 | 低 |
| A18 | [Sarathi-Serve: Efficient LLM Inference via Chunked Prefills](https://arxiv.org/abs/2403.02310) | 论文 | chunked prefill + stall-free batching，把 prefill 切块与 decode 混合调度，提升吞吐并平滑尾延迟。 | 推理系统 | 调度 | 低 |
| A19 | [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](https://arxiv.org/abs/2401.09670) | 论文 | PD 分离的早期系统工作：按 goodput 分配 prefill/decode 资源，避免两阶段互相干扰。 | 推理系统 | 调度/服务化 | 低 |
| A20 | [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079) | 论文 | 以 KV cache 为中心的解耦架构，利用 CPU/DRAM/SSD 池化 KV，PD 分离与前缀复用。 | 推理系统 | KV/通信/服务化 | 低 |
| A21 | [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | 官方技术报告 | MoE + MTP + FP8 训练 + DualPipe/EPLB 的底座；V4/V4.1 的 MoE、MTP 与 EP 经验均源于此。 | 架构/训练 | 通信/量化 | 低 |
| A22 | [ESS: An Offload-Centric Latent-Cache Management Architecture for DeepSeek-V3.2-Exp](https://arxiv.org/abs/2512.10576) | 论文 | 把 V3.2-Exp 的 latent cache 卸载到 CPU，GPU 只留 LRU Sparse Memory Pool；仿真 32K +69.4%、128K +123%。 | 推理系统 | KV/调度 | 中 |
| A23 | [FlashMemory-DeepSeek-V4: Lightning Index Ultra-Long Context via Lookahead Sparse Attention](https://arxiv.org/abs/2606.09079) | 论文 | 加“记忆 indexer”预测未来窗口的 CSA 压缩块并从 CPU 冷池预取，其余历史 KV 驱逐，GPU KV 压到 13.5%。 | 推理系统 | KV/调度 | 中 |
| A24 | [RedKnot-MLA: Multi-Head Offline–Online Reuse for DeepSeek-V4 Long-Context Serving](https://arxiv.org/abs/2609.07008) | 论文 | 按注意力头复用离线文档 KV：Local 头存 MLA-Off artifact，在线用 RoPE 反旋转恢复位置，只重算 Global 头。 | 推理系统 | KV/调度 | 中 |
| A25 | [DeepSeek-V4-Flash on AMD gfx90a: Correctness Recovery and Performance Engineering](https://arxiv.org/abs/2609.15627) | 论文 | 在 8×MI250 上跑通 V4-Flash，修 FP4 W2 列置换、E8M0 scale、attention sink TP 映射、mHC FP32 系数等静默错误。 | 推理系统 | 算子/量化 | 中 |
| A26 | [GC-MoE: Overlapping Expert-Parallel Token Dispatch with FP8/FP4 Grouped GEMM via Green Contexts](https://arxiv.org/abs/2611.04222) | 论文 | 用 CUDA Green Contexts 把 SM 切成通信/计算分区，dispatch 与 grouped GEMM 并发，去掉 MegaMoE 末尾跨 rank barrier。 | 推理系统 | 通信/算子 | 高 |
| A27 | [CascadeEP: Asynchronous Expert Execution for MoE Prefill under Attention Imbalance](https://arxiv.org/abs/2609.33252) | 论文 | DEP prefill 中让 FFN 在部分源 replica token 到达后即开始，空闲 replica 拉取专家权重分担慢 replica。 | 推理系统 | 通信/调度 | 高 |
| A28 | [A Flat KV Cache Storage Architecture for LLM Serving](https://arxiv.org/abs/2610.38355) | 论文 | 把 host DRAM 与 NVMe 当同一层级的对等介质、统一 64 位地址空间，KV 写入时一次落位不迁移，读取合并为 O(layers) 次 GDS。 | 推理系统 | KV/服务化 | 高 |
| A29 | [Physically Partitioned KVCache Format for CPU–GPU Load Balancing in MoE Inference](https://arxiv.org/abs/2609.14507) | 论文 | 按设备亲和×访问模式把 KV 分成四分区，写入时固定物理归属，按序列维在线调 CPU/GPU 份额。 | 推理系统 | KV/调度 | 中 |
| A30 | [Ostinato: Low-Latency CPU–GPU MoE Inference for Local Agents](https://arxiv.org/abs/2611.11533) | 论文 | 跨层按路由频率选静态 GPU 专家池覆盖 85% 路由，冷专家留 CPU 算，针对短工具返回轮优化。 | 推理系统 | 调度/量化 | 不适用 |
| A31 | [RidgeFill: Training-Free Late-Layer Cache Fill for Faster Prefill](https://arxiv.org/abs/2611.09709) | 论文 | 用闭式 ridge 回归从 split 层状态预测上层输入，只算 K/V，把 YOCO/CED 式结构 retrofit 到未训练模型。 | 推理系统 | KV/算子 | 中 |
| A32 | [Together Compiler: Continual Compilation for AI Inference](https://arxiv.org/abs/2611.14681) | 论文 | 用 coding agent 持续优化推理引擎前向函数，热重载 + 快慢两层测量，V4.1-Flash 等模型相对最优开源最多 +2.6× TPS。 | 推理系统 | 调度/服务化 | 不适用 |
| A33 | [Optimizing Native Sparse Attention with Latent Attention and Local-Global Alternating Strategies](https://arxiv.org/abs/2511.00819) | 论文 | 消融 NSA 三分支，提出压缩/选择层与 SWA 层交替 + MLA/GLA，KV 相对 NSA 减半。 | 架构 | KV/算子 | 低 |
| A34 | [StreamIndex / 长上下文稀疏注意力平均情形下界](https://arxiv.org/abs/2605.02568) | 论文 | 除 StreamIndex 外，本簇还包括稀疏注意力平均情形复杂度的理论下界工作，用于判断 Top-K 选择的极限。 | 架构 | 算子 | 不适用 |

## L. 专题补充：Indexer Top-K 稀疏 attention 优化论文

> 2026-12-10 增补。检索式：`lightning indexer`、`sparse attention + top-k`、`DeepSeek Sparse Attention`、`indexer + attention + LLM`、`token selection + attention`、`dynamic sparse attention`、`index cache + attention`、`sparse attention + serving`、`native sparse attention`、`learned sparse attention`、`block sparse attention + LLM`、`top-k + attention + long context`、`retrieval head + LLM`、`attention + indexer`。arXiv API，relevance 排序，过滤 2026-01 之后、去重后得到 166 篇新候选；按“直接优化 indexer/Top-K 或稀疏注意力服务化、有明确数字、可映射 vLLM/Ascend”筛出 37 篇。

> 说明：本节是专题增补，不改动前文 A–K 的原有结论；所有条目均为 arXiv 预印本或厂商技术报告，未做独立复现。

### 速查表

| ID | 标题 | 主题 | 迁移 |
|---|---|---|---|
| L01 | [SPIN: Shadow Predictive Indexer for Sparse Attention](https://arxiv.org/abs/2610.09025) | Indexer 预测 | 中 |
| L02 | [Prism Attention: Proposal-Refined Index Sharing Mechanism for Efficient LLMs Inference](https://arxiv.org/abs/2610.22985) | 跨层索引共享 | 中 |
| L03 | [Sample-Guided Exact Top-K Selection for Long-Context Sparse Attention (HPC-Ops Top-K)](https://arxiv.org/abs/2609.08450) | Top-K 选择器 | 中 |
| L04 | [RouteRelay: Event-Triggered Cross-Layer Route Reuse for Efficient Dynamic Sparse Attention](https://arxiv.org/abs/2609.07306) | 跨层路由复用 | 中 |
| L05 | [Recall Before You Rank: Similarity-Guided Top-K Reuse for Efficient Long-Context Attention (ReTopK)](https://arxiv.org/abs/2607.27692) | Top-K 复用 | 中 |
| L06 | [Subquadratic Attention with a Hierarchical Tree-Structured Indexer (ZHA)](https://arxiv.org/abs/2610.42112) | 层次 Indexer | 高 |
| L07 | [Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention](https://arxiv.org/abs/2611.21917) | 选择质量诊断 | 低 |
| L08 | [DTS: Delta-Based Tile Scoring for Efficient Long-Context Sparse Attention](https://arxiv.org/abs/2611.25938) | Block 打分 | 中 |
| L09 | [DisSparse: Pipelined Top-p Sparse Attention for Long-Context LLM Serving](https://arxiv.org/abs/2611.28522) | Top-p 自适应预算 | 中 |
| L10 | [Coverage-Verified Sparse Attention: Closed-Loop Quality Control for Long-Context LLM Decoding](https://arxiv.org/abs/2611.10634) | 质量闭环 | 中 |
| L11 | [RouteSparse: Input-Conditional Pattern Routing for Budgeted Long-Context Prefilling](https://arxiv.org/abs/2608.29058) | 输入条件路由 | 中 |
| L12 | [Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation](https://arxiv.org/abs/2612.01823) | Block 稀疏估计 | 中 |
| L13 | [PageWeaver: KV-Guided Query Unions for Sparse Attention](https://arxiv.org/abs/2610.11201) | Query 分组 | 中 |
| L14 | [CoSA: Accelerating Long-Context Inference via Proxy-Kernel Co-Designed Sparse Attention](https://arxiv.org/abs/2607.25291) | Proxy-Kernel 协同 | 中 |
| L15 | [FlashPrefill V2: Block-Sparse Prefill Attention for Long-Context LLM Serving](https://arxiv.org/abs/2608.19758) | Block-sparse Prefill | 中 |
| L16 | [Coarse Semantic Blocks for Efficient Training-Free Sparse Attention](https://arxiv.org/abs/2611.04313) | 语义块索引 | 中 |
| L17 | [CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention](https://arxiv.org/abs/2611.03200) | Chunk 级索引 | 中 |
| L18 | [Stratified Sparse Attention: Reducing the Sparse-to-Dense Gap at Extreme Sparsity](https://arxiv.org/abs/2610.28441) | 分层稀疏 | 中 |
| L19 | [Block Sparse Attention with Log-Linear Complexity (PISA)](https://arxiv.org/abs/2609.31093) | Log-Linear 选择 | 高 |
| L20 | [Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention](https://arxiv.org/abs/2610.42147) | Latent 层次索引 | 高 |
| L21 | [FreeSolo: Linear-time Sparse Attention with Zero-Shot Length Extrapolation](https://arxiv.org/abs/2610.17191) | 线性稀疏注意力 | 高 |
| L22 | [Joint Subspace Sparse Attention for Efficient Long-Context Decoding](https://arxiv.org/abs/2610.19026) | 子空间选择 | 中 |
| L23 | [Near-Far Attention: Region-Aware Sparse Retrieval for Long-Context LLM Decoding](https://arxiv.org/abs/2611.30554) | 区域感知检索 | 中 |
| L24 | [UnifiedKV: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving](https://arxiv.org/abs/2612.15197) | 跨 phase KV Pool | 高 |
| L25 | [MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving](https://arxiv.org/abs/2612.09588) | SSD KV 层次 | 高 |
| L26 | [Sieve: Adaptive Late Materialization of FP8 KV for Sparse-Attention Prefill](https://arxiv.org/abs/2612.11674) | FP8 KV 延迟物化 | 中 |
| L27 | [AVSG: Accelerated Vectorized Sparse Gather for Efficient KV Cache Offload in Sparse-Attention LLM Serving](https://arxiv.org/abs/2609.37538) | KV Offload 复用 | 中 |
| L28 | [Efficient Agentic LLM Serving over SSD-based Sparse KV Storage (Janus)](https://arxiv.org/abs/2609.36938) | SSD KV 预取 | 高 |
| L29 | [HiSparse: Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management](https://arxiv.org/abs/2608.07009) | 层次 KV Cache | 中 |
| L30 | [Heterogeneous LLM Serving with General-Purpose Processing-Near-Memory for Retrieval-Based Sparse Attention (KARAT)](https://arxiv.org/abs/2608.03555) | PNM 异构服务 | 不适用 |
| L31 | [Translating KV Caches Between Hybrid-Attention Language Models: MLA Latents, Linear-Attention States and Sparse-Attention Indexers](https://arxiv.org/abs/2611.12062) | KV 格式翻译 | 中 |
| L32 | [ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models](https://arxiv.org/abs/2611.39144) | FP4 Attention | 中 |
| L33 | [MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale](https://arxiv.org/abs/2612.07395) | 生产稀疏注意力 | 高 |
| L34 | [HeadMem: Turning an LLM's Retrieval Heads into a Compact Memory for Later Question](https://arxiv.org/abs/2611.41395) | 检索头记忆 | 中 |
| L35 | [When Should an Agent Refresh? Adaptive Index Reuse for Efficient Long-Horizon Reasoning (AIR)](https://arxiv.org/abs/2611.01429) | 自适应索引复用 | 中 |
| L36 | [SparseGUI: Accelerating Long-Horizon GUI Agents with Learned Sparse Attention](https://arxiv.org/abs/2612.02762) | 多模态 Agent | 不适用 |
| L37 | [ANOR: Scaling Sparse Attention with a GPU-PNM Computing Hierarchy](https://arxiv.org/abs/2611.30417) | GPU-PNM 层次 | 不适用 |

### 逐篇汇总

#### L1. Indexer / Top-K 选择

##### L01. [SPIN: Shadow Predictive Indexer for Sparse Attention](https://arxiv.org/abs/2610.09025)

- **来源**：论文（arXiv 预印本） · 2026-10-06
- **摘要**：Indexer 每步仍要扫全 KV。SPIN 用轻量历史预测选重要 KV block，随机探索保持 score 新鲜，并按层 miss rate 分配 block 预算；30–40% 稀疏保持质量，vLLM 端到端输出吞吐最高 +13.9%，ITL 中位 -13.6%。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。训练-free，接口是 block 选择；vLLM 可接在现有 sparse attention 前，但 score history 要与 CUDA Graph、投机解码对齐。Ascend 可先做 per-layer budget 的离线策略，再改 kernel。
- **DeepSeek 栈组件**：无（与投机解码交互）

##### L02. [Prism Attention: Proposal-Refined Index Sharing Mechanism for Efficient LLMs Inference](https://arxiv.org/abs/2610.22985)

- **来源**：论文（arXiv 预印本） · 2026-10-16
- **摘要**：跨层索引复用忽略层间漂移。Prism 发现高注意力 token 稳定、变化集中在已选区域边界，于是用 coarse-to-fine 的 proposal-refine 替代静态复用；128K 端到端解码 3.4× vs FlashAttention，质量为主流稀疏方法 SOTA。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。比 IndexCache 的静态复用更细，适合 vLLM 的 layer-mode 调度；Ascend 需要扩展候选集与 indexer kernel，改动中等。
- **DeepSeek 栈组件**：无

##### L03. [Sample-Guided Exact Top-K Selection for Long-Context Sparse Attention (HPC-Ops Top-K)](https://arxiv.org/abs/2609.08450)

- **来源**：论文（arXiv 预印本） · 2026-09-08
- **摘要**：样本引导的 exact Top-K：固定 stride 采样提议粗边界，完整行扫描认证，再对未决 frontier 做 FP32 精化；比最快 exact baseline 1.29–1.75×，几何平均 1.55×；代码在 Tencent HPC-Ops。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。接口是 score row → Top-K，可直接替换 DeepSelect/现有 selector；Ascend 需重写 sample-guided 选择与 ragged-row dispatch。
- **DeepSeek 栈组件**：无

##### L04. [RouteRelay: Event-Triggered Cross-Layer Route Reuse for Efficient Dynamic Sparse Attention](https://arxiv.org/abs/2609.07306)

- **来源**：论文（arXiv 预印本） · 2026-09-07
- **摘要**：动态稀疏注意力每层重建 chunk–chunk 路由。RouteRelay 只复用 route metadata：anchor 层全路由，中间层重打分上一 Top-k + sentinel；99.99% route recall，低/中/高漂移下仅 25.0%/55.4%/78.2% 行重路由；未融合 CPU 实现仍慢于 dense GEMM。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。训练-free，适合 prefill 的 chunk 路由；vLLM 需要 row-selective 执行，Ascend 需解决 row compaction 与 ledger 更新。
- **DeepSeek 栈组件**：无

##### L05. [Recall Before You Rank: Similarity-Guided Top-K Reuse for Efficient Long-Context Attention (ReTopK)](https://arxiv.org/abs/2607.27692)

- **来源**：论文（arXiv 预印本） · 2026-07-30
- **摘要**：相似 query 往往关注重叠 support。ReTopK 维护每头历史 query–support 缓存，检索相似 query 的 support 并与近期窗口 union，再精确重排；128K/K=512 时 PPL 仅 +0.50%，注意力 3.07×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。训练-free，和多轮 agent/prefix cache 亲和；但历史缓存要与 KV 版本、请求迁移保持一致，vLLM 需新增 per-head cache。
- **DeepSeek 栈组件**：无

##### L06. [Subquadratic Attention with a Hierarchical Tree-Structured Indexer (ZHA)](https://arxiv.org/abs/2610.42112)

- **来源**：论文（arXiv 预印本） · 2026-10-30
- **摘要**：层次树状 indexer：递归压缩 key 摘要，query 在 KV cache 树上从顶向下检索稀疏 key；路由+注意力总成本 sublinear，整体 subquadratic；只训练小型 indexer（reference queries），用几 B token KL 蒸馏适配预训练模型，基座权重冻结；prefill 与 decode 都涉及树遍历，decode 时按 chunk 增量建树，论文称建树开销摊销后约 1%。论文只给 roofline 与 H100 attention-layer 延迟，未发布优化 kernel，也未接 vLLM/SGLang。
- **与 DeepSeek 模型演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。不是训练吞吐优化，而是“模型适配 + 推理侧树路由”：需要模型侧建树、短蒸馏和新的 attention backend；vLLM/Ascend 都要自定义树遍历、候选打分与增量建树 kernel，且目前没有现成 kernel 可复用，迁移成本高。
- **DeepSeek 栈组件**：无

##### L07. [Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention](https://arxiv.org/abs/2611.21917)

- **来源**：论文（arXiv 预印本） · 2026-11-16
- **摘要**：稀疏注意力在固定预算下丢召回，不是预算不够，而是少数 head 的 selector 低估 needle。校准探针找盲头，4-bit scorer 或这些头全注意力可恢复；MiniCPM4.1-8B 64K 多 key 检索 54.1→97.5%，保留 84–89% TTFT 收益。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**低**。training-free，可作为质量兜底：对少数盲头走 dense/4-bit scorer；vLLM 需 per-head 分支，Ascend 的实现成本低。
- **DeepSeek 栈组件**：无

##### L08. [DTS: Delta-Based Tile Scoring for Efficient Long-Context Sparse Attention](https://arxiv.org/abs/2611.25938)

- **来源**：论文（arXiv 预印本） · 2026-11-19
- **摘要**：按局部向量变化选 query/key anchors，冗余区域少代表、异质区域多细节；parallel delta packing 并行扫描；LLaMA-3.1-8B RULER/LongBench 与 full attention 差 ≤0.10 点，128K scoring pipeline 比 XAttention 快 38%，512K 四卡 H100 prefill 3.3×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。训练-free，替换 block scorer 即可；Ascend 需 tile-aligned 并行扫描与 anchor 选择 kernel。
- **DeepSeek 栈组件**：无

##### L09. [DisSparse: Pipelined Top-p Sparse Attention for Long-Context LLM Serving](https://arxiv.org/abs/2611.28522)

- **来源**：论文（arXiv 预印本） · 2026-11-21
- **摘要**：固定 top-k 预算在峰/散注意力上浪费或丢上下文。DisSparse 在 vLLM 端到端集成 top-p：块选择移出调度关键路径、双流隐藏、单遍 histogram top-p kernel、token relocation；选择加速 1.17–1.80×，batch 上限 8×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。直接改 vLLM 调度器与 attention backend；变长 block 数与静态分配冲突是主要风险。Ascend 可先借鉴 two-stream pipeline，top-p kernel 需重写。
- **DeepSeek 栈组件**：无

##### L10. [Coverage-Verified Sparse Attention: Closed-Loop Quality Control for Long-Context LLM Decoding](https://arxiv.org/abs/2611.10634)

- **来源**：论文（arXiv 预印本） · 2026-11-07
- **摘要**：现有稀疏注意力开环选择。CVSA 用选中 token 的 softmax mass（coverage）与输出误差的代数关系做 verify-then-correct，只恢复 coverage 不足的头；LongBench 7B/70B 与 dense 差 1.13 点，128K 解码中位 6.21×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。training-free，可作为稀疏注意力的质量闸门；vLLM 需 per-head recovery 路径，Ascend 需 coverage 统计与回退 kernel。
- **DeepSeek 栈组件**：无

##### L11. [RouteSparse: Input-Conditional Pattern Routing for Budgeted Long-Context Prefilling](https://arxiv.org/abs/2608.29058)

- **来源**：论文（arXiv 预印本） · 2026-08-29
- **摘要**：MInference 每头固定 pattern 不适配输入。RouteSparse 用低成本 probe 估计 pattern utility/uncertainty，latency-aware router 选 pattern 与预算，不确定时 fallback dense；128K prefill 6.5×，RULER 仅 -0.2 点。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。训练-free，适合 vLLM prefill 的 pattern 选择；Ascend 需要 pattern library 与延迟模型，改动中等。
- **DeepSeek 栈组件**：无

##### L12. [Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation](https://arxiv.org/abs/2612.01823)

- **来源**：论文（arXiv 预印本） · 2026-12-01
- **摘要**：轻量 dual-band 采样 + tensor folding 估高重要 block，Compact Block Mask 降存储并驱动 block sparse kernel；Llama-3.1-8B 128K prefill 2.07× vs FA2（A100）、1.82× vs FA3（H20），RULER -0.5 点。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。训练-free，核心是 block 重要性估计与 mask 压缩；Ascend 的 block sparse kernel 可复用该思路，但采样/折叠需按 UB 重写。
- **DeepSeek 栈组件**：无

##### L13. [PageWeaver: KV-Guided Query Unions for Sparse Attention](https://arxiv.org/abs/2610.11201)

- **来源**：论文（arXiv 预印本） · 2026-10-08
- **摘要**：query union 共享 page load 与 Tensor Core tile，但分组方式决定成本。PageWeaver 用 selected-page affinity 组 query，bounded GPU search + ID-aware two-CTA kernel；H200 FP8 KV 1.70× 完整调用加速，whole-model prefill +7.88–14.36%。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。对 vLLM 的 page 级调度与 query 分组有直接启发；Ascend 需 page union kernel 与 query regrouping，属于中等改动。
- **DeepSeek 栈组件**：无

##### L14. [CoSA: Accelerating Long-Context Inference via Proxy-Kernel Co-Designed Sparse Attention](https://arxiv.org/abs/2607.25291)

- **来源**：论文（arXiv 预印本） · 2026-07-28
- **摘要**：proxy 预测二值 mask、kernel 机械执行，紧预算下会掉显著 block。CoSA 用 Kernel-Aware Proxy 产 ordered mask，Ordered-Skipping Kernel 按序访问并在 online-softmax 下跳过更多 block；128K attention 4.93×、TTFT 2.53×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。training-free，但需要 proxy 与 kernel 协同改造；vLLM 可作为 block-sparse backend，Ascend 需 ordered mask 与 online-softmax 跳过逻辑。
- **DeepSeek 栈组件**：无

##### L15. [FlashPrefill V2: Block-Sparse Prefill Attention for Long-Context LLM Serving](https://arxiv.org/abs/2608.19758)

- **来源**：论文（arXiv 预印本） · 2026-08-20
- **摘要**：在 FlashPrefill 上加 mean correction 抑制误差、PackGQA + warp specialization + pingpong、FP8、paged KV/continuous batching；H20 128K FP8 47.26× vs FA2，BF16 27.19×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：算子 / KV / 量化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。已按生产 serving 设计，支持 paged KV 与 continuous batching，接近 vLLM/SGLang 的 attention backend 接口；Ascend 需重写 PackGQA 与 warp 流水。
- **DeepSeek 栈组件**：无

#### L2. 稀疏注意力架构与训练

##### L16. [Coarse Semantic Blocks for Efficient Training-Free Sparse Attention](https://arxiv.org/abs/2611.04313)

- **来源**：论文（arXiv 预印本） · 2026-11-03
- **摘要**：把 key 聚成跨位置的大语义 block，query 给 centroid 打分后 attend 原 key/value，同 block query 一起处理；512K prefill 2.3–2.4×、decode 1.7–2.0×，1M prefill 2.9–3.0×。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。training-free，但需要构建语义 block 索引；对 vLLM 的 page/block 管理有启发，Ascend 需 centroid 打分与 grouped processing。
- **DeepSeek 栈组件**：无

##### L17. [CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention](https://arxiv.org/abs/2611.03200)

- **来源**：论文（arXiv 预印本） · 2026-11-02
- **摘要**：用已有 key 的紧凑 summary 选固定大小 KV chunk，避免 token 级索引与全量 index cache；一个 indexing query per KV group，QShare 复用相邻 query 选择；1M prefill 核心注意力 11.7×，含选择 8.6×；NVFP4 4 卡 B300 端到端 2.29×。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。无梯度 retrofit，chunk 级索引对 vLLM 的 chunked prefill/prefix cache 友好；Ascend 需 chunk summary 与 QShare kernel。
- **DeepSeek 栈组件**：无

##### L18. [Stratified Sparse Attention: Reducing the Sparse-to-Dense Gap at Extreme Sparsity](https://arxiv.org/abs/2610.28441)

- **来源**：论文（arXiv 预印本） · 2026-10-20
- **摘要**：稀疏注意力在激进稀疏下丢 residual mass。SSA 确定性选高分 token，再按 proxy score 采样 residual 并做 inclusion probability 修正；RULER-HARD 50× 稀疏 81.8→84.2（32K）、63.8→69.3（128K），1M decode 2.96× vs FlashInfer。
- **与 DeepSeek 模型演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。统一 top-k/top-p/hybrid，训练-free；需要采样与概率修正 kernel，Ascend 可先做离线精度评估，再决定是否上采样路径。
- **DeepSeek 栈组件**：无

##### L19. [Block Sparse Attention with Log-Linear Complexity (PISA)](https://arxiv.org/abs/2609.31093)

- **来源**：论文（arXiv 预印本） · 2026-09-25
- **摘要**：传统 block selection 仍 quadratic；PISA 构建 O(log N) 层 key 池，从粗到细 LogSumExp 选候选，整体 O(N log N)；Triton kernel 融合层次路由与打分，不物化 QK 矩阵；常识推理持平，检索更好。
- **与 DeepSeek 模型演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要层次 key 池与训练/推理 kernel 改造；vLLM 可作为新的 sparse attention backend，Ascend 需移植 Triton 层次路由。
- **DeepSeek 栈组件**：无

##### L20. [Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention](https://arxiv.org/abs/2610.42147)

- **来源**：论文（arXiv 预印本） · 2026-10-30
- **摘要**：key 在学习 latent 空间层次聚类，query 对 cluster 层次打分而非全 key；D-LSA 蒸馏、N-LSA 原生训练；GLM-5.3-FLASH 10M token 单层 prefill 22.7×、decode 4.6×；N-LSA 128K 训练 1.6×。
- **与 DeepSeek 模型演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。需要学习 latent 聚类与模型侧改动；vLLM 只能等模型发布后接，Ascend 需 cluster 遍历 kernel，短期预研。
- **DeepSeek 栈组件**：无

##### L21. [FreeSolo: Linear-time Sparse Attention with Zero-Shot Length Extrapolation](https://arxiv.org/abs/2610.17191)

- **来源**：论文（arXiv 预印本） · 2026-10-12
- **摘要**：短程滑窗 + 长程 keypoint cell 直接 token attention；FS-L 线性时间，FS-B 平衡树搜索 O(N log²N)；零-shot 长度外推优于基线，无需长上下文微调。
- **与 DeepSeek 模型演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。原生稀疏注意力，需 CPT/训练；对 vLLM 是模型架构变化，Ascend 需 keypoint cell 选择 kernel。
- **DeepSeek 栈组件**：无

##### L22. [Joint Subspace Sparse Attention for Efficient Long-Context Decoding](https://arxiv.org/abs/2610.19026)

- **来源**：论文（arXiv 预印本） · 2026-10-13
- **摘要**：token 级选择打分低维丢结构、gather 抵消收益；JSSA 学共享低维子空间、闭式谱解，gather-free indexed-attention kernel 支持 per-KV-head 选择；B200 128K decode 6.43×，接近 native DSA，700B 规模 96–99% 吞吐。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。training-free，但需训练 subspace；gather-free kernel 对 vLLM 的 MLA/GQA 都有参考，Ascend 需 per-head 选择与无 gather 实现。
- **DeepSeek 栈组件**：无（MLA/DSA）

##### L23. [Near-Far Attention: Region-Aware Sparse Retrieval for Long-Context LLM Decoding](https://arxiv.org/abs/2611.30554)

- **来源**：论文（arXiv 预印本） · 2026-11-23
- **摘要**：统一 page scoring 忽略近远差异；NFA prefill 用 Lightweight Gate Estimator 标记可跳区域（<1% dense prefill 时间），Calibration-Free Subspace Extractor 提供共享特征，Distance-Aware Two-Level Selector 联合排序；Qwen3-8B 512K 算子 5.49×、整模型 decode 2.97×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。对 GQA/MLA 都适用，训练-free；vLLM 可接在 page 选择前，Ascend 需两级选择 kernel 与 region gate。
- **DeepSeek 栈组件**：无

#### L3. 服务化 / KV / 硬件

##### L24. [UnifiedKV: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving](https://arxiv.org/abs/2612.15197)

- **来源**：论文（arXiv 预印本） · 2026-12-09
- **摘要**：PD 分离把 KV 全放 decode HBM，稀疏注意力下容量先于算力耗尽；UnifiedKV 把配对 prefill/decode 放同一 NVLink 域，热页留 decode、冷页池在 prefill HBM，per-layer block 管理 + capacity-aware 调度 + 双粒度缓存；SLO goodput 1.49–1.77× vs pure-HBM vLLM，1.51–1.70× vs HiSparse。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。对 vLLM PD 分离直接相关；需要 NVLink 域内跨实例 KV 管理，Ascend 要换成 UB/HCCL 与 Mooncake/Memcache 的等价路径。
- **DeepSeek 栈组件**：无（PD 分离）

##### L25. [MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving](https://arxiv.org/abs/2612.09588)

- **来源**：论文（arXiv 预印本） · 2026-12-06
- **摘要**：多轮 agent KV 历史爆 HBM/DRAM；MFlashKV 用训练 2 层 lookahead 让 selection 提前，形成 selection/fetch 两个窗口；index 留 HBM，每 miss 读 4KiB SSD，cache planner + GPU-driven transport；MiniMax-M4 保持 HBM 级吞吐，输出吞吐 1.5–1.8× vs Janus，TPOT -48–52%。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。模型-存储协同，需要 2 层 lookahead 与 SSD 路径；vLLM 可借鉴 selection/fetch 分离，Ascend 需 NVMe over UB/本地 SSD 支持。
- **DeepSeek 栈组件**：无

##### L26. [Sieve: Adaptive Late Materialization of FP8 KV for Sparse-Attention Prefill](https://arxiv.org/abs/2612.11674)

- **来源**：论文（arXiv 预印本） · 2026-12-07
- **摘要**：agent append prefill 只读 5–31% 上下文，且每条被约 11 个 query 选中；Sieve 在 persistent attention kernel 的专用 warp group 里做 late materialization，按请求选 union/whole-context 转换；输出 bitwise 一致，append-only prefill 1.43×，平均 1.32×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 量化 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。FP8 KV + BF16 计算，late materialization 直接适配 vLLM 的 FP8 KV attention；Ascend 需 persistent kernel 与 warp group 支持。
- **DeepSeek 栈组件**：无

##### L27. [AVSG: Accelerated Vectorized Sparse Gather for Efficient KV Cache Offload in Sparse-Attention LLM Serving](https://arxiv.org/abs/2609.37538)

- **来源**：论文（arXiv 预印本） · 2026-09-29
- **摘要**：DSA 每步只选部分 token 但需全 KV；AVSG 用向量化哈希匹配复用 HBM buffer、按核均分 H2D、lifetime 管理、MTP 内共享 slot；单 NPU 哈希匹配 2.80×，有效 H2D 带宽 34.44×，8K buffer 94.83% hit，TPOT -39%、吞吐 1.27×。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。代码在 CANN recipes，直接面向 Ascend；vLLM 可借鉴 miss-only transfer 与 buffer 复用，Ascend 侧可优先复现。
- **DeepSeek 栈组件**：无（DSA；CANN recipes）

##### L28. [Efficient Agentic LLM Serving over SSD-based Sparse KV Storage (Janus)](https://arxiv.org/abs/2609.36938)

- **来源**：论文（arXiv 预印本） · 2026-09-29
- **摘要**：agent 会话历史长，稀疏 KV 选择依赖中间值，SSD 读在关键路径；Janus 用模型自身 selection 模块在较早中间值预测 KV 需求，重叠 SSD 读，miss 在读前补；合并相邻读、顺序写、限制后台写；TTFT 1.57–3.69×（平均 1.22–1.85×）。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。SSD-centric KV，需要模型 selection 模块与 SSD 调度；vLLM 可借鉴预测式预取，Ascend 需本地/远程 SSD 路径。
- **DeepSeek 栈组件**：无

##### L29. [HiSparse: Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management](https://arxiv.org/abs/2608.07009)

- **来源**：论文（arXiv 预印本） · 2026-08-07
- **摘要**：top-k 稀疏 decode 仍把全 KV 放 HBM，容量先于算力耗尽；HiSparse 全历史放 host、GPU 固定 cache，fused CUDA kernel 在 decode graph 内完成 hit/LRU/H2D，跨层共享 selection 时做 exact layer-wise prefetch；H200/B200/GH200 峰值吞吐 4.7×，per-token 延迟相当。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。已合入 SGLang，indexer-agnostic；vLLM 可移植 host KV cache 与 graph 内 hit/LRU；Ascend 需 host 大页与 N2D 拷贝路径。
- **DeepSeek 栈组件**：无

##### L30. [Heterogeneous LLM Serving with General-Purpose Processing-Near-Memory for Retrieval-Based Sparse Attention (KARAT)](https://arxiv.org/abs/2608.03555)

- **来源**：论文（arXiv 预印本） · 2026-08-04
- **摘要**：把 KV 与 index key 放到 PNM 节点，GPU 只跑 projection/MoE；KARAT 用 LPDDR 大容量 + 通用计算，配 OFMS 微批调度与 CMR 重平衡；SLO 下吞吐/TDP 2.09–6.13× vs GPU-only。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。依赖 CXL-PNM 硬件，Ascend 当前无对应；可借鉴“KV/index 计算下沉”的分工，不适合短期落地。
- **DeepSeek 栈组件**：无

##### L31. [Translating KV Caches Between Hybrid-Attention Language Models: MLA Latents, Linear-Attention States and Sparse-Attention Indexers](https://arxiv.org/abs/2611.12062)

- **来源**：论文（arXiv 预印本） · 2026-11-09
- **摘要**：把源模型 KV 映射到目标模型格式，避免重读历史；MLA latent 用 token-wise 线性映射，recurrent state 闭式修正/重放，sparse attention target 用预测 indexer key；64K TTFT 比 re-read 快 18.7–46.8×，检索召回接近 native。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。对模型热更新/多模型路由有启发；vLLM 的 prefix cache 需要版本化 KV 格式，Ascend 需 MLA/indexer 布局适配。
- **DeepSeek 栈组件**：无（MLA/indexer）

##### L32. [ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models](https://arxiv.org/abs/2611.39144)

- **来源**：论文（arXiv 预印本） · 2026-11-28
- **摘要**：4-bit attention 检索退化源于 dominant key direction 的量化误差与检索头窄 margin；ZenMargin 用 causal centering + Hadamard 平滑，KV 拆 primary/residual 两个 4-bit limb，prefill 只读 primary 95–99% block，decode 零重排复用；RTX 5090 867–967 TFLOPS，KV -44%，吞吐 2.1–2.9× vs BF16 FlashInfer。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 量化 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。对 FP4 KV 与检索头精度有直接启发；vLLM 可做 NVFP4 KV 的 margin-gated 路径，Ascend 需 FP4 支持与两 limb 布局。
- **DeepSeek 栈组件**：无

##### L33. [MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale](https://arxiv.org/abs/2612.07395)

- **来源**：厂商技术报告（arXiv 预印本） · 2026-12-04
- **摘要**：稀疏注意力理论 FLOPs 降不等于端到端加速；MSA2 用 shared-KV MQA + 更大 head dim 提高算术强度，index branch 用 multi-head logits max + 低精度 matmul/max + learned softmax pooling，2 层 lookahead 把 index scoring/KV load 移出关键路径；MiniMax-M4 每层部署，KV 比 M3 降 4×，FP8 prefill/decode sparse TFLOP/s 4.48×/8.00×。
- **与 DeepSeek 模型演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**高**。是模型-系统协同设计，不能直接移植；vLLM 可借鉴 index branch/lookahead 与 Top-k kernel，Ascend 需整套 sparse attention 算子。
- **DeepSeek 栈组件**：无

##### L34. [HeadMem: Turning an LLM's Retrieval Heads into a Compact Memory for Later Question](https://arxiv.org/abs/2611.41395)

- **来源**：论文（arXiv 预印本） · 2026-11-30
- **摘要**：只存 retrieval heads 的压缩 key（比 Llama-3.1-8B KV 少 290×），每个 question 用这些头的 softmax 选 token 重读；多问题 RULER 超过 4 种 KV 压缩，可与 StreamingLLM/SnapKV/BM25/dense retriever 组合，128K 超过 BM25 与 reranked RAG。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。training-free，需要识别 retrieval heads；vLLM 可做 per-head KV 压缩/重读，Ascend 需 head 级 cache 管理。
- **DeepSeek 栈组件**：无

##### L35. [When Should an Agent Refresh? Adaptive Index Reuse for Efficient Long-Horizon Reasoning (AIR)](https://arxiv.org/abs/2611.01429)

- **来源**：论文（arXiv 预印本） · 2026-11-01
- **摘要**：agent 证据会突变，固定跨层复用不够；AIR 保留 IndexCache 执行，学习每个 episode segment 刷新层数，controller 读完成计算与最新 tool 事件，按 terminal reward 在 compute budget 下选 nested pattern；Qwen3-4B 128K SWE-bench 27.0→32.4%，五个 benchmark 时间/成功任务下降。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：调度 / 算子
- **vLLM / vLLM-Ascend 启示与迁移成本**：**中**。在 IndexCache 上加 learned controller，适合 agent 负载；vLLM 调度器需感知 tool event/reward，Ascend 可先做静态分段策略。
- **DeepSeek 栈组件**：无

##### L36. [SparseGUI: Accelerating Long-Horizon GUI Agents with Learned Sparse Attention](https://arxiv.org/abs/2612.02762)

- **来源**：论文（arXiv 预印本） · 2026-12-01
- **摘要**：保留全分辨率截图历史，轻量 indexer 从 frozen agent dense attention 学 query/layer 选择；160–196K 上下文 per-step 1.48×、decode 1.84×，可选 KV offload 峰值 24.3 GiB vs 46.6 GiB。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。GUI agent 专用，需要训练 indexer；方法与 DeepSeek 模型无关，但可借鉴多模态 agent 的 per-layer 选择。
- **DeepSeek 栈组件**：无

##### L37. [ANOR: Scaling Sparse Attention with a GPU-PNM Computing Hierarchy](https://arxiv.org/abs/2611.30417)

- **来源**：论文（arXiv 预印本） · 2026-11-23
- **摘要**：PNM-centric 会让低带宽 PNM 成瓶颈；ANOR 在 GPU 上算大部分注意力（最近 selected entry cache），miss 在 PNM 算，bounded cache update + Early Streaming Buffer + adaptive cache factor；decode 吞吐 2.3× vs HiSparse、2.0× vs PNM baseline。
- **与 DeepSeek 模型演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度
- **vLLM / vLLM-Ascend 启示与迁移成本**：**不适用**。依赖 CXL-PNM 硬件；Ascend 无对应，短期只做架构预研。
- **DeepSeek 栈组件**：无


## 方法与口径

- 截止日期：2026-12-10（A–M 主报告）；N 节 Engram/mHC 专题增补至 2026-12-11。
- arXiv 元数据：export.arxiv.org API（66 条）。
- 论文全文：本地机器抽取的 71 篇笔记。
- 代码快照：vLLM 2026-11-14（62d4bc3）；vLLM-Ascend 2026-11-28（f6be13ce9）。
- 网页与 PR：公开搜索与仓库页面；V4.1 技术报告的 99 条引用已做主题筛选。
- 可信度分级：官方技术报告/代码/Release Notes 为一手；vLLM PR/Issue 为工程事实但需核对合并状态；论文（预印本）未经同行评审；未证实条目在正文中标注。
- 厂商 benchmark（vLLM、NVIDIA、DeepSeek）未做独立复现，跨厂商数字不可直接比较。

> 生成于 2026-12-10 · 仅供技术预研与排期参考 · 所有外链以发布时为准。

---

## M. 补充：V4.1-Flash 专项横向速查（2026-12-11）

> 本节为 2026-12-11 补充，基于上一轮全网扫描整理；不重复上文 O1–O16、V1–V13、S1–S11、P1–P26 的单卡细节，只做横向对照、版本映射与排期建议。单卡链接见上文对应编号。

### M1. Mega 系列算子对照

| 算子 | 所属库 | 融合内容 | 公开收益 | vLLM 接入 | vLLM-Ascend 现状 |
|---|---|---|---|---|---|
| **MegaAttention** | FlashMLA | Q-norm（仅 V4）/ Q-RoPE / core attention / O-RoPE / FP8 cast；读 NVFP4 压缩 KV | kernel 效率 1.45×；NVFP4 KV 比 FP8 小 45% | #56935 | SparseFlashMLA/QLI/QSFA 已有；完整 MegaAttention 等价物**未证实**，迁移中–高 |
| **Mega-Gate** | DeepGEMM | gate GEMM + expert scoring + bias + top-k | 1.18–1.31×（中等 batch） | #56266 | v0.34 有 fused gating/EPLB；完整 Mega-Gate 等价**未证实**，迁移中 |
| **Mega-mHC** | DeepGEMM | post step + delayed-pre step + RMSNorm | 1.14–1.51× vs TileLang（GB200） | #56962 | v0.34 有 hyper-connection kernel 优化；完整 Mega-mHC 等价**未证实**，迁移中 |
| **MegaMoE** | DeepGEMM | EP dispatch + Linear-1 + Linear-2 + combine | 1.50–1.73×，最高 1.96× | DeepGEMM #304 / vLLM 已用 | fused MC2/MegaMoE；A3 W8A8 端到端 1.6–1.8×；迁移低–中 |
| **DeepSelect** | DeepSelect | DSA indexer / sampler TopK | 2–20× vs torch.topk | #62240 等 | 原生 Ascend TopK；QLI 已优化；迁移低 |

> 命名说明：**MegaAttention** 是 vLLM/FlashMLA 的工程命名，V4.1 技术报告称其为 “fused-RoPE-attention-RoPE-cast kernel”；Mega-Gate/Mega-mHC/MegaMoE 属于 DeepGEMM；DeepSelect 是独立 TopK 库，不是论文。公开收益为官方/框架方口径，未独立复现。

### M2. vLLM 关键 PR 速查

| PR | 内容 | 价值点 | 迁移成本 | 组件 |
|---|---|---|---|---|
| [#56962](https://github.com/vllm-project/vllm/pull/56962) | Integrate Mega-mHC from DeepGEMM | 算子 | vLLM 低 / Ascend 中 | mHC |
| [#56266](https://github.com/vllm-project/vllm/pull/56266) | Integrate Mega-Gate from DeepGEMM | 算子 | vLLM 低 / Ascend 中 | MoE |
| [#56935](https://github.com/vllm-project/vllm/pull/56935) | FlashMLA MegaAttention + NVFP4 compressed KV | 算子、KV、量化 | vLLM 低 / Ascend 高（NVFP4） | FlashMLA |
| [#56254](https://github.com/vllm-project/vllm/pull/56254) | DeepGEMM sparse MQA logits 接入 V4.1 indexer | 算子、KV | vLLM 低 / Ascend 中 | DSA |
| [#57603](https://github.com/vllm-project/vllm/pull/57603) | mHC 系数在 side stream 重叠（小 TP batch） | 算子、调度 | vLLM 低 / Ascend 中 | mHC |
| [#58634](https://github.com/vllm-project/vllm/pull/58634) | 小 batch WO-A + inverse RoPE + MXFP8 量化融合 | 算子、量化 | vLLM 低 / Ascend 中 | FlashMLA/DeepGEMM |
| [#62240](https://github.com/vllm-project/vllm/pull/62240) | prefill indexer 用 DeepSelect BF16 TopK | 算子 | vLLM 低 / Ascend 低 | DeepSelect/DSA |
| [#59894](https://github.com/vllm-project/vllm/pull/59894) | decoder replay 中裁掉 layer 20 的冗余计算 | 调度、KV | vLLM 低 / Ascend 中 | SWA replay |
| [#62009](https://github.com/vllm-project/vllm/pull/62009) | EPLB symm_mem 权重迁移 + MegaMoE replica mapping 融合 | 通信、调度 | vLLM 低 / Ascend 中 | DeepEP/EPLB/MegaMoE |
| [#61395](https://github.com/vllm-project/vllm/pull/61395) | 异构 target/draft EPLB（DSpark draft 128 experts/top-3） | 通信、调度 | vLLM 低 / Ascend 中 | DSpark/EPLB |
| [#57977](https://github.com/vllm-project/vllm/pull/57977) | DeepGEMM kernel 之间保持 activations MXFP8 | 量化、算子 | vLLM 低 / Ascend 中 | DeepGEMM |
| [#66552](https://github.com/vllm-project/vllm/pull/66552) | Engram 128-row lookup tile；GPU 表跨 engine 切分 | 算子、KV、服务化 | vLLM 低 / Ascend 中 | Engram |
| [#61868](https://github.com/vllm-project/vllm/pull/61868) / [#61869](https://github.com/vllm-project/vllm/pull/61869) | GB300 专用 decode 路径 / DSpark draft | 调度、服务化 | vLLM 低 / Ascend 不适用 | DSpark/Mega |
| [#57448](https://github.com/vllm-project/vllm/issues/57448) | DeepSeek V4.1 跟踪 issue | 服务化 | — | — |

### M3. vLLM-Ascend release notes 版本映射

| 版本/日期 | DeepSeek V4/V4.1 相关内容 | 价值点 | 启示/迁移 | 组件 |
|---|---|---|---|---|
| [v0.21.0rc1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.21.0rc1)（2026-06-16） | V4 在 Ascend 950 端到端：DSA attention backend、KV cache、MTP、piecewise graph；compressor 算子；SparseFlashAttention；LightningIndexer ACLNN ops | KV、算子、调度 | V4 在 Ascend 从 0 到 1；vLLM 的 hybrid KV/compressor 抽象可复用 | DSA |
| [v0.23.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.23.0)（2026-08-16） | DSA multistream overlap（#9433/#9441/#9450/#10518）；IndexCache 复用 topk_indices（#9390）；compressor metadata 上 device（#10741）；C8 INT8 KV；MXFP 量化；EPLB | 算子、通信、KV、量化 | 多流重叠 + IndexCache 是低成本高收益；Ascend 可继续做 candidate-block 扫描 | DSA/IndexCache |
| [v0.30.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0)（2026-10-29） | V4.1 上 Model Runner V2；torch.compile；TurboQuant 4-bit latent KV；FlashMLA decode 与 DCP/DSpark；`mixed_quant_sparse_flash_mla`；MegaMoE | KV、算子、量化、调度 | V4.1 进入稳定线；TurboQuant 是 Ascend 侧 FP4 KV 的替代路线 | FlashMLA/DeepGEMM/DSpark |
| [v0.32.0rc1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.32.0rc1)（2026-11-10） | V4.1 上 950DT；SWA replay 跨 PCP/DP；QLI Top-K 合并/向量优化（#20441）；QSFA（#20584）；shared host Engram | 算子、KV、服务化 | 950DT 推理闭环；QLI/QSFA 是 Ascend 稀疏注意力核心 | DSA/Engram |
| [v0.34.0rc1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1)（2026-12-03） | V4.1 覆盖 A2/A3/950DT：W4A8/W8A8/MXFP；MegaMoE fused MC2（A3 W8A8 1.6–1.8×）；SparseFlashMLA KV address cache；mHC kernel 优化；EPLB fused gating；shared Engram 降低 host 内存 ~75% | 算子、通信、量化、服务化 | 当前最完整的 V4.1 Ascend 配方；但仍是 RC，需验证 | mHC/Engram/DSpark/MegaMoE |

> 详细 release notes 文本见 [vLLM-Ascend 官方 release notes](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/release_notes.html)。

### M4. 被引文献中的 infra 条目速查

| 文献 | 与 V4.1 的关系 | 框架价值点 | vLLM / Ascend 迁移 | 组件 |
|---|---|---|---|---|
| **IndexCache**（[2603.12201](https://arxiv.org/abs/2603.12201)） | 跨层复用 top-k：Full/Shared layers；CSA2 Reuse Mode 的直接思想来源之一 | KV、算子、调度 | vLLM 低 / Ascend 低（v0.23 #9390 已用） | DSA |
| **HISA**（[2603.28458](https://arxiv.org/abs/2603.28458)） | block 粗筛 + token 精排的两级索引；V4.1 Hierarchical Sparse Indexer | 算子、调度 | vLLM 中 / Ascend 中（索引器需改） | DSA |
| **HySparse**（[2602.03560](https://arxiv.org/abs/2602.03560)） | full/sparse 层交错，sparse 层复用 full 层 KV；CSA2 的 KV 共享前身 | KV、算子 | vLLM 中 / Ascend 中 | DSA |
| **You Only Index Once / CLSA**（[2606.06467](https://arxiv.org/abs/2606.06467)） | 跨层共享 routing index，只索引一次；CSA2 跨层 index 复用 | KV、算子 | vLLM 中 / Ascend 中 | DSA |
| **Comet**（[2502.19811](https://arxiv.org/abs/2502.19811)） | 细粒度 EP 计算-通信重叠；V4 MegaMoE 的对照工作 | 通信 | vLLM 中 / Ascend 中 | DeepEP/MegaMoE |
| **AMLA**（[2509.25224](https://arxiv.org/abs/2509.25224)） | Ascend MLA kernel：MUL-by-ADD rescaling、preload pipeline | 算子 | vLLM 不适用 / Ascend 低–中 | FlashMLA/MLA |

### M5. 对 vLLM / vLLM-Ascend 的落地优先级

**vLLM（NVIDIA）**
- **P0（已具备，核对合并状态）**：Mega-mHC / Mega-Gate / MegaAttention / DeepSelect；SWA Bounded Replay + breakable CUDA graph；sparse MQA logits；mHC side-stream；fused WO-A。
- **P1（直接可排期）**：Engram host 表异步预取 / 2 MB 页 / TP-DP 分片；异构 target/draft EPLB；DEP32 CPU 开销修复；prefix cache + KV pool 在 agentic 负载下的命中率。
- **P2（预研）**：NVFP4 KV 的精度/布局；Vera Rubin 双内存域 kernel；DSpark confidence 调度与 SLA 的联合优化。

**vLLM-Ascend**
- **P0（v0.30–v0.34 已落地，重点验证）**：QLI / QSFA / SparseFlashMLA；DSA multistream overlap；SWA replay 跨 PCP/DP；shared host Engram；MegaMoE fused MC2；DSpark adaptive verification。
- **P1（低成本高收益）**：IndexCache 复用 top-k；candidate-block 扫描；SparseFlashMLA KV address cache；mHC kernel 优化；EPLB fused gating；quantized all-reduce。
- **P2（缺口/预研）**：完整 MegaAttention/Mega-Gate/Mega-mHC 等价物；NVFP4 KV 的 Ascend 替代（TurboQuant / C8 INT8 / MXFP8）；DeepEP-Ascend 特性对齐；大规模 EPLB/P-D 调优；V4.1-Pro 兼容性预留。

### M6. 信息缺口补充

- **V4.1-Pro**：截至 2026-12-11，未发现官方模型卡、权重、定价或 API 名称；仅有 V4.1-Flash 公告中的条件性提及和社区传闻。不要按 V4.1-Pro 做生产规划。
- **MegaAttention Ascend 等价物**：vLLM-Ascend 走 SparseFlashMLA/QLI/QSFA，是否与 MegaAttention 的融合边界、KV 布局、性能等价，公开资料不足。
- **Mega-Gate / Mega-mHC Ascend 等价物**：v0.34 有 fused gating/EPLB 与 hyper-connection kernel 优化，但“同一融合边界”的完整等价未证实。
- **DeepEP-Ascend 特性对齐**：官方/InfoQ 有性能口径，但 FP8 dispatch、EngramBuffer、PP/CP/DP primitives 的完整对齐需逐项确认。
- **性能数字**：vLLM 5.3×、SGLang 1.04×、TensorRT-LLM +64.5%、Ascend 1.6–1.8× 等均为官方/框架方口径，未独立复现。
- **vLLM-Ascend v0.34.0rc1**：是 release candidate，不是稳定版；release notes 更新快，落地前核对 live docs。
- **参数量**：官方为 552B backbone + 196B Engram；部分二手来源写 754B/763B，建议以官方拆分为准。

### M7. 补充来源

- [DeepSeek-V4.1-Flash 技术报告](https://arxiv.org/abs/2609.19969) / [PDF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- [DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)
- [DeepSeek-V4.1-Flash 官方公告](https://www.deepseek.com/en/news/deepseek-v4-1-flash/)
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA) / [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) / [DeepSelect](https://github.com/deepseek-ai/DeepSelect) / [DeepEP](https://github.com/deepseek-ai/DeepEP) / [TileKernels](https://github.com/deepseek-ai/TileKernels) / [DeepInfer](https://github.com/deepseek-ai/DeepInfer)
- [DeepGEMM PR #304](https://github.com/deepseek-ai/DeepGEMM/pull/304) / [PR #432](https://github.com/deepseek-ai/DeepGEMM/pull/432)
- [vLLM: V4.1-Flash 5x](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) / [vLLM: Serving at Scale](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep) / [vLLM: Vera Rubin](https://vllm.ai/blog/2026-11-12-deepseek-v41-flash-vera-rubin)
- [vLLM-Ascend release notes](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/release_notes.html)
- [InfoQ: DeepSeek 开源昇腾平台基础设施组件](https://www.infoq.cn/article/t5i2Yv2z0LwIbK36lteR)
- [mHC](https://arxiv.org/abs/2512.24880) / [Engram](https://arxiv.org/abs/2601.07372) / [DSpark](https://arxiv.org/abs/2607.05147) / [IndexCache](https://arxiv.org/abs/2603.12201) / [HISA](https://arxiv.org/abs/2603.28458) / [HySparse](https://arxiv.org/abs/2602.03560) / [YOIO](https://arxiv.org/abs/2606.06467) / [AMLA](https://arxiv.org/abs/2509.25224)

---

## N. 专题补充：Engram 条件记忆与 mHC 连接机制（2026-12-11）

> 2026-12-11 增补。检索式：`Engram`、`conditional memory`、`n-gram memory`、`ngram embedding`、`mHC`、`manifold-constrained hyper-connections`、`hyper-connections`、`DeepSeek-V4.1`、`DeepSeek-V4.1-Flash`、`Mega-mHC`、`Engram inference`；数据源为 arXiv API、OpenAlex 引用图、GitHub API、vLLM / vLLM-Ascend 官方文档与 release notes。时间窗 2026-01 至 2026-12-11，重点为 2026-09 之后的新增条目。
>
> 说明：本节是 B 节“架构与推理系统预研”的专题增补，新增卡片编号从 **P27** 接续，格式与 B 节一致；不改动 A–M 的原有结论。所有论文均为预印本或厂商报告，未做独立复现；PR 状态以 2026-12-11 GitHub API 为准；无法验证的条目在 N6 集中标注。

### N1. 速查表

#### N1.1 工程与文档增量（P27–P37）

| ID | 标题 | 主题 | 对 V4.1 的关系 | vLLM / Ascend 迁移 |
|---|---|---|---|---|
| P27 | [Engram: conditional memory via n-gram lookups (vLLM docs)](https://docs.vllm.ai/en/v0.35.0/features/engram/) | Engram 部署语义 | 推理系统 | vLLM 已实现 / Ascend 中 |
| P28 | [vLLM v0.35.0 Release Notes](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) | 跨引擎 Engram/PLE 池 | 推理系统 | vLLM 低 / Ascend 中 |
| P29 | [vLLM #67539 Engram pool](https://github.com/vllm-project/vllm/pull/67539) | 按行跨引擎切表 | 推理系统 | 中–高 |
| P30 | [vLLM #68685 Grace EGM](https://github.com/vllm-project/vllm/pull/68685) | 表放 Grace EGM | 推理系统 | 不适用（无 EGM） |
| P31 | [vLLM #70039 async Engram prefetch](https://github.com/vllm-project/vllm/pull/70039) | side stream 预取 | 推理系统 | 低–中 |
| P32 | [vLLM #70177 DP-shared CPU Engram](https://github.com/vllm-project/vllm/pull/70177) | 同节点 DP 共享表 | 推理系统 | 低 |
| P33 | [vLLM-Ascend #24606 cross-DP HBM Engram](https://github.com/vllm-project/vllm-ascend/pull/24606) | 950 上按行分片 + DeepEP | 推理系统 | 低（已合入） |
| P34 | [vLLM-Ascend #24722 URMA Engram RFC](https://github.com/vllm-project/vllm-ascend/pull/24722) | AIV URMA 共享数据面 | 推理系统 | 中–高 |
| P35 | [vLLM-Ascend #23566 SSD Engram offload](https://github.com/vllm-project/vllm-ascend/pull/23566) | SSD 分层 + DDR row cache | 推理系统 | 中 |
| P36 | [vLLM-Ascend v0.34.0rc1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1) | shared host Engram ~75% | 推理系统 | 低（RC） |
| P37 | [vLLM-Ascend v0.30.0.post2](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2) | SWA + KV Pool 精度修复 | 推理系统 | 低 |

#### N1.2 Engram / 条件记忆论文（P38–P44）

| ID | 标题 | 主题 | 对 V4.1 的关系 | 迁移 |
|---|---|---|---|---|
| P38 | [Tokenizer-Agnostic Engram Module](https://arxiv.org/abs/2607.29065) | 去 tokenizer 耦合 | 架构 | 低–中 |
| P39 | [Tensorizing Engram](https://arxiv.org/abs/2606.08347) | CP 分解共享 latent | 架构 / 训练 | 中 |
| P40 | [FactorEngram](https://arxiv.org/abs/2609.35578) | basis-level gating | 架构 | 中 |
| P41 | [Memory Grafting](https://arxiv.org/abs/2605.20948) | 离线造表 + 精确后缀查表 | 架构 / 训练 | 中 |
| P42 | [N-Gram Memories at Two Bits](https://arxiv.org/abs/2610.21810) | 2-bit 表压缩 203→51GB | 推理系统 | 高 |
| P43 | [Scaling Laws for LLM Memory Sparsity](https://arxiv.org/abs/2611.37471) | PKM/MoE/dense 分区 | 架构 / 训练 | 不适用 |
| P44 | [The COUNT](https://arxiv.org/abs/2610.20456) | host n-gram counts 零参数表 | 架构 / 推理系统 | 中 |

#### N1.3 mHC / CED 论文（P45–P54）

| ID | 标题 | 主题 | 对 V4.1 的关系 | 迁移 |
|---|---|---|---|---|
| P45 | [How Does mHC Use Its Residual Streams?](https://arxiv.org/abs/2609.05309) | V4-Flash 四流实测 | 架构 / 推理系统 | 中 |
| P46 | [mHC-lite](https://arxiv.org/abs/2601.05732) | 精确双随机、免 SK | 架构 / 训练 | 中 |
| P47 | [Accelerating Birkhoff Projection](https://arxiv.org/abs/2606.07574) | Newton + 隐式微分，>20× | 训练 / 推理系统 | 中 |
| P48 | [cmHC](https://arxiv.org/abs/2611.27193) | 几何收缩 + Ascend 融合算子 | 架构 / 推理系统 | 低 |
| P49 | [TPHC](https://arxiv.org/abs/2611.23026) | TP shard 与 stream 绑定 | 架构 / 训练 | 中–高 |
| P50 | [SimpleHC](https://arxiv.org/abs/2611.05984) | 去掉 residual mixing | 架构 / 训练 | 中 |
| P51 | [xHC / xHC-Flash](https://arxiv.org/abs/2607.14530) | N=16、只更新 4 流 | 架构 / 训练 | 高 |
| P52 | [oHC](https://arxiv.org/abs/2609.02672) | SO(4) 四元数闭式构造 | 架构 / 训练 | 中 |
| P53 | [LooM](https://arxiv.org/abs/2611.06835) | CED 循环 + KV 不随轮数增长 | 架构 / 推理系统 | 高 |
| P54 | [HySparse2](https://arxiv.org/abs/2609.26368) | 两级 KV bridging + prefill early-exit | 架构 / 推理系统 | 高 |

### N2. 官方技术报告中的 Engram / mHC 细节

V4.1-Flash 技术报告（[2609.19969](https://arxiv.org/abs/2609.19969)）是本节所有工程判断的一手依据。O1 已给整篇摘要，这里只补 Engram 与 Single-Pass mHC 的规格，便于直接对照实现。

| 章节 | 关键内容 | 对框架的含义 |
|---|---|---|
| §2.4.1 Single-Pass mHC | 把输入混合系数整体前移一个 block，使本 block 的 mHC Pre 不再依赖本 block 刚算出的 residual；Mega-mHC 单 kernel 融合 residual update、input mixing、系数预测与 FP8 cast。普通 mHC 需 `(3n+2)d` 激活读写，Single-Pass 为 `(2n+2)d`；n=4，Sinkhorn 20 次 | 推理侧可以把 3 个边界算子压成 1 个 launch；但 kernel 必须按“shifted”语义实现，不能直接复用普通 mHC 的 TileLang 路径 |
| §2.4.2 Engram 规格 | 196B 参数均分到 2 个模块；每模块 n-gram order `{2,3,4}`、8 个 hash head、每 order embedding dim 2048；每 head 约 16M 行（表大小为不同素数）；表与 key/value projection 均为 FP8；放在第 1、14 层（0-indexed）；推理时按 token 序列确定性寻址，host 表经后台 RDMA 预取，第 1 个模块的预取与第 1 个 Transformer block 重叠 | 两层的预取窗口完全不同：第 1 层几乎无前置计算可藏，第 14 层有十余层可藏；per-layer deadline 调度是 Ascend 的第一优先级 |
| §3.1.3 Engram 并行 | 表按行切到专用 engram parallel process group；lookup index 只依赖输入 token；FP8 行 + scale 直接送后续 GEMM；训练时 Sinkhorn 维护行/列 scaling，行归一化与列部分统计融合进一个 kernel；RL rollout 期间表常驻 GPU | 推理引擎需要“表行分片 + 远程行取回 + FP8 直通 GEMM”三件事；Ascend #24606 正是这条路线 |
| §3.2 kernel flow | CSA2 Reuse Mode 层 prefill 仅 15 个 kernel、decode 仅 11 个；Mega-Gate/Mega-mHC/Mega-MoE 在 DeepGEMM，FlashMLA 提供 fused-RoPE-attention-RoPE-cast，TileKernels、DeepSelect 补足 | 下一代模型的“可服务性”在 kernel 数量上已经收敛；框架竞争的焦点从“能不能跑”转向“融合边界是否与官方 kernel 对齐” |

> 备注：Engram 在 V4.1 报告参考文献中以 ACL 2026 正式论文出现（Proceedings of the 64th ACL, pp. 4968–4990）；arXiv v1 仍是 2026-01-12 预印本。该会议信息来自官方报告引用，未独立核对 ACL 论文集。

### N3. 逐篇卡片（P27–P54）

#### P27. [Engram: conditional memory via n-gram lookups (vLLM docs)](https://docs.vllm.ai/en/v0.35.0/features/engram/)

- **来源 / 日期**：官方文档 · 2026-11-25
- **摘要**：vLLM 对 V4.1-Flash Engram 的完整部署说明。两张表各约 384M 行，FP8 256 B/行 + ue8m0 block-32 scale，合计约 200 GB；NVFP4 checkpoint 降到约 104 GB（97 GiB）。默认 `cpu_offload=true`，表放 pinned host memory，Triton kernel 通过 UVA 直接查，side CUDA stream 预取并与前面层计算重叠。支持 `embedding_across_dp`（TP×DP 头分片、每步交换 hash id 与行）、`dp_shared_memory`（同节点 DP 共享一份 TP shard，`/dev/shm` + `cudaHostRegister`）、`peer_group_size/store/transport`（跨引擎按行切表；NVLink 默认放 EGM，RDMA 从 HBM/host 取，fetch 可被 CUDA graph 捕获）。限制：peer group 要求 TP=1、PP=1；DeepSeek V4.1 Engram 不支持 DBO/microbatch；权重不可热重载；仅 CUDA-alike 平台。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：低–中**。vLLM 侧已是官方能力，不需要新模型接入；Ascend 侧可把 `embedding_across_dp`、`dp_shared_memory`、`peer_group` 分别映射到 shared_engram、`/dev/shm`/2 MiB 对齐、memfabric/URMA。真正要核对的是 TP=PP=1 限制在 Ascend PCP/DCP 拓扑下是否同样成立。

#### P28. [vLLM v0.35.0 Release Notes](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)

- **来源 / 日期**：vLLM Release Notes · 2026-12-08
- **摘要**：v0.35.0 把“跨引擎 NVLink/RDMA Engram & PLE pools”写进正式发布（#67539、#68684、#68685），同时包含 GDS KV offloading、Mooncake host-pool import、异步 CPU tier 初始化等。对 V4.1 的含义是：Engram 表从“每个 P/D 实例一份”转为“一组引擎共享一份只读表”，prefill 与 decode 可以各自建组，也可以合组。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。Ascend 已有 `shared_engram`、memfabric、URMA 三条共享路线，但没有 Grace EGM；跨引擎池的 CUDA graph 捕获语义、lease/重启语义需要与 Ascend 的 ACLGraph replay 对齐。

#### P29. [vLLM #67539: Engram pool: split Engram tables across engines over NVLink or RDMA](https://github.com/vllm-project/vllm/pull/67539)

- **来源 / 日期**：vLLM PR（已合并） · 2026-11-20
- **摘要**：新增 `vllm/distributed/engram_pool/`：把只读表按行切到一组引擎的所有 GPU；行可经 NVLink 从 HBM/EGM 取，或经 RDMA 从 HBM/host 取；无 owner host/进程，verbs 通过 ctypes；fetch 可被 CUDA graph 完整捕获。V4.1 原有的跨引擎 peer group（#66552）迁移到该池，新增 `peer_group_transport: nvlink | rdma`。改动 +3213/−215、16 个文件。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：中–高**。Ascend 的对应物是 shared_engram + memfabric/URMA，需要把“按行切表、远程 fetch、graph replay”做成同一抽象；当前 Ascend 侧仍是多条实现并存（#21246/#23117/#24606/#24722），尚未收敛成 `engram_pool` 这样的统一层。

#### P30. [vLLM #68685: Back NVLink peer shards with Grace EGM](https://github.com/vllm-project/vllm/pull/68685)

- **来源 / 日期**：vLLM PR（已合并） · 2026-11-23
- **摘要**：用 Grace Extended GPU Memory（EGM）承载 NVLink Engram 池分片。4×GB200 上 V4.1-Flash 两张表按组切分后仍占 47.21 GiB HBM/GPU，启动两个 DEP2 prefill 引擎时耗尽显存；改用 EGM 后把 188.83 GiB 表存储移出 HBM，两个引擎以同一份分片正常服务。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：不适用**。Ascend 没有 Grace EGM；可借鉴的是“只读大表放 CPU 近存/超节点共享内存、HBM 只留热行”的分层原则，对应 Ascend 的 host UVA + UB/RDMA 共享。

#### P31. [vLLM #70039: Support asynchronous prefetch for Engram lookups](https://github.com/vllm-project/vllm/pull/70039)

- **来源 / 日期**：vLLM PR（Open） · 2026-11-26
- **摘要**：HY4-Flash 在进入 decoder loop 前已算好所有 Engram 层的 n-gram hash，lookup 只依赖 hash ID 与表权重，因此可独立于 decoder hidden state 调度。PR 在专用 side stream 上预取 embedding，并与 decoder 计算重叠，同时保留 projection、TP AllReduce、gated update 语义。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：低–中**。vLLM-Ascend 已有 `multistream_engram_overlap`，可直接对照“提前算 hash、side stream 预取、每层等待”的边界；难点是 breakable PIECEWISE graph 下 producer/consumer 的 event 放置（参见 #24914）。

#### P32. [vLLM #70177: Support DP-shared CPU Engram tables](https://github.com/vllm-project/vllm/pull/70177)

- **来源 / 日期**：vLLM PR（Open） · 2026-11-26
- **摘要**：同节点 DP 副本共享 CPU-offload Engram 表，复用 #60390 的 node-local DP-shared host storage。8×H200（TP2 DP4 EP8，Hy4-Flash-FP8）上 node `MemAvailable` 增加 391.9–393.0 GB，约一份 118 GiB 表替代四份；无 forward 改动、无新增 collective。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：低**。Ascend 的 `dp_shared_memory` / `shared_engram` 已覆盖同类需求；可对照其 `/dev/shm`、2 MiB 对齐、`ACL_HOST_REG_MAPPED` 注册与多节点 owner 语义。

#### P33. [vLLM-Ascend #24606: Add cross-DP HBM Engram for DeepSeek V4.1 on Ascend 950](https://github.com/vllm-project/vllm-ascend/pull/24606)

- **来源 / 日期**：vLLM-Ascend PR（已合并） · 2026-12-10
- **摘要**：RFC #24571 的第 3 步。当 hash head 不能整除 Engram group 时，按行切分扁平表，每 rank 只加载自己的 checkpoint slice；DeepEP 为本地 token 取行，包括跨节点 owner 的行；合格的非旋转 MXFP8 Engram 层可直接消费 FP8 行 + E8M0 scale，进入 packed TileKernels gate，否则回退 BF16 lookup。改动 +1459/−168、27 个文件。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信 / 算子
- **DeepSeek 栈组件**：Engram / DeepEP
- **迁移成本：低（已合入 main）**。这是 Ascend 上 Engram 从“host 表”走向“HBM 行分片 + DeepEP 远程取行”的关键一步；落地时要与 PCP/DP 配置、MXFP8 布局、2 MiB 页联合验证，且它晚于 v0.34.0rc1，release note 尚未覆盖。

#### P34. [vLLM-Ascend #24722: Shared Engram data plane via AIV-issued URMA and dynamic readers](https://github.com/vllm-project/vllm-ascend/pull/24722)

- **来源 / 日期**：vLLM-Ascend RFC（Open） · 2026-12-05
- **摘要**：设计 Ascend A5 上的第二条共享 Engram 数据面：一个 owner 注册 packed 202.8 GB 表；每卡 reader 通过 Unix socket attach，按 48 行 batch 发 AIV URMA READ WQE，解压到 BF16；lease membership 覆盖 join、leave、renew、crash retirement。docs-only RFC，无 runtime code、无私有头文件。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 通信
- **DeepSeek 栈组件**：Engram
- **迁移成本：中–高**。与现有 `shared_engram`/`shared_engram_rdma` 并行，适合 A5 超节点；需要实测 48 行粒度的 URMA READ 在 decode 小 batch 下的延迟与完成语义，以及 202.8 GB 单 owner 注册的启动时间。

#### P35. [vLLM-Ascend #23566: Support SSD offloading for DeepSeek V4.1](https://github.com/vllm-project/vllm-ascend/pull/23566)

- **来源 / 日期**：vLLM-Ascend PR（Open） · 2026-11-27
- **摘要**：把 Engram 表放 SSD，降低 DDR 容量需求。包含 SSD table artifact 的自动准备/复用、有界 DDR row cache + native async SSD reads、node-local DP/PCP 共享 cache、host-UVA gather + per-layer readiness、prefill chunk 预取、`FULL_DECODE_ONLY` 支持；每层读完自己的行即可消费，支持 layerwise overlap。改动 +6443/−222、58 个文件。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。Ascend 上 DDR 不足时的关键路线；但 SSD 随机读带宽、2 MiB 大页、URMA/RDMA 共享三者的交互需要实测，尤其是 decode 侧每 token 只读少量行的场景。

#### P36. [vLLM-Ascend v0.34.0rc1 Release Notes](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1)

- **来源 / 日期**：vLLM-Ascend Release Notes · 2026-12-03
- **摘要**：V4.1 覆盖 A2/A3/950DT。shared host Engram 在 4 节点 A3 3P1D 部署中把 host Engram 内存降低约 75%；MegaMoE shared-expert fusion（`enable_fused_mc2=3`）+ INT8 NZ 权重复用使 A3 W4A8 稳态 decode 吞吐提升约 13%；DSpark adaptive verification 动态调 draft depth；A3 Engram gating 与 hash routing 加速；hyper-connection kernel 优化；SparseFlashMLA KV address cache；A2/A3/950DT 配方文档。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 算子 / 通信 / 服务化
- **DeepSeek 栈组件**：Engram / mHC / DSpark / MegaMoE
- **迁移成本：低（已在 RC）**。这是当前最完整的 V4.1 Ascend 配方，但仍是 release candidate；#24606 在 rc1 之后才合入，rc1 的 shared Engram 仍是 host 表共享，不含 cross-DP HBM 行分片。

#### P37. [vLLM-Ascend v0.30.0.post2 Release Notes](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2)

- **来源 / 日期**：vLLM-Ascend Release Notes · 2026-12-08
- **摘要**：修复 V4.1-Flash 在 Atlas 800I A3 + KV Pool 下的精度回归：chunked prefill 时 KV Pool 可能把已释放的 sliding-window slot 以历史 key 发布。现在构建 running-request 元数据前从当前 request 表刷新 SWA group ID，并跳过非正 block ID（#21556）；同时新增 V4.1-Flash A2 部署文档、host pinned memory `207001`/`EL0018` 排障与 DeepSeek-V4.1-Flash 警告。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **DeepSeek 栈组件**：无（SWA / KV Pool）
- **迁移成本：低**。不是 Engram/mHC 专项，但它是 V4.1 在 Ascend 上“SWA + KV Pool + chunked prefill”稳定性的一手证据；升级 v0.30.0 线时必须全量核对 SWA 版本管理。

#### P38. [Tokenizer-Agnostic Engram Module](https://arxiv.org/abs/2607.29065)

- **来源 / 日期**：论文（预印本） · 2026-07-31
- **摘要**：Engram 的 token-level N-gram hashing 与 tokenizer 强耦合，换 tokenizer 就要重训表。本文把 XOR hashing 换成 general polynomial hashing，并把不同 N 的 embedding 放进 joint space；把 N-gram 视为对 byte sequence 的采样，实现 byte-equivalent token sequence 的 hash equivalence。7 页预印本，性能与 Engram 可比。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：低–中**。若下一代模型换 tokenizer 或做多 tokenizer 复用，这是直接可用的表复用路线；引擎侧只需支持新的 hash routine，但 checkpoint ABI 与表布局会变，需要版本化。

#### P39. [Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs](https://arxiv.org/abs/2606.08347)

- **来源 / 日期**：论文（预印本） · 2026-06-06
- **摘要**：每个 n-gram order 单独 hash table 会带来冲突，且嵌套 n-gram 无法共享 latent。TN-gram 用 Canonical Polyadic（CP）分解把 n-gram embedding 表示为共享 token-position factors + order-absorption vectors，用更少参数匹配或超过 Engram-style 模块。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 量化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。需要重训/改 checkpoint；对 host 表容量、lookup 行宽、gate 输入维度都有影响。若下一代 Engram 走 CP 分解，引擎的“一行 = 一个 n-gram”假设要改成“多 factor 组合”。

#### P40. [FactorEngram: Factorized N-gram Memory with Basis-Level Gating for Language Models](https://arxiv.org/abs/2609.35578)

- **来源 / 日期**：论文（预印本） · 2026-09-28
- **摘要**：Engram 把每个检索 embedding 当 monolithic unit、用单一 scalar gate；FactorEngram 改为检索共享 basis dictionary 上的稀疏系数，并用 hidden state 对每个 basis 分别 gate，使多义 pattern 能按上下文读取不同分量；覆盖单 token 与多 token n-gram；340M/1B 上提升 LM 与下游，插入位置以中间层 attention 前最有效。
- **与 DeepSeek 演进的关系**：架构
- **框架侧价值点**：算子 / 服务化
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。basis-level gate 增加 gate 计算与表访问次数，但可降低每行存储、提升多义性；Ascend 需要自定义 gate kernel，不能直接复用现有 `engram_gate`。

#### P41. [Memory Grafting: Scaling Language Model Pre-training via Offline Conditional Memory](https://arxiv.org/abs/2605.20948)

- **来源 / 日期**：论文（预印本） · 2026-05-20
- **摘要**：不从零训练 Engram 表。用 frozen grafting model 离线跑频繁 local n-gram，把 final-token hidden state 存为 memory value；recipient 用 exact longest-match suffix lookup（相对表大小 O(1)）检索，轻量 projection/gate 适配；hash-based Engram fallback 保覆盖。2.8B 规模平均分 51.95（MoE）/52.43（vanilla Engram）→53.86；0.92B 上 Qwen3.5-35B-A3B 作 grafting model 增益最强。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 调度
- **DeepSeek 栈组件**：Engram
- **迁移成本：中**。这是“用现成模型造表”的路线，适合快速给下一代模型加 memory；引擎需同时支持 exact suffix lookup 与 hash fallback 两种寻址，表来源/版本管理更复杂。

#### P42. [N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language Models](https://arxiv.org/abs/2610.21810)

- **来源 / 日期**：论文（预印本） · 2026-10-15
- **摘要**：提出 Conditional Program（CP）：每行用短 code + local scale，表级共享 reconstruction program；用 Gaussian trellis、norm restoration、可独立解码的 row record 实例化。2-bit code 相对 2-bit round-to-nearest 降低 output KL 41–63%；在三类已训练 n-gram memory 上，共享 trellis 优于 fitted codebook 与 low-rank residual；DeepSeek 表从 203 GB 降到 51 GB，为更大表或 GPU 常驻留出空间。
- **与 DeepSeek 演进的关系**：推理系统
- **框架侧价值点**：量化 / KV
- **DeepSeek 栈组件**：Engram
- **迁移成本：高**。需要自定义解压 kernel，且解压必须融进 Engram gate 才能摊薄开销；Ascend 可先做离线量化评估，再决定是否把 2-bit 解压写进 TileKernels/AscendC。

#### P43. [Scaling Laws for LLM Memory Sparsity](https://arxiv.org/abs/2611.37471)

- **来源 / 日期**：论文（预印本） · 2026-11-27
- **摘要**：用 421 个训练端点、44 种配置（dense Transformer、PKM、token-indexed memory STEM、MoE；总容量至 21.9B，训练至 128B tokens）拟合 PKM scaling law。结论：容量相对 compute 充裕时 PKM 最优，中间区间 MoE，compute 相对容量充裕时 dense；固定 compute 增容量→更高稀疏度，固定容量增 compute→更多 active params；硬件校准路径上 PKM 可比 MoE 维持更高最优稀疏度、更多训练 token、更低每 token FLOPs；mobile 推理 roofline 估计 7.6× token throughput。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 调度
- **DeepSeek 栈组件**：Engram（同族 memory sparsity）
- **迁移成本：不适用**。这是模型设计层的定量依据，不直接改引擎；但它回答“下一代该把多少参数给 Engram/记忆表、多少给 MoE”，可作为 V4.1-Pro/V5 容量规划的输入。

#### P44. [The COUNT: Counting N-grams Unlocks Scaling on Host Memory and Training-Free Adaptation](https://arxiv.org/abs/2610.20456)

- **来源 / 日期**：论文（预印本） · 2026-10-14
- **摘要**：不增加 learned params，把预计算 n-gram counts 放 host；用 corpus frequency 加权 LM 自己对 next-token 的 unembedding。固定 compute 下作为额外 input embedding 预训练 1B LM，验证 loss 改善相当于多 57% compute；GPU 显存受限时，用 COUNT 让 backbone 填满 GPU 优于把显存分给 learned n-gram embedding；推理时可换 domain-specific count table，实现 training-free adaptation。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 调度 / 服务化
- **DeepSeek 栈组件**：Engram（替代/补充）
- **迁移成本：中**。这是“零参数 host 表”的极端路线，直接挑战 Engram 的 learned table；引擎需支持 host count table 的换入换出、unembedding 加权与 per-domain 表切换。

#### P45. [How Does mHC Use Its Residual Streams? Selective Routing and Near-Identity Mixing](https://arxiv.org/abs/2609.05309)

- **来源 / 日期**：论文（预印本） · 2026-09-04
- **摘要**：分析 DeepSeek-V4-Flash 的四流 mHC：典型 attention/FFN site 有效使用约 2 条流，主导流随层变化，表示方向仍可区分；residual mixing 主要发生在 early layers，22–42 层基本各流独立前传。把 late mixers 换成 identity 仅 +1.9% C4 perplexity、六任务平均分不变；early mixers 换 identity +41% perplexity；每个 site 保留 top-3 routing weights 最多 +2.7% perplexity、平均分变化 ≤0.4。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：算子 / 调度
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。为推理侧“少算 late mixing / 稀疏化 routing”提供直接依据；vLLM 的 Mega-mHC 可做 per-layer mixer 配置，Ascend 可先离线验证 late-layer identity 的精度，再决定是否跳过 Sinkhorn。

#### P46. [mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations](https://arxiv.org/abs/2601.05732)

- **来源 / 日期**：论文（预印本） · 2026-01-09
- **摘要**：指出 mHC 的两个问题：有限 Sinkhorn 迭代不保证精确双随机，误差随深度累积；高效 SK 需要专用 CUDA kernel，工程门槛高、可移植性差。基于 Birkhoff–von Neumann 定理，用 permutation matrices 的凸组合显式构造双随机矩阵，保证精确约束，且只用 native matrix ops。性能匹配或超过 mHC，训练吞吐更高，消除 HC/mHC 的残差不稳定。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。可避开 20 次 Sinkhorn 与专用 kernel，但 permutation 组合的复杂度随 n! 增长（KromHC 的对照口径），需要 KromHC/TBP 等结构化变体控制；Ascend 上 native 矩阵算子比专用 Sinkhorn kernel 更易移植。

#### P47. [Accelerating Birkhoff Projection for Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2606.07574)

- **来源 / 日期**：论文（预印本） · 2026-05-26
- **摘要**：针对实际最重要的 4×4 Birkhoff 投影：用 dual formulation 把问题降为 3 维无约束凸问题，Newton 法快速收敛；backward 用 implicit differentiation 替代 unrolled differentiation，无需存中间状态；warp-level CUDA kernel 只用寄存器原语，避免 global/shared memory I/O。大 batch 端到端（含 backward）>20×，marginal error 小几个数量级。
- **与 DeepSeek 演进的关系**：训练 / 推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。主要针对训练 backward；推理侧 Sinkhorn 前向也可借鉴 Newton/dual solver，但 V4.1 已用 Single-Pass + Mega-mHC，收益取决于下一代是否仍需精确投影。

#### P48. [cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction](https://arxiv.org/abs/2611.27193)

- **来源 / 日期**：论文（预印本） · 2026-11-20
- **摘要**：指出 Birkhoff polytope 内的 mixing trade-off：过弱 mixing 让流退化为独立流，过强 mixing 让流趋同。提出 geometric contraction，把 polytope 向内部收缩；浅层适度 contraction 防止 over-mixing，无新参数化；dense/MoE 多尺度验证。为 cmHC 开发 Ascend NPU fused operators，hyper-connection 执行延迟最多降低 44.8%。
- **与 DeepSeek 演进的关系**：架构 / 训练 / 推理系统
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：低–中**。Ascend 专用 fused op 已给出，框架侧可直接对照 vLLM-Ascend 的 HcPostPreNorm / CANN `mhc_pre_sinkhorn`、`mhc_post`；但模型侧要采用 cmHC 才能受益，且需确认 44.8% 是在什么模型/精度/批量下测得。

#### P49. [TPHC: Improving Hyper-Connections with Tensor-Parallel Grouped Updates](https://arxiv.org/abs/2611.23026)

- **来源 / 日期**：论文（预印本） · 2026-11-17
- **摘要**：mHC 超过 4 流收益小，部分因为每个 sublayer 把所有流写成同一输出。TPHC 把 TP shard 与 HC stream 结合：每个 TP shard 路由不同的 residual mixture，写回时保持各 shard 输出独立，使每个 stream 收到不同 mixture；不增加 attention/FFN 参数或 FLOPs。8B/4 流训练时间仅比 mHC 多 9%，4→16 流仅多 19%；1.1B/100B tokens 上 validation loss −0.7–1.0%，六个常识 benchmark 平均 +0.3–0.7 pp（N=4/8/16）。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子 / 通信
- **DeepSeek 栈组件**：mHC
- **迁移成本：中–高**。TP 布局与 stream sharding 会改变 all-reduce/collective 边界，vLLM/Ascend 需支持 per-TP-shard residual mixture；与 Ascend 当前原生 FlashMLA 的 TP=PP=PCP=DCP=1 scope 冲突，落地难度更高。

#### P50. [On the Design of Hyper-Connections: Simplification, Stability, and Scalability (SimpleHC)](https://arxiv.org/abs/2611.05984)

- **来源 / 日期**：论文（预印本） · 2026-11-04
- **摘要**：系统拆解 HC：learned read/write gating without mixing 与 unconstrained mixing with fixed gates 两组即可达到 mHC 水平；重复访问 expanded residual state 是训练开销主因。SimpleHC 去掉 residual mixing，用 additive structure + shared gate inputs + shared memory access；layer-specific gates 共享 group-entry state，支持 batched reads/deferred writes；最大测试规模仅比 vanilla residual 多 2.4% 训练时间，15B→30B MoE 上与 mHC 可比。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。若下一代采用 SimpleHC，Mega-mHC 的 Sinkhorn 路径可大幅简化；Ascend 可先做“无 mixing”变体的 kernel 预研，但要等模型侧确认。

#### P51. [xHC: Expanded Hyper-Connections](https://arxiv.org/abs/2607.14530)

- **来源 / 日期**：论文（预印本） · 2026-07-16
- **摘要**：mHC 在 N>4 时收益递减且训练成本立方增长。xHC 用 temporal feature augmentation 增强 write-back，并只更新 k=4 of N=16 streams（保留对全 residual state 的 dense access）；18B MoE 平均下游 +4.0 over mHC；xHC-Flash 把每 sublayer memory traffic 从 73.5C 降到 40C，接近 mHC N=4 的 34C；scaling law 显示 vanilla/mHC 需 1.50×/1.19× compute 才能达到 xHC 同 loss。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：KV / 算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：高**。N=16 的 residual state 会放大 HBM/通信压力；但 xHC-Flash 的“只更新 4 流”对推理 kernel 是重要简化信号，可能比“继续加流”更适合服务端。

#### P52. [oHC: Orthogonal Hyper-Connections on SO(4) via Quaternions](https://arxiv.org/abs/2609.02672)

- **来源 / 日期**：论文（预印本） · 2026-09-02
- **摘要**：mHC 的双随机约束只保证不放大，不能阻止流间差异收缩。oHC 把 residual matrix 限制在 SO(n)：四流时用一对单位四元数闭式参数化，零额外参数，用固定符号加法替代迭代投影，构造快于 mHC；在多个下游任务上超过 single-stream、mHC、iHC。
- **与 DeepSeek 演进的关系**：架构 / 训练
- **框架侧价值点**：算子
- **DeepSeek 栈组件**：mHC
- **迁移成本：中**。四元数闭式构造对 kernel 友好，可能成为 mHC 的低成本替代；但需要重训，且 Ascend 需四元数/正交化算子。

#### P53. [LooM: Loop-Invariant Memory for Causal Encoder-Decoder Language Models](https://arxiv.org/abs/2611.06835)

- **来源 / 日期**：论文（预印本） · 2026-11-04
- **摘要**：CED 中只循环 decoder 第一层之后的层；这些层读一份每 token 只写一次的 global memory，且每个 token 的 KV 只在首次访问时发布，因此 cache 不随 loop count 增长；各层独立循环，支持每 token 3–21 层执行预算；一个在随机预算上训练的模型覆盖所有预算，无需 router；同 cache 大小下优于 single-pass baseline。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 调度
- **DeepSeek 栈组件**：无（CED）
- **迁移成本：高**。直接改变 CED 的 KV 语义（loop-invariant、first-visit publish）与部署时 depth budget；vLLM/Ascend 目前没有对应抽象，但这是下一代 CED 最值得预研的方向之一。

#### P54. [HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing](https://arxiv.org/abs/2609.26368)

- **来源 / 日期**：论文（预印本） · 2026-09-22
- **摘要**：外层 KV Bridging 用 YOCO-style self-decoder/cross-decoder，但只桥接 full-attention 层；self-decoder 用 hybrid SWA，cross-decoder 用 hybrid sparse attention；cross-decoder full-attention 层的 KV 由 self-decoder full-attention 层 hidden state 生成。内层保留 HySparse 的 KV Reuse，把 block-level 稀疏改为 token-level，并把 recent window 强制塞进 sparse selection。80B-A3B MoE 上长上下文检索/多轮 agentic 优于 HySparse/Hybrid SWA；prefill 可在 self-decoder 后退出，跳过所有 cross-decoder 层。
- **与 DeepSeek 演进的关系**：架构 / 推理系统
- **框架侧价值点**：KV / 算子 / 调度
- **DeepSeek 栈组件**：无（HySparse / CED）
- **迁移成本：高**。与 V4.1 CED + CSA2 同构但更激进；prefill early-exit 与 KV bridging 对引擎的层调度/缓存语义是结构性变化。

### N4. 被引文献与参考文献链路

#### N4.1 Engram 论文的模型演进参考文献

| 文献 | 出处 | 与 Engram 的关系 | 雷达状态 |
|---|---|---|---|
| [Hyper-Connections](https://arxiv.org/abs/2409.19606) | Zhu et al. · 2024 | mHC 的前身；Engram 用多分支 mHC 融合检索结果 | A13 已收 |
| **Memory Layers at Scale** | Berges et al. · ICML 2025 | 大规模 lookup memory 的直接前身；Engram 把 memory layer 做成可 offload 的 n-gram 表 | 新增 |
| **Large Memory Layers with Product Keys** | Lample et al. · NeurIPS 2019 | product-key memory 的源头；Engram 的哈希分桶可视为其工程化变体 | 新增 |
| **Over-tokenized Transformer** | Huang et al. · ICML 2025 | 用 n-gram 扩展词表/容量；Engram 把这条线做成 conditional memory | 新增 |
| **Ultra-Sparse Memory Network** | Huang et al. · ICLR 2025 | 超稀疏 memory network；Engram 的“memory 作为第二稀疏轴”同源 | 新增 |
| [UltraMemV2](https://arxiv.org/abs/2508.18756) | Huang et al. · 2025 | memory network 扩到 120B；Engram 的规模化对照 | 新增 |
| [Mixture of a Million Experts](https://arxiv.org/abs/2407.04153) | He · 2024 | 极端稀疏容量路线；Engram 用“表”而非“专家”实现 O(1) 检索 | 新增 |
| [TileLang](https://arxiv.org/abs/2504.17577) | Wang et al. · 2025 | mHC 融合 kernel 的 DSL；V4.1 的 Mega-mHC/TileKernels 基础 | 新增（TileKernels 在 O15） |
| **Zero Bubble Pipeline Parallelism** | Qi et al. · ICLR 2024 | mHC 论文的训练/重计算与 pipeline 重叠参考 | 新增 |

#### N4.2 mHC 论文的架构谱系参考文献

| 文献 | 与 mHC 的关系 | 雷达状态 |
|---|---|---|
| [Hyper-Connections](https://arxiv.org/abs/2409.19606) | 直接前身：n 路 residual + 可学习混合矩阵 | A13 已收 |
| **Residual Matrix Transformers**（Mak & Flanigan 2025） | 把 residual stream 做成矩阵、跨层混合 | 新增 |
| **DenseFormer**（Pagliardini et al. 2024） | depth-weighted averaging，跨层信息流 | 新增 |
| **Muddformer**（Xiao et al. 2025） | multiway dynamic dense connections | 新增 |
| **DeepCrossAttention**（Heddes et al. 2025） | 用跨层 attention 增强 residual | 新增 |
| **LAurel**（Menghani et al. 2025） | learned augmented residual layer | 新增 |
| **ResiDual**（Xie et al. 2023） | 双 residual 连接，缓解 Pre/Post-Norm 冲突 | 新增 |

#### N4.3 引用 Engram / mHC 的新论文（OpenAlex 快照）

OpenAlex citations 端点在 2026-12-11 记录 Engram 被引 177 次、mHC 被引 213 次（搜索页分别为 177/215，存在索引差）。引用数包含大量非 infra、非 DeepSeek 的工作，不能作为质量信号；下面只列与本专题直接相关的引用簇。

| 引用簇 | 代表工作 | 与本专题的关系 |
|---|---|---|
| Engram 扩容/分层 | [Many Sites, Rich Gates](https://arxiv.org/abs/2612.13575)、[Chorus](https://arxiv.org/abs/2611.23386) | 把 Engram 从 2 层扩到多层/全网络；P20 已收 |
| Engram 容量规划 | [Scaling Laws for LLM Memory Sparsity](https://arxiv.org/abs/2611.37471) | PKM/MoE/dense 的容量-计算分区；P43 |
| Engram 替代路线 | [The COUNT](https://arxiv.org/abs/2610.20456)、[MoME](https://arxiv.org/abs/2609.15126) | 零参数 host counts / context-aware mixture lookup |
| Engram 表压缩 | [N-Gram Memories at Two Bits](https://arxiv.org/abs/2610.21810)、[OPTIC](https://arxiv.org/abs/2610.31309) | 2-bit CP / 跨层 latent VQ；P42 |
| Engram 后训练/编辑 | [EngramEdit](https://arxiv.org/abs/2610.10533)、[Augmenting Pretrained LMs with N-gram Embeddings](https://arxiv.org/abs/2611.20415) | 知识编辑 / 增量训练加表 |
| CED + memory | [LooM](https://arxiv.org/abs/2611.06835)、[HySparse2](https://arxiv.org/abs/2609.26368) | 循环 CED 的 KV 语义 / 两级 KV bridging；P53/P54 |
| mHC 简化 | [mHC-lite](https://arxiv.org/abs/2601.05732)、[SimpleHC](https://arxiv.org/abs/2611.05984)、[oHC](https://arxiv.org/abs/2609.02672) | 免 SK / 去 mixing / 正交构造；P46/P50/P52 |
| mHC 结构化 | [KromHC](https://arxiv.org/abs/2601.21579)、[TBP-mHC](https://arxiv.org/abs/2605.21724)、[go-mHC](https://arxiv.org/abs/2604.02309)、[TEMPER](https://arxiv.org/abs/2608.07851) | Kronecker/transportation/orthostochastic/tensor-network 参数化 |
| mHC 系统化 | [cmHC](https://arxiv.org/abs/2611.27193)、[TPHC](https://arxiv.org/abs/2611.23026) | Ascend 融合算子 / TP shard 绑定；P48/P49 |
| mHC 分析 | [How Does mHC Use Its Residual Streams?](https://arxiv.org/abs/2609.05309)、[Ablate and Rescue](https://arxiv.org/abs/2603.14833)、[Stream Collapse](https://arxiv.org/abs/2606.03483) | 四流实测 / 因果消融 / 流坍塌 |

### N5. 工程增量表（N3 卡片之外的 PR）

#### N5.1 vLLM / DeepGEMM / TileKernels（NVIDIA）

| PR / Issue | 内容与公开数字 | 价值 / 迁移 |
|---|---|---|
| [vLLM #66652](https://github.com/vllm-project/vllm/pull/66652)（merged 2026-11-10） | CuTe DSL mHC boundary，覆盖 decode ≤336 tokens；V4.1 decode 每 step 约 80 次 Mega mHC launch，DeepGEMM `sm100_mega_mhc_impl` 单次 13–19 µs；新 kernel 用 16-CTA cluster 交换 partial mix | 算子；vLLM 低 / Ascend 中（Ascend 无 CuTe DSL，需 AscendC 等价物） |
| [vLLM #64892](https://github.com/vllm-project/vllm/pull/64892)（open 2026-10-31） | SM90 上把 mHC 系数重叠到 fused all-reduce 后面；H200 TP4、DSpark k=5 时 ITL 中位数 −4–5%（C1–16），C32 持平 | 算子/调度；vLLM 低 / Ascend 中 |
| [vLLM #64144](https://github.com/vllm-project/vllm/pull/64144)（open 2026-10-27） | 无 NVLink multicast 时的 unicast fused all-reduce + mHC 路径；TP4 GB300、DSpark/Tetris prompt 单请求 1,159 tok/s | 通信/算子；对 Ascend 的 HCCL 无 multicast 场景有参考价值 |
| [vLLM #70595](https://github.com/vllm-project/vllm/pull/70595)（open 2026-11-29） | Hopper TP8+EP 下把长 prefill 的 mHC residual rows 切到 8 个 rank，再 gather normalized inputs；需 ≥4,096 scheduled rows | 算子/通信；vLLM 预研 / Ascend 中–高 |
| [vLLM #70006](https://github.com/vllm-project/vllm/pull/70006)（open 2026-11-25） | 把 fused mHC kernel 的 NVFP4 输出直接交给 NVFP4 MoE，去掉每层一次重复量化；R200 上 1.04–1.25× kernel | 算子/量化；vLLM 低 / Ascend 中 |
| [DeepGEMM #521](https://github.com/deepseek-ai/DeepGEMM/pull/521)（open 2026-11-25） | 为 SM90 增加 Mega mHC（TF32 WGMMA）；H200、H=5120、HC=4、20 次 Sinkhorn，4,096 tokens 205.3→147.3 µs（1.394×，−28.3%），32 tokens 17.6→12.6 µs | 算子；vLLM/DeepGEMM 低 / Ascend 中 |
| [DeepGEMM #535](https://github.com/deepseek-ai/DeepGEMM/pull/535)（open 2026-11-30） | 给被 CUDA graph 捕获的 Mega mHC 调用分配私有 split barrier，修复同一 stream 捕获、不同 stream 并发 replay 时的 hang（#503） | 算子/调度；对 graph replay 语义是硬约束 |
| [DeepGEMM #502](https://github.com/deepseek-ai/DeepGEMM/pull/502)（open 2026-11-11） | 限制 SM100 Mega mHC 的 Post atom loop unrolling；16,384 tokens 时 Nsight 显示 27.34% 样本停在 Post 的 `No Instructions` | 算子；kernel 微调 |
| [TileKernels #18](https://github.com/deepseek-ai/TileKernels/pull/18)（closed，2026-06-02 创建） | SM90 手写 CUDA MHC 推理 kernel：`mhc_expand`/`mhc_pre_fused`/`mhc_post`/`mhc_head`，bfloat16/f32 混合 | 算子；Ascend 可对照其融合边界 |
| [TileKernels #37](https://github.com/deepseek-ai/TileKernels/pull/37)（closed，2026-10-01 创建） | 把 Engram Sinkhorn `step_reduce` 压进 SM120 的 shared-memory 预算 | 算子；小显存 GPU 的 Engram 训练/推理 |
| [TileKernels #53](https://github.com/deepseek-ai/TileKernels/pull/53)（open 2026-12-01） | 为 Engram `fused_weight` 增加 PTO `T.Parallel` 实现，保持 ABI/数值语义 | 算子；Ascend TileKernels 路线 |
| [vLLM #62208](https://github.com/vllm-project/vllm/pull/62208)（merged 2026-10-19） | PP 非初始 stage 从 Engram 层开始时，stage-entry 分支绕过 Engram；修复 layer 14、`VLLM_PP_LAYER_PARTITION=14,26` 的静默跳过 | 模型/调度；PP 部署必查 |
| [vLLM #60938](https://github.com/vllm-project/vllm/pull/60938)（closed，未合并） | 原型：把 Engram gate/residual update 与后一个 delayed mHC input collapse + RMSNorm 融合；受 SGLang #43065 启发；GPU 正确性/性能/模型验证未完成 | 预研；不建议排期 |

#### N5.2 vLLM-Ascend（Ascend）

| PR | 内容与公开数字 | 价值 / 迁移 |
|---|---|---|
| [#23403](https://github.com/vllm-project/vllm-ascend/pull/23403)（open 2026-11-26） | `HcPostPreNorm` 单 AscendC 算子融合 mHC Post + mHC Pre + RMSNorm，跨 Attention→FFN、FFN→下一层 Attention 两个边界；中间 pre-mixed activation 留 workspace | 算子；A2/A3 低–中 |
| [#25191](https://github.com/vllm-project/vllm-ascend/pull/25191)（open 2026-12-08） | 把 attention output TP AllReduce 与 mHC 重叠：两个异步 row-slice reduction，第一 slice 的 HcPost/HcPre 与第二 slice reduction 并行；受 vLLM #71239 启发 | 通信/算子；910B 大 prefill |
| [#24334](https://github.com/vllm-project/vllm-ascend/pull/24334)（open 2026-12-02） | `hc_attention_boundary`：把 `npu_hc_post` + `npu_hc_pre_v3` + RMSNorm 三次 launch 合成一个 Triton kernel，FP32 collapse accumulator 留片上 | 算子；40 层 × 每层边界，收益直接 |
| [#22142](https://github.com/vllm-project/vllm-ascend/pull/22142)（open 2026-11-17） | 拆分 `HcPreV3`：新增 `HcPreCoefficients` 只算 pre/post/comb 系数，系数计算与 Attention/MoE 重叠 | 算子/调度；系数不在关键路径 |
| [#24409](https://github.com/vllm-project/vllm-ascend/pull/24409)（open 2026-12-03） | 用 CANN `mhc_pre_sinkhorn`/`mhc_post` 替换自定义 `hc_pre`/`hc_post`；V4/V4.1/GLM5Next 直接调用；−10645 行 | 算子；长期维护性最好，需核对 CANN 版本 |
| [#23117](https://github.com/vllm-project/vllm-ascend/pull/23117)（merged 2026-12-07） | MemFabric worker-contributed Engram pool：A2 native `entry_gather` + AICPU RDMA；A5 AICPU URMA；A3 mapped pool 融合读表与反量化 | KV/通信；统一 `engram_config` 入口 |
| [#24914](https://github.com/vllm-project/vllm-ascend/pull/24914)（merged 2026-12-08） | Breakable PIECEWISE 下 Engram 辅助流跨 graph 边界导致 `EE1016`/`EE1017`；把 producer/mask/event wait/stream join 放回 eager step，consumer 需要前再 join | 调度/图；MRV2 + PIECEWISE 必查 |
| [#25211](https://github.com/vllm-project/vllm-ascend/pull/25211)（open 2026-12-08） | A2 上为 shared-block QuaRot checkpoint 启用 chunked Triton rotated Engram gate；FP32 inverse rotation 单独 MatMul | 算子；A2 热路径 |
| [#24483](https://github.com/vllm-project/vllm-ascend/pull/24483)（open 2026-12-03） | TP×EDP 不能整除 hash columns 时，用 DeepEP 做分布式 HBM 行存储与远程取行；含 sliced-checkpoint load 与 cross-DP 校验 | KV/通信；与 #24606 互补 |
| [#21246](https://github.com/vllm-project/vllm-ascend/pull/21246)（merged 2026-12-05） | 把一份不可变 Engram 表按 static owner 分到 A2/A3/A5；各实例保留自己的 TP layout/request state；降低单 host 容量，不降低总表字节 | KV/服务化；多实例部署 |

### N6. 信息缺口与未证实条目

- **没有新的 DeepSeek-AI 官方论文**：arXiv `au:"DeepSeek-AI"` 截至 2026-12-11 最新仍是 V4.1-Flash（[2609.19969](https://arxiv.org/abs/2609.19969)，2026-09-17）；此后只有 vLLM / vLLM-Ascend 工程更新与第三方论文，没有 V4.1-Pro / V5 技术报告；截至检索时也未发现 DeepSeek 团队成员在 2026-10 之后发表的 mHC/Engram/DSpark 直接续作。
- **DeepSeek-V4.1-Flash-1125：未证实；公开渠道无痕迹**。Hugging Face 无该 repo，DeepSeek changelog 无该条目，API 无该 model ID；唯一来源是 OrcaRouter 的预测博客。当前最新快照仍是 **V4.1-Flash-1017**（HF `lastModified` 2026-10-16；DeepSeek news 2026-10-17）。
- **V4.1-Pro：未发布**。2026-09-10 公告提到“until V4.1-Pro launches”，但截至 2026-12-11 没有模型卡、权重、定价或 API ID。媒体称 2026-12 发布，均非官方。
- **V4.2 / V5：据媒体报道，DeepSeek 方面否认“即将发布”**。2026-12-06/07 Command Code 的“V5 or V4.2” teaser 被 DeepSeek DSH 负责人崔添翼称为 fake news（媒体报道，未见官方公告）；`deepseek-v5`/`deepseek-v5-open`/`deepseek-v5-next` 只是 Harness 测试代码里的占位符（2026-09-24 commit），不是可调用模型。V5“8T 参数、Engram 移除/替换、10M 上下文、Ascend 950DT 预训练”的说法来自粉丝路线图与供应链媒体，**未证实**。
- **Engram 的 ACL 2026 信息**：V4.1 报告参考文献写 ACL 2026（pp. 4968–4990），但 arXiv v1 仍是 2026-01-12 预印本；未独立核对 ACL 论文集/DOI。引用时建议同时标注 arXiv 与“官方报告引用”。
- **Ascend 生态旁证（非 DeepSeek）**：Xing4 报告（[2611.22115](https://arxiv.org/abs/2611.22115)）在 8,192×Ascend 910C 上预训练 285B 模型，并在架构章节引用 mHC；这证明 Ascend 训练/架构协同在推进，但**不能**作为“DeepSeek V5 用 Ascend 训练”的证据。
- **Single-Pass mHC / Mega-mHC 的完整源码**：V4.1 报告给了 `(3n+2)d`/`(2n+2)d` 读写口径与 fused 边界，DeepGEMM/TileKernels 有部分 kernel PR，但“V4.1 生产版 Mega-mHC”的完整实现、所有精度模式与 Ascend 等价物**未公开对齐**。
- **Ascend 等价物**：v0.34 有 hyper-connection kernel 优化、HcPostPreNorm、CANN `mhc_pre_sinkhorn`/`mhc_post`，但是否与 Mega-mHC 的融合边界、数值路径、graph replay 语义完全等价，公开资料不足；cmHC 的 44.8% 也需确认测试条件。
- **vLLM Engram peer group 限制**：官方文档明确要求 TP=1、PP=1；这与 Wide-EP / PP 的生产部署存在冲突。Ascend 的 `shared_engram` 是否受同样限制、能否在 PCP/DCP 下工作，需要逐项验证。
- **vLLM-Ascend 版本碎片**：v0.34.0rc1（2026-12-03）是 RC；v0.30.0.post2（2026-12-08）是旧线补丁；#24606（2026-12-10）只在 main。三者不是同一基线，落地前必须锁定 commit/tag。
- **OpenAlex 引用数**：Engram 177 / mHC 213 是 2026-12-11 快照，包含大量非 infra、非 DeepSeek 引用，不能当作质量或采用率指标；本节的引用簇是人工筛选后的结果。
- **预印本质量**：P38–P54 绝大多数未同行评审；数字来自作者自报，未独立复现。尤其是 cmHC 的 Ascend 44.8%、TPHC 的训练时间、xHC 的下游增益，需在目标模型/硬件上复测。

### N7. 对下一代模型与框架的启示

**三条架构趋势**

1. **Engram 正在从“一个模块”变成“一套内存层级”**。V4.1 只放两层，但 Many Sites/Chorus 已经把它铺到多层；COUNT 用 host n-gram counts 做到零参数；MoME 把单行查找变成 context-aware mixture；Two Bits/OPTIC 把表压到 2-bit/100×；Memory Grafting 用现成模型离线造表。下一代的竞争点不是“有没有 Engram”，而是“表放哪、怎么压、怎么在 token 级 deadline 内取到”。
2. **mHC 正在“简化 + 结构化”两条腿走路**。Single-Pass 已经把系数前移一个 block；SimpleHC 直接去掉 residual mixing；mHC-lite/oHC 用精确参数化替代 20 次 Sinkhorn；TPHC 把 stream 绑定到 TP shard；xHC 只更新 4/16 流。对引擎的含义是：不要把 n=4、20 次 Sinkhorn、四流全混合写死；下一代可能是 n=2/4/16、0 次 Sinkhorn、late-layer identity。
3. **CED 的下一站是“循环深度 + KV bridging”**。LooM 让 decoder 层循环、KV 只在首次访问发布，cache 不随 loop count 增长；HySparse2 只桥接 full-attention 层，prefill 在 self-decoder 后退出。两者都在回答同一个问题：CED 的 20+20 层不必是固定深度，decode 的 KV 也不必按层全存。

**对 vLLM（NVIDIA）的排期建议**

- **P0（已具备，核对合并状态）**：Engram `peer_group` 池（#67539/#68685，v0.35.0）；mHC boundary CuTe DSL（#66652，merged）；Engram PP stage-entry 修复（#62208，merged）；Mega-mHC SM90（DeepGEMM #521，open，可先 cherry-pick）。
- **P1（直接可排期，PR 尚未合并）**：DP-shared CPU 表（#70177）；async prefetch（#70039）；mHC 系数重叠（#64892）；unicast fused all-reduce + mHC（#64144）；Engram 表 2-bit/CP 解压 kernel（P42）；per-layer prefetch deadline（P18 的工程化）；mHC late-layer identity / top-3 routing 的精度-性能开关（P45）；SimpleHC/oHC 的 kernel 预研（P50/P52）。
- **P2（预研）**：Engram 多层扩展（P20/P40）；COUNT 式 host count table（P44）；LooM/HySparse2 的 loop/early-exit 抽象（P53/P54）；cmHC/TPHC 的 Ascend 对照。

**对 vLLM-Ascend 的排期建议**

- **P0（已合入/主线开发中）**：shared_engram + memfabric（#23117/#21246，merged）；cross-DP HBM Engram（#24606，merged）；Breakable PIECEWISE Engram 辅助流（#24914，merged）；SSD offload（#23566，open）；HcPostPreNorm（#23403，open）；CANN `mhc_pre_sinkhorn`/`mhc_post`（#24409，open）。
- **P1（低成本高收益）**：A2 rotated Engram gate（#25211）；high-EDP DeepEP 行分片（#24483）；mHC attention boundary 融合（#24334）；mHC 系数重叠（#22142）；TP AllReduce 与 mHC 重叠（#25191）；URMA 共享数据面 RFC（#24722）先做原型。
- **P2（缺口/预研）**：202.8 GB 单 owner 表的启动/lease 语义；2-bit/CP 表解压的 AscendC 实现；LooM 的 first-visit KV publish；HySparse2 的 prefill early-exit；用 CANN Bench 2（[2612.04382](https://arxiv.org/abs/2612.04382)）的 sparse attention/low-precision/stateful fused 算子做回归基准。

**下一步追踪**

- **官方**：DeepSeek-V4.1-Pro / V4.2 / V5 的模型卡与 API changelog；DeepSeek Harness 的 `deepseek-v5*` 占位符是否转正；DeepSeek-ai/Engram、DeepGEMM、TileKernels、FlashMLA 的 mHC/Engram PR。
- **vLLM**：#57448（V4.1 tracking）、#69789（Engram 性能跟踪）、#67539/#68685/#70039/#70177、#66652/#64892/#64144/#70595。
- **vLLM-Ascend**：RFC #24571（V4.1 roadmap）、#24606/#24722/#23566/#24483、mHC #23403/#25191/#24334/#22142/#24409。
- **论文**：cmHC、TPHC、SimpleHC、xHC、oHC、LooM、HySparse2、Scaling Laws for LLM Memory Sparsity、COUNT、Two Bits；以及 ICML/NeurIPS/ACL 2027 的 Engram/mHC 后续。
