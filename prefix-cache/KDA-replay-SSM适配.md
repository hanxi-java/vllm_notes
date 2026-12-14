# KDA RecoverSSM request partition / commit 总体流程

> 代码基线：vLLM-Ascend `e5d54295a33907f95baff8fb6f822d5b8df071be`，上游 vLLM `af025e8c1ae311ce2b0f7abf505c752192cb9c44`。
>
> 图中“上游生命周期”表示 vLLM 的 `KimiK3KDAMetadataBuilder`、`RecoverSSMState` 和 MRV2 postprocess 流程；“Ascend 适配”表示 GLM5Next 的 NPU graph padding、Ascend 卷积 metadata、NPU verify kernel 和 NPU commit context。

## 目录

- [KDA RecoverSSM request partition / commit 总体流程](#kda-recoverssm-request-partition--commit-总体流程)
  - [图中最关键的三个映射](#图中最关键的三个映射)
  - [一次混合 batch 的映射示例](#一次混合-batch-的映射示例)
  - [上游复用与 Ascend 适配边界](#上游复用与-ascend-适配边界)
  - [关键源码位置](#关键源码位置)
- [问题：g、β 以及 a、dt_bias、A_log 是如何产生的，Qwen 与 Kimi 是否相同](#问题gβ-以及-a-dt_biasa_log-是如何产生的qwen-与-kimi-是否相同)
  - [结论与概念澄清](#结论与概念澄清)
  - [Qwen GDN：三个量的来源](#qwen-gdn三个量的来源)
  - [Qwen 中 g 与 β 的具体计算和消费过程](#qwen-中-g-与-β-的具体计算和消费过程)
  - [Qwen 数值例子](#qwen-数值例子)
  - [vLLM 上游与 vLLM-Ascend 的 Qwen 实现差异](#vllm-上游与-vllm-ascend-的-qwen-实现差异)
  - [Kimi-K3 KDA：三个量的来源](#kimi-k3-kda三个量的来源)
  - [Kimi 的 gate 公式与 β](#kimi-的-gate-公式与-β)
  - [Qwen、Kimi 与 GLM KDA 的统一对比](#qwenkimi-与-glm-kda-的统一对比)
  - [Ascend 是否改变了 Kimi 参数的来源](#ascend-是否改变了-kimi-参数的来源)
- [问题：Attention Backend、Metadata Builder 与 AttentionGroup 之间是什么关系](#问题attention-backendmetadata-builder-与-attentiongroup-之间是什么关系)
  - [一句话概括](#一句话概括)
  - [三者分别解决什么问题](#三者分别解决什么问题)
  - [Attention Backend：后端策略入口](#attention-backend后端策略入口)
  - [Metadata Builder：有状态的 metadata 工厂](#metadata-builder有状态的-metadata-工厂)
  - [AttentionGroup：把层、backend、cache spec 和 builder 绑在一起](#attentiongroup把层backendcache-spec-和-builder-绑在一起)
  - [三者的对象关系和数量关系](#三者的对象关系和数量关系)
  - [AttentionGroup 的创建与 builder 实例化过程](#attentiongroup-的创建与-builder-实例化过程)
  - [运行时由谁调用 builder](#运行时由谁调用-builder)
  - [Kimi-K3 示例](#kimi-k3-示例)
  - [GLM5-Next 普通路径与 RecoverSSM 示例](#glm5-next-普通路径与-recoverssm-示例)
  - [为什么不让模型层直接创建 builder](#为什么不让模型层直接创建-builder)
  - [Backend 与 Attention Impl 的区别](#backend-与-attention-impl-的区别)
  - [最终关系总结](#最终关系总结)
- [问题：为什么 GLM RecoverSSM 只允许 MooncakeConnectorV2 和 MooncakePullConnector](#问题为什么-glm-recoverssm-只允许-mooncakeconnectorv2-和-mooncakepullconnector)
  - [先给结论](#先给结论)
  - [两个名称实际上指向同一套 Pull 实现](#两个名称实际上指向同一套-pull-实现)
  - [RecoverSSM 需要传输的不是普通 KV cache](#recoverssm-需要传输的不是普通-kv-cache)
  - [为什么 RecoverSSM 只分配一个 state page](#为什么-recoverssm-只分配一个-state-page)
  - [Mooncake V2 如何描述并传输四类 state tensor](#mooncake-v2-如何描述并传输四类-state-tensor)
  - [P/D 分离下最后一个 prompt token 为什么要留给 Decode 端](#pd-分离下最后一个-prompt-token-为什么要留给-decode-端)
  - [为什么旧 Mooncake Connector 没有进入白名单](#为什么旧-mooncake-connector-没有进入白名单)
  - [一次完整传输的执行过程](#一次完整传输的执行过程)
  - [测试证据与结论边界](#测试证据与结论边界)
- [问题：mamba_cache_mode="align" 意味着什么](#mamba-cache-mode-align)
  - [核心结论：align 对齐的是什么](#align-核心结论)
  - [为什么递归状态必须在 block 边界对齐](#align-为什么需要对齐)
  - [align 模式的 state page 不变量](#align-state-page-不变量)
  - [Mamba state page 与普通 KV block 的区别](#align-state-page-vs-kv-block)
  - [配置如何进入 align 模式](#align-配置入口)
  - [Scheduler 如何按 block 边界切分 Prefill](#align-scheduler-切分)
  - [V2 Model Runner 如何恢复和保存 state](#align-v2-model-runner)
  - [align metadata 的两层含义](#align-metadata-两层含义)
  - [RecoverSSM 为什么还需要额外的 align metadata](#align-recoverssm-metadata)
  - [完整示例：300-token Prompt 与 2 个 speculative token](#align-完整示例)
  - [align 与 none 的区别](#align-vs-none)
  - [vLLM-Ascend 当前支持边界](#align-ascend-支持边界)
  - [总结](#align-总结)
- [问题：GPUModelRunner.prepare_attn 的过程与具体示例](#v2-prepare-attn-example)
  - [原问题](#v2-prepare-attn-question)
  - [完整回答](#v2-prepare-attn-answer)
    - [1. 先准备一个具体例子](#v2-prepare-attn-step1)
    - [2. 第一步：检查是否交给 PCP 专用路径](#v2-prepare-attn-step2)
    - [3. 第二步：按本轮 batch 顺序整理 block tables](#v2-prepare-attn-step3)
    - [4. 第三步：计算每个新 token 的 slot mapping](#v2-prepare-attn-step4)
    - [5. 如果存在 padding，会怎样？](#v2-prepare-attn-step5)
    - [6. 返回结果之后，才继续准备 attention metadata](#v2-prepare-attn-step6)
- [问题：MambaHybridModelState.preprocess_state 的过程与衔接示例](#v2-preprocess-state-example)
  - [原问题](#v2-preprocess-state-question)
  - [完整回答](#v2-preprocess-state-answer)
    - [1. 它处于什么位置？](#v2-preprocess-state-step1)
    - [2. 先说明适用条件：不是每轮都复制](#v2-preprocess-state-step2)
    - [3. 衔接上一问的例子：增加一组 recurrent-state 缓存](#v2-preprocess-state-step3)
    - [4. 第一个 kernel：保存旧位置，计算新位置](#v2-preprocess-state-step4)
    - [5. 第二个 kernel：真正复制 recurrent state](#v2-preprocess-state-step5)
    - [6. 用 B 的后续 decode，理解为什么必须先复制](#v2-preprocess-state-step6)
    - [7. src_off 和“重置接受计数为 1”有什么关系？](#v2-preprocess-state-step7)
    - [8. 两个容易忽略的细节](#v2-preprocess-state-step8)
- [问题：卷积 state、temporal/SSM state 的存储归属与 MambaHybridModelState 的对象级别](#v2-mamba-state-ownership)
  - [原问题](#v2-mamba-state-ownership-question)
  - [完整回答](#v2-mamba-state-ownership-answer)
    - [1. 真正的 state 数据在哪里？](#v2-mamba-state-ownership-step1)
    - [2. MambaHybridModelState 管理什么？](#v2-mamba-state-ownership-step2)
    - [3. 它是什么级别的对象？](#v2-mamba-state-ownership-step3)
    - [4. 衔接之前 B 的例子](#v2-mamba-state-ownership-step4)
- [问题：Kimi-K3 的 kv_cache 具体对象与结构](#kimi-k3-kv-cache-structure)
  - [原问题](#kimi-k3-kv-cache-question)
  - [完整回答](#kimi-k3-kv-cache-answer)
    - [1. 具体是哪个对象？](#kimi-k3-kv-cache-step1)
    - [2. 普通模式：两个 state Tensor](#kimi-k3-kv-cache-step2)
      - [2.1 kv_cache[0]：卷积 state](#kimi-k3-kv-cache-conv)
      - [2.2 kv_cache[1]：recurrent/SSM state](#kimi-k3-kv-cache-ssm)
    - [3. RecoverSSM 模式：增加两份记录 Tensor](#kimi-k3-kv-cache-step3)
    - [4. 这些 Tensor 是怎样绑定到对象上的？](#kimi-k3-kv-cache-step4)
    - [5. 一个具体 shape 例子](#kimi-k3-kv-cache-step5)
- [问题：MambaHybridModelState.prepare_attn 的执行过程与示例](#v2-hybrid-prepare-attn)
  - [原问题](#v2-hybrid-prepare-attn-question)
  - [完整回答](#v2-hybrid-prepare-attn-answer)
    - [1. 继续使用 B、A，但让例子符合 block 边界](#v2-hybrid-prepare-attn-step1)
    - [2. 第一步：确定 metadata 使用的 batch 大小和长度信息](#v2-hybrid-prepare-attn-step2)
    - [3. 第二步：整理 prefill/decode 身份](#v2-hybrid-prepare-attn-step3)
    - [4. 第三步：准备投机解码的两个辅助字段](#v2-hybrid-prepare-attn-step4)
    - [5. 第四步：align 模式下计算物理 state IDs](#v2-hybrid-prepare-attn-step5)
    - [6. 第五步：封装 Mamba 特有的信息](#v2-hybrid-prepare-attn-step6)
    - [7. 第六步：按 cache group、AttentionGroup 构建最终 metadata](#v2-hybrid-prepare-attn-step7)
    - [8. 第七步：如果启用 RecoverSSM，记录本轮 metadata](#v2-hybrid-prepare-attn-step8)
    - [9. 把整个例子串起来](#v2-hybrid-prepare-attn-step9)
- [问题：RecoverSSMState 的 self._step 后续有什么作用](#recoverssm-step-role)
  - [原问题](#recoverssm-step-role-question)
  - [完整回答](#recoverssm-step-role-answer)
- [问题：请求级 partition 如何得到 KimiK3KDAMetadata——实例与字段速查](#kda-partition-fields)
  - [1. 合并问题与结论](#kda-partition-fields-scope)
  - [2. 三个请求的完整例子](#kda-partition-fields-example)
  - [3. 返回对象的核心字段](#kda-partition-fields-core)
  - [4. RecoverSSM 提交字段](#kda-partition-fields-commit)
  - [5. 其他字段速查](#kda-partition-fields-extra)
  - [6. Ascend 的差异与边界情况](#kda-partition-fields-ascend)

```mermaid
flowchart TD
    %% ================================================================
    %% 入口与 builder 选择
    %% ================================================================
    A["Scheduler 生成当前 step 的混合请求 batch<br/>可能同时含 spec decode、普通 decode、prefill、graph padding"]
    B["MRV2 MambaHybridModelState 准备公共输入<br/>query_start_loc / is_prefilling / draft_counts<br/>idx_mapping / block_table / 上一步 accepted count"]
    C{"GLM5Next 且<br/>use_replayssm=True?"}
    C0["使用普通 Ascend GDN metadata builder<br/>不进入 KDA RecoverSSM"]
    C1["选择 AscendKDARecoverSSMMetadataBuilder<br/>继承上游 KimiK3KDAMetadataBuilder"]

    A --> B --> C
    C -- 否 --> C0
    C -- 是 --> C1

    %% ================================================================
    %% Ascend 前处理
    %% ================================================================
    subgraph ASC_PRE["Ascend 适配：调用上游 partition 前"]
        direction TB
        D["normalize_graph_padding<br/>将实际请求之后的 query span 压成 0"]
        E["把 padding row 的 draft_count 设为 -1<br/>避免其成为 sampler / commit row"]
        F["临时关闭上游 CUDA graph staging<br/>保留后续 NPU persistent-buffer staging"]
        D --> E --> F
    end

    C1 --> D

    %% ================================================================
    %% 上游 request-level partition
    %% ================================================================
    subgraph REQ_PART["上游生命周期 1：request-level partition"]
        direction TB
        G["super().build 进入 KimiK3KDAMetadataBuilder.build"]
        H["计算每个原始 request 的 query_len<br/>query_start_loc_cpu.diff()"]
        I["初始 spec mask<br/>draft_count >= 0"]
        J["RecoverSSM 补入所有 active decode row<br/>非 prefill 且 query_len > 0"]
        K["限制 spec query_len <= num_spec_tokens + 1"]
        L["得到 spec_sequence_masks_cpu<br/>以及 num_spec_decodes"]
        M["active_non_spec_mask<br/>非 spec 且 query_len > 0<br/>排除 graph padding"]
        N{"non-spec 中是否存在<br/>prefill 或 query_len != 1?"}
        N1["non-spec 子集按 prefill 路径组织"]
        N2["non-spec 子集按 packed decode 路径组织"]

        G --> H --> I --> J --> K --> L --> M --> N
        N -- 是 --> N1
        N -- 否 --> N2
    end

    F --> G

    %% ================================================================
    %% token-level partition 与索引映射
    %% ================================================================
    subgraph TOK_PART["上游生命周期 2：token-level stable partition 与请求映射"]
        direction TB
        O["按每个 request 的 query_len<br/>把 request mask repeat_interleave 成 token mask"]
        P["stable argsort token mask<br/>保持每个请求内部 token 的因果顺序"]
        Q["生成 non_spec_token_indx / spec_token_indx<br/>用于 gather 和输出 scatter-back"]
        R["生成 spec_request_indices<br/>compressed spec row -> 原始 request/sampler row"]
        S["按 request mask 压缩 block table<br/>spec_state_indices = checkpoint page<br/>RecoverSSM 每请求只保留 1 个 state slot"]
        T["重建 spec_query_start_loc<br/>描述压缩后每个 spec 请求的 token span"]
        U["过滤/重建 non_spec_state_indices<br/>和 non_spec_query_start_loc"]

        O --> P --> Q --> R --> S --> T --> U
    end

    L --> O
    N1 --> U
    N2 --> U

    %% ================================================================
    %% metadata 和 context
    %% ================================================================
    subgraph META["上游生命周期 3：构造 verify / commit metadata"]
        direction TB
        V["构造 KDARecoverSSMCommitMetadata<br/>state_indices<br/>query_start_loc<br/>request_indices<br/>可选 align metadata"]
        W["创建并缓存 RecoverSSM commit context<br/>绑定所有本地 KDA layer"]
        X["context 绑定每层四类页面<br/>conv state / checkpoint state<br/>correction cache / key-gate cache"]
        Y["生成 KimiK3KDAMetadata<br/>同时携带 forward metadata 和 recoverssm_commit"]

        V --> W --> X --> Y
    end

    U --> V

    %% ================================================================
    %% Ascend metadata 后处理与 context 替换
    %% ================================================================
    subgraph ASC_META["Ascend 适配：上游 build 返回后"]
        direction TB
        Z["构造 Ascend 卷积 metadata<br/>spec / prefill / ordinary decode"]
        ZA["NPU graph 场景把 state_indices、query_start_loc、accepted<br/>stage 到固定地址 persistent buffers"]
        ZB["把上游模块中的 CUDA KDARecoverSSMCommitContext<br/>patch 为 Ascend Triton CommitContext"]
        Z --> ZA --> ZB
    end

    Y --> Z

    %% ================================================================
    %% forward / verify
    %% ================================================================
    subgraph VERIFY["模型 forward：speculative verify 阶段"]
        direction TB
        AA["按 spec_token_indx 抽取 speculative token<br/>保持 request 内 token 顺序"]
        AB["Ascend kda_recoverssm_verify<br/>从每请求唯一 checkpoint 开始递推"]
        AC["产生各 draft token 的 target-model 输出"]
        AD["写紧凑临时记录<br/>correction_cache + kg_cache"]
        AE["持久化 recurrent checkpoint 保持不变<br/>拒绝后缀尚未污染 committed state"]

        AA --> AB --> AC --> AD --> AE
    end

    ZB --> AA

    %% ================================================================
    %% record step 与 sampling
    %% ================================================================
    subgraph SAMPLE["上游生命周期 4：保存本 step 并进行 rejection sampling"]
        direction TB
        AF["RecoverSSMState.record_step<br/>保存本 step 的 RecoverSSMMetadata"]
        AG["模型 logits 进入 rejection sampler"]
        AH["sampler 输出 num_sampled / num_rejected<br/>num_sampled 是本轮真实接受长度"]
        AI["ModelRunner.postprocess_sampled<br/>调用 model_state.postprocess_state"]

        AF --> AG --> AH --> AI
    end

    AE --> AF

    %% ================================================================
    %% commit orchestration
    %% ================================================================
    subgraph COMMIT_PLAN["上游生命周期 5：按真实接受长度生成 commit plan"]
        direction TB
        AJ["RecoverSSMState.commit_step"]
        AK["metadata.commit_recoverssm_state(num_sampled)"]
        AL["context.commit<br/>传入 accepted counts、state pages、query spans、request mapping"]
        AM["对每个 compressed spec_idx<br/>request_idx = request_indices[spec_idx]"]
        AN["读取 accepted = num_sampled[request_idx]<br/>而不是错误读取 num_sampled[spec_idx]"]
        AO["commit_len = clamp<br/>accepted 到 0..query_len..spec_capacity"]
        AP["计算最终 checkpoint page<br/>align 模式还计算 boundary page"]

        AJ --> AK --> AL --> AM --> AN --> AO --> AP
    end

    AI --> AJ

    %% ================================================================
    %% NPU commit kernels
    %% ================================================================
    subgraph ASC_COMMIT["Ascend 适配：NPU accepted-state commit"]
        direction TB
        AQ["compact conv state<br/>只保留 accepted prefix 后应进入下一轮的卷积历史"]
        AR["KDA state commit kernel<br/>从原 checkpoint 和 accepted correction/kg records<br/>重建最终 recurrent state"]
        AS["只写 accepted checkpoint<br/>rejected suffix records 不参与提交"]
        AT["若启用 align：同步 running column / boundary state<br/>当前 GLM serving 校验仍限制为 none 模式"]

        AQ --> AR --> AS --> AT
    end

    AP --> AQ

    %% ================================================================
    %% 闭环
    %% ================================================================
    AU["下一轮 decode 从已提交状态继续<br/>conv history 与 recurrent checkpoint 同步"]
    AV{"请求是否继续生成?"}
    AW["请求完成，释放/回收状态页"]

    AT --> AU --> AV
    AV -- 是 --> A
    AV -- 否 --> AW

    %% ================================================================
    %% 样式
    %% ================================================================
    classDef upstream fill:#E8F1FF,stroke:#3B82F6,color:#111827,stroke-width:1.5px;
    classDef ascend fill:#FFF3E6,stroke:#F97316,color:#111827,stroke-width:1.5px;
    classDef kernel fill:#F3E8FF,stroke:#9333EA,color:#111827,stroke-width:1.5px;
    classDef decision fill:#ECFDF5,stroke:#10B981,color:#111827,stroke-width:1.5px;
    classDef terminal fill:#F3F4F6,stroke:#6B7280,color:#111827,stroke-width:1.5px;

    class B,G,H,I,J,K,L,M,N1,N2,O,P,Q,R,S,T,U,V,W,X,Y,AF,AG,AH,AI,AJ,AK,AL,AM,AN,AO,AP upstream;
    class C1,D,E,F,Z,ZA,ZB,AQ,AR,AS,AT ascend;
    class AB,AD,AQ,AR kernel;
    class C,N,AV decision;
    class C0,AW terminal;
```

## 图中最关键的三个映射

| 映射 | 生产位置 | 消费位置 | 作用 |
| --- | --- | --- | --- |
| `spec_token_indx` / `non_spec_token_indx` | token-level partition | KDA forward 与输出 scatter-back | 在不破坏请求内 token 顺序的前提下拆分混合 token batch |
| `spec_request_indices` | request-level partition | commit plan kernel | 把压缩后的 `spec_idx` 映射回原始 sampler request row，以读取正确的 `num_sampled` |
| `spec_state_indices_tensor` | block table 按 spec mask 压缩 | verify kernel 和 commit kernel | 找到每个 speculative 请求的持久化 checkpoint page |

## 一次混合 batch 的映射示例

假设原始 batch 如下：

| 原始 request row | 类型 | query length | checkpoint page |
| ---: | --- | ---: | ---: |
| 0 | speculative decode | 6 | 17 |
| 1 | chunked prefill | 4 | 21 |
| 2 | decode，无 draft | 1 | 34 |
| 3 | graph padding | 0 | null |

RecoverSSM partition 后：

```text
spec_sequence_masks = [True, False, True, False]
spec_request_indices = [0, 2]
spec_state_indices   = [17, 34]
spec_query_start_loc = [0, 6, 7]
```

若 rejection sampler 返回：

```text
num_sampled[0] = 3
num_sampled[1] = 1
num_sampled[2] = 2
```

commit plan 必须执行：

```text
spec_idx 0 -> request_idx 0 -> accepted 3 -> page 17
spec_idx 1 -> request_idx 2 -> accepted 2 -> page 34
```

不能直接执行 `num_sampled[spec_idx]`，否则第二个 speculative 请求会错误读取原始 request row 1 的接受长度。

## 上游复用与 Ascend 适配边界

| 环节 | 实现归属 |
| --- | --- |
| spec/non-spec 请求分类、token stable partition | 复用上游 `KimiK3KDAMetadataBuilder` |
| `request_indices`、`state_indices`、`query_start_loc` | 复用上游 builder |
| `KDARecoverSSMCommitMetadata` 和 `commit_recoverssm_state()` | 复用上游 metadata 类 |
| `record_step()`、采样后 `commit_step()` | 复用上游 MRV2 `RecoverSSMState` 生命周期 |
| graph padding 行归一化 | Ascend metadata builder 适配 |
| Ascend causal-conv metadata 和 NPU graph staging | Ascend metadata builder 适配 |
| KDA verify | Ascend Triton kernel |
| commit context 和 accepted-state commit kernel | Ascend 通过 patch 替换为 NPU Triton 实现 |

## 关键源码位置

- 上游 request/token partition：`D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:358`
- 上游 `spec_request_indices`：`D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:523`
- 上游 commit metadata：`D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:666`
- 上游采样后提交入口：`D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:350`
- 上游 `RecoverSSMState`：`D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/recoverssm.py:13`
- Ascend builder 适配：`D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_metadata.py:36`
- Ascend graph padding 处理：`D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_metadata.py:56`
- Ascend verify 调用：`D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:629`
- Ascend commit context patch：`D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_kda_recoverssm.py:7`
- Ascend commit 实现：`D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/triton/kda/recoverssm.py:1274`

---

## 问题：$g$、$\beta$ 以及 $a$、`dt_bias`、`A_log` 是如何产生的，Qwen 与 Kimi 是否相同？

### 结论与概念澄清

`vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` 中的主线实现对应 Qwen3-Next/Qwen3.5 的 Gated DeltaNet。对 Qwen GDN 来说，遗忘门和写入门为：

$$
g_{t,h}
=
-\exp(A_{\log,h})
\operatorname{softplus}
\left(a_{t,h}+dt_{\text{bias},h}\right),
$$

$$
\beta_{t,h}=\operatorname{sigmoid}(b_{t,h}).
$$

三类输入的来源并不相同：

| 变量 | 运行时来源 | 是否随 token 变化 | 参数是否来自 checkpoint |
| --- | --- | ---: | ---: |
| $a_{t,h}$ | 当前 token hidden state 经 `in_proj_a` 投影得到 | 是 | 投影权重 $W_a$ 来自 checkpoint |
| $b_{t,h}$ | 当前 token hidden state 经 `in_proj_b` 投影得到 | 是 | 投影权重 $W_b$ 来自 checkpoint |
| `dt_bias` | 当前层独立的 `nn.Parameter` | 否 | 是，模型加载时直接从 checkpoint 读取 |
| `A_log` | 当前层独立的 `nn.Parameter` | 否 | 是，模型加载时直接从 checkpoint 读取 |

因此，`a` 和 `b` 是动态激活；`dt_bias` 和 `A_log` 是推理期间保持不变的静态模型参数。虽然 $a$ 本身不是 checkpoint 中直接存储的 tensor，但生成它的投影矩阵 $W_a$ 是训练好的 checkpoint 权重。

还需要区分三个名字相近但含义不同的量：

1. kernel 参数 `beta=1.0` 是 Softplus 的斜率参数，下文记作 $\gamma_{\text{softplus}}$；
2. $\beta_{t,h}=\sigma(b_{t,h})$ 才是 Delta Rule 的写入强度；
3. $g$ 是 log-decay，真正乘到 recurrent state 上的是 $\alpha=\exp(g)$。

### Qwen GDN：三个量的来源

#### 1. $a_{t,h}$ 与 $b_{t,h}$：由当前 token 的 hidden state 动态产生

设当前层输入为：

$$
X\in\mathbb{R}^{N\times D_{\text{model}}},
$$

其中 $N$ 是当前执行 step 中展平后的 token 数。Qwen GDN 对 hidden state 做两组主要投影：

```text
hidden_states [N, D_model]
    ├── in_proj_qkvz ──> q、k、v、输出门 z
    └── in_proj_ba   ──> b、a
```

投影层在 [qwen_gdn_linear_attn.py:511](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:511) 创建：

```python
self.in_proj_qkvz = self.create_qkvz_proj(...)
self.in_proj_ba = self.create_ba_proj(...)
```

forward 中执行：

```python
mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
ba, _ = self.in_proj_ba(hidden_states)
```

见 [qwen_gdn_linear_attn.py:982](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:982)。非 interleaved 的 Qwen3.5 随后执行：

```python
b, a = self.split_ba(ba)
```

见 [qwen_gdn_linear_attn.py:1028](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1028)。数学上可写成：

$$
b_t=x_tW_b,\qquad a_t=x_tW_a.
$$

Qwen3.5 checkpoint 原本分别存储 `in_proj_b.weight` 和 `in_proj_a.weight`，vLLM 加载时把它们映射到合并参数 `in_proj_ba`：

```python
".in_proj_b": (".in_proj_ba", 0),
".in_proj_a": (".in_proj_ba", 1),
```

映射见 [qwen3_5.py:223](D:/Code/vllm-github/vllm/model_executor/models/qwen3_5.py:223)。因此完整来源是：

```text
当前 token 的 hidden state x_t
        │
        ▼
checkpoint 中训练好的 W_a / W_b
        │
        ├── a_t = x_t W_a
        └── b_t = x_t W_b
```

普通 Qwen GDN 中，本 TP rank 上二者的逻辑 shape 通常为：

```text
a: [N, H_v_local]
b: [N, H_v_local]
```

即每个 token、每个本地 value head 各有一个标量 $a$ 和 $b$。

#### 2. `dt_bias`：checkpoint 中的每头静态偏置

Qwen GDN 初始化时创建：

```python
self.dt_bias = nn.Parameter(
    torch.ones(self.num_v_heads // self.tp_size)
)
```

见 [qwen_gdn_linear_attn.py:550](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:550)，随后为其注册 TP 分片加载器：

```python
set_weight_attrs(
    self.dt_bias,
    {"weight_loader": sharded_weight_loader(0)},
)
```

代码中的 `torch.ones(...)` 只是构造参数对象时的占位值，推理模型加载后会被 checkpoint 中该层的 `dt_bias` 覆盖。其本 rank shape 为：

```text
dt_bias: [H_v_local]
```

它对所有 token 广播：

$$
x^{\text{gate}}_{t,h}=a_{t,h}+dt_{\text{bias},h}.
$$

`dt_bias` 决定每个 head 的基础工作点，而 $a_{t,h}$ 根据当前 token 对这个工作点进行动态调整。若 `dt_bias` 较负，Softplus 较小，$|g|$ 较小，$\exp(g)$ 更接近 1，表示遗忘较慢；反之则遗忘更快。

#### 3. `A_log`：checkpoint 中的每头衰减尺度

Qwen GDN 初始化时创建：

```python
self.A_log = nn.Parameter(
    torch.empty(
        divide(self.num_v_heads, self.tp_size),
        dtype=torch.float32,
    )
)
```

见 [qwen_gdn_linear_attn.py:555](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:555)，同样通过 `sharded_weight_loader(0)` 从 checkpoint 加载。其本 rank shape 为：

```text
A_log: [H_v_local]
```

运行时不直接把 `A_log` 当成衰减率，而是先计算：

$$
A_h=\exp(A_{\log,h})>0.
$$

这种 log 参数化保证 $A_h$ 恒为正数。再通过外部负号得到 $g\le 0$，最终使：

$$
0<\alpha_{t,h}=\exp(g_{t,h})\le 1.
$$

换言之，`A_log` 控制每个 head 对 gate input 的衰减敏感度，`dt_bias` 控制基础偏置，而 $a_{t,h}$ 提供 token-dependent 调节。

### Qwen 中 $g$ 与 $\beta$ 的具体计算和消费过程

`fused_sigmoid_gating.py` 第 128 行本身是 FP32 计算的说明，实际计算位于其后的 129–136 行，见 [fused_sigmoid_gating.py:122](D:/Code/vllm-github/vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:122)。

#### 1. 计算 gate input

```python
x = tl.load(p_a).to(tl.float32) \
    + tl.load(p_dt_bias).to(tl.float32)
```

即：

$$
x_{t,h}=a_{t,h}+dt_{\text{bias},h}.
$$

这里强制转成 FP32，是为了避免 FP16 下 `exp` 或 Softplus 中间量溢出、下溢或产生 `-inf`。

#### 2. 计算带溢出保护的 Softplus

$$
\operatorname{softplus}_{\gamma}(x)
=
\begin{cases}
\frac{1}{\gamma}\log(1+\exp(\gamma x)),&\gamma x\le\text{threshold},\\
x,&\gamma x>\text{threshold}.
\end{cases}
$$

代码为：

```python
softplus_x = tl.where(
    beta * x <= threshold,
    (1 / beta) * tl.log(1 + tl.exp(beta * x)),
    x,
)
```

这里参数名 `beta` 默认是 `1.0`，仅代表 Softplus 的 $\gamma$，不是 Delta Rule 的 $\beta_{t,h}$。阈值分支在输入很大时直接返回 $x$，避免显式计算 $\exp(x)$ 溢出。

#### 3. 计算 log-decay $g$

```python
b_g = -tl.exp(tl.load(p_A_log).to(tl.float32)) * softplus_x
```

即：

$$
g_{t,h}
=
-\exp(A_{\log,h})\operatorname{softplus}
(a_{t,h}+dt_{\text{bias},h}).
$$

由于 $\exp(A_{\log})>0$ 且 Softplus 为正，因此 $g<0$。真正的状态保留比例是：

$$
\alpha_{t,h}=\exp(g_{t,h})\in(0,1).
$$

#### 4. 计算 Delta Rule 写入门 $\beta$

```python
b_b = tl.load(p_b).to(tl.float32)
b_beta = tl.sigmoid(b_b)
```

即：

$$
\beta_{t,h}
=
\sigma(b_{t,h})
=
\frac{1}{1+\exp(-b_{t,h})}.
$$

所以 $0<\beta<1$：$\beta$ 接近 0 表示几乎不写入当前 token；接近 1 表示充分写入当前 correction。

#### 5. 立即消费 $g$ 和 $\beta$

上游 CUDA Triton 路径把 gate 计算和 recurrent Delta Rule 更新融合在同一个 kernel 中，`b_g`、`b_beta` 通常只是寄存器临时量，不需要先写成完整 tensor。后续代码见 [fused_sigmoid_gating.py:138](D:/Code/vllm-github/vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:138)：

```python
b_h *= tl.exp(b_g)
b_v -= tl.sum(b_h * b_k[None, :], 1)
b_v *= b_beta
b_h += b_v[:, None] * b_k[None, :]
b_o = tl.sum(b_h * b_q[None, :], 1)
```

对应：

$$
\widetilde S_t=\exp(g_t)\odot S_{t-1},
$$

$$
d_t=\beta_t\left(v_t-\widetilde S_tk_t\right),
$$

$$
S_t=\widetilde S_t+d_tk_t^\top,
$$

$$
o_t=S_tq_t.
$$

完整数据流为：

```text
hidden_state x_t
      │
      ├── W_a ──> a_t ──> +dt_bias ──> softplus ──> ×[-exp(A_log)] ──> g_t
      │                                                                  │
      │                                                                  ▼
      │                                                         α_t = exp(g_t)
      │                                                                  │
      │                                                                  ▼
      │                                                        S̃_t = α_t ⊙ S_{t-1}
      │
      └── W_b ──> b_t ──> sigmoid ──> β_t
                                         │
                                         ▼
                              d_t = β_t(v_t - S̃_t k_t)
                                         │
                                         ▼
                                S_t = S̃_t + d_t k_tᵀ
```

### Qwen 数值例子

假设某个 token、某个 head 上：

```text
a       = 0.5
dt_bias = -1.0
A_log   = ln(2)
b       = 0.7
```

首先：

$$
x=a+dt_{\text{bias}}=0.5-1.0=-0.5.
$$

当 Softplus 的斜率参数为 1 时：

$$
\operatorname{softplus}(-0.5)\approx0.474.
$$

又因为：

$$
\exp(A_{\log})=\exp(\ln 2)=2,
$$

所以：

$$
g=-2\times0.474=-0.948,
$$

$$
\alpha=\exp(g)=\exp(-0.948)\approx0.388.
$$

即旧状态先衰减到约 38.8%。同时：

$$
\beta=\sigma(0.7)\approx0.668,
$$

因此当前 token 的 correction 为：

$$
d_t=0.668\left(v_t-\widetilde S_tk_t\right).
$$

直观上，$g$ 决定旧记忆保留多少，$\beta$ 决定当前新信息写入多少。

### vLLM 上游与 vLLM-Ascend 的 Qwen 实现差异

两边数学语义一致，但算子边界不同。

上游 vLLM 的 fused recurrent kernel 一次完成：

```text
计算 g
+ 计算 beta
+ 状态衰减
+ Delta Rule correction
+ 状态写回
+ 输出计算
```

例如 speculative decode 在 [qwen_gdn_linear_attn.py:1541](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1541) 调用 `fused_sigmoid_gating_delta_rule_update()`。

vLLM-Ascend 则先显式物化 gate：

```python
g, beta = DeviceOperator.fused_gdn_gating(
    self.A_log, a, b, self.dt_bias
)
```

见 [gdn.py:689](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:689)。Ascend Triton kernel 执行同样的公式：

```python
x = a + dt_bias
g = -exp(A_log) * softplus(x)
beta_output = sigmoid(b)
```

见 [fused_gdn_gating.py:43](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/triton/fused_gdn_gating.py:43)。输出布局为：

```text
g:    [1, N, H_v_local]，FP32
beta: [1, N, H_v_local]，与 b 相同的存储 dtype
```

随后 Ascend 按 speculative/non-spec token 索引拆分它们，再传给 recurrent GDN kernel。因此 Ascend 改变的是算子组织和物化边界，不是 gate 的数学来源。

### Kimi-K3 KDA：三个量的来源

Kimi-K3 与 Qwen 共享“动态 raw gate + 静态 `dt_bias` + 静态 `A_log`”的总体结构，但动态 gate 的网络结构和 shape 不同。

#### 1. Kimi 的动态 raw gate 是两级投影

Kimi-K3 创建合并投影 `in_proj_qkvgfab`，逻辑输出包括：

```text
q、k、v、g2、f_a、beta_raw
```

输出大小定义见 [kda.py:625](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:625)：

```python
qkvg_output_sizes = [self.projection_size] * 4
in_proj_output_sizes = qkvg_output_sizes + [
    self.head_dim,   # f_a
    self.num_heads,  # beta_raw
]
```

forward 中执行：

```python
projected_qkvgfab = self.in_proj_qkvgfab(hidden_states)[0]
mixed_qkv, g_proj_states, f_a, beta = projected[:4]
g1 = self.f_b_proj(f_a)[0]
```

见 [kda.py:840](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:840)。因此 Kimi 的 decay raw gate 为：

$$
f_{a,t}=x_tW_{f_a},
$$

$$
g^{\text{raw}}_t=f_{a,t}W_{f_b}
=(x_tW_{f_a})W_{f_b}.
$$

代码中这个量叫 `g1`，reshape 后为：

```text
g1/raw_g: [1, T, H_local, K]
```

这不同于 Qwen 的 `[T,H_local]` 标量 gate。Kimi 每个 head 的每个 key channel 都有独立 raw gate，因此称为 full-rank gate。

还要区分：

- `g1` 是 recurrent state 的 decay raw gate；
- `g2`/`g_proj_states` 是最终 `RMSNormGated` 使用的 output gate。

二者不是同一个门。

#### 2. Kimi 的 `dt_bias`

Kimi 创建：

```python
self.dt_bias = nn.Parameter(
    torch.empty(self.local_projection_size, dtype=torch.float32)
)
```

见 [kda.py:663](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:663)。由于：

$$
\text{local\_projection\_size}=H_{\text{local}}K,
$$

kernel 中会把它看成：

```text
dt_bias: [H_local, K]
```

因此 Kimi 每个 head 内的每个 key channel 都有独立偏置：

$$
u_{t,h,k}
=g^{\text{raw}}_{t,h,k}+dt_{\text{bias},h,k}.
$$

与 Qwen 一样，`torch.empty()` 只是参数容器；实际数值从 checkpoint 加载，并在推理期间保持不变。

#### 3. Kimi 的 `A_log`

Kimi 创建：

```python
self.A_log = nn.Parameter(
    torch.empty(self.local_num_heads, dtype=torch.float32)
)
```

见 [kda.py:742](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:742)，所以：

```text
A_log: [H_local]
```

即每个 head 只有一个 $A_{\log,h}$，由该 head 的全部 $K$ 个 channel 共享。专用 `a_log_weight_loader()` 同时兼容旧 checkpoint 的 `[1,1,H,1]` 和新 checkpoint 的 `[H]`，并按 TP rank 截取本 rank heads，见 [kda.py:73](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:73)。

Kimi 的广播关系为：

```text
A_log[h]      -> 该 head 的全部 K 个 channel 共用
dt_bias[h,k]  -> 每个 key channel 独立
raw_g[t,h,k]  -> 每个 token/head/channel 独立
```

#### 4. Kimi 的 $\beta$ 来源

Kimi 的 `beta_raw` 也由当前 hidden state 直接投影：

$$
\beta^{\text{raw}}_{t,h}=x_tW_{b,h}.
$$

checkpoint 中的 `b_proj.weight` 被合并到 `in_proj_qkvgfab`，映射见 [model.py:1382](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/model.py:1382)。forward 中将其取出并扩展 batch 维：

```python
mixed_qkv, g_proj_states, f_a, beta = projected[:4]
beta = beta.unsqueeze(0)
```

最终 raw shape 为：

```text
raw_beta: [1,T,H_local]
```

### Kimi 的 gate 公式与 $\beta$

Kimi-K3 常用 bounded sigmoid gate。定义：

$$
A_h=\exp(A_{\log,h}),
$$

$$
u_{t,h,k}=g^{\text{raw}}_{t,h,k}+dt_{\text{bias},h,k},
$$

$$
g_{t,h,k}
=L\cdot\sigma(A_hu_{t,h,k}),
\qquad L=\text{lower\_bound}<0.
$$

实现见 [recoverssm.py:16](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/ops/recoverssm.py:16)：

```python
gate_input = raw_g + dt_bias
return lower_bound * tl.sigmoid(A * gate_input)
```

因为 $L<0$ 且 $0<\sigma(\cdot)<1$，所以：

$$
L<g_{t,h,k}<0,
$$

$$
e^L<\alpha_{t,h,k}=\exp(g_{t,h,k})<1.
$$

例如 `lower_bound=-5` 时：

$$
e^{-5}\approx0.0067<\alpha<1,
$$

所以单步状态保留率不会低于约 0.67%。若模型未配置 bounded gate，则退回与 Qwen 更接近的形式：

$$
g=-\exp(A_{\log})\operatorname{softplus}
(g^{\text{raw}}+dt_{\text{bias}}).
$$

Kimi 的写入门仍然是：

$$
\beta_{t,h}=\sigma(\beta^{\text{raw}}_{t,h}).
$$

实际 recurrent kernel 先将 raw gate 与 `dt_bias` 相加，再计算 `exp(A_log)` 和 bounded/Softplus gate，最后对 raw beta 做 Sigmoid，见 [fused_recurrent.py:237](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py:237)。

Kimi 的完整动态门控链为：

```text
hidden state x_t
   │
   ├── W_fa ──> f_a ──> W_fb ──> raw_g[t,h,k]
   │                                  │
   │                       + dt_bias[h,k]
   │                                  │
   │                       × exp(A_log[h])
   │                                  │
   │                  bounded sigmoid / Softplus
   │                                  │
   │                          log-decay g[t,h,k]
   │                                  │
   │                          α[t,h,k] = exp(g)
   │
   └── W_b ──> raw_beta[t,h]
                       │
                    sigmoid
                       │
                   beta[t,h]
```

### Qwen、Kimi 与 GLM KDA 的统一对比

| 对比项 | Qwen GDN | Kimi-K3 KDA | GLM-5.3-Flash KDA |
| --- | --- | --- | --- |
| 动态 decay raw gate | $a=xW_a$ | $g^{raw}=(xW_{f_a})W_{f_b}$ | 与 Kimi 类似，`f_a -> f_b_proj -> g1` |
| raw gate shape | `[T,H]` | `[1,T,H,K]` | `[1,T,H,K]` |
| `dt_bias` shape | `[H]` | `[H,K]` | `[H,K]` |
| `A_log` shape | `[H]` | `[H]` | `[H]`，代码中可存为 `[1,1,H,1]` |
| gate 粒度 | 每个 head 一个 scalar | 每个 head/channel 一个值 | 每个 head/channel 一个值 |
| 常用 gate 函数 | `-exp(A_log)*softplus(...)` | bounded sigmoid | bounded sigmoid |
| raw beta 来源 | `xW_b` | `xW_b` | 合并投影中的 `beta_raw` |
| beta shape | `[T,H]` | `[1,T,H]` | `[1,T,H]` |

因此，Qwen 的 $a_{t,h}$ 与 Kimi/GLM 的 `raw_g[t,h,k]` 只是在功能上相似：它们都为当前 token 生成动态遗忘门输入；但两者不是相同的网络结构，也不是相同 shape。

GLM-5.3-Flash 的 merged projection 一次产生 `q/k/v/b/f_a/g_a`，然后：

```python
beta = beta_raw.unsqueeze(0)
g1 = self.f_b_proj(f_a)[0]
g1 = g1.reshape(1, -1, H, K)
```

Ascend 实现见 [glm5next/kda.py:423](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:423)。所以前文 RecoverSSM 中记录的 `raw_g` 和 `raw_beta` 属于 Kimi/GLM KDA 语义，而不是 Qwen GDN 的标量 $a$ tensor。

### Ascend 是否改变了 Kimi 参数的来源

没有改变数学来源，只改变投影融合与硬件执行方式。Ascend Kimi 类继承上游：

```python
class AscendKimiK3DeltaAttention(KimiK3DeltaAttention)
```

见 [kimi_kda.py:179](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/kimi_kda.py:179)。对于部分混合精度 checkpoint，Ascend 把 Q/K/V 与 B/F/G 投影按精度组拆开，并构造 fused BFG projection：

```text
原始逻辑：
  raw_beta   = W_b x
  f_a        = W_fa x
  raw_g      = W_fb f_a
  output_gate= W_g x

Ascend 融合后：
  组合 Cube GEMM 产生 raw_beta、raw_g、output_gate
```

checkpoint 权重映射包括：

```text
b_proj.weight   -> fused_bfg_proj.weight shard 0
f_a_proj.weight -> fused_bfg_proj.f_a_weight
f_b_proj.weight -> fused_bfg_proj.f_b_weight
g_proj.weight   -> fused_bfg_proj.weight shard 2
```

见 [kimi_k3.py:885](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/kimi_k3.py:885)。因此 Ascend 改变的是物理 GEMM 数量、量化分组和流并行方式，`raw_g`、`raw_beta`、`dt_bias`、`A_log` 的模型语义与 checkpoint 来源没有改变。

最终可将两类模型概括为：

```text
Qwen：
  token hidden state ──> 直接 head-wise 标量 gate a[t,h]
  静态参数          ──> dt_bias[h]、A_log[h]

Kimi / GLM：
  token hidden state ──> 两级 full-rank gate raw_g[t,h,k]
  静态参数          ──> dt_bias[h,k]、A_log[h]
```

两者都利用 token-dependent 动态量决定“当前内容希望遗忘多少”，并用 checkpoint 中的 `dt_bias` 与 `A_log` 决定每层、每头的基础时间尺度；但具体投影方式、门的粒度和常用非线性并不相同。

---

## 问题：Attention Backend、Metadata Builder 与 AttentionGroup 之间是什么关系？

> 本节代码基线仍为 vLLM-Ascend `e5d54295a33907f95baff8fb6f822d5b8df071be` 和上游 vLLM `af025e8c1ae311ce2b0f7abf505c752192cb9c44`。以下结论来自这两个 checkout 的静态源码调用链。

### 一句话概括

这三个对象分别处在不同层次：

- **Attention Backend**：描述“一组 attention/GDN 层采用哪套后端策略”，并负责选择 metadata builder 类；
- **Metadata Builder**：长期存在并持有内部缓冲区的 metadata 工厂，每个推理 step 根据当前 batch 构造 metadata；
- **`AttentionGroup`**：运行时容器，把一组共享相同 backend 和 KV-cache spec 的模型层，与 backend、builder 实例绑定起来。

核心关系可以写成：

```text
模型层
  └── get_attn_backend()
          ↓
Attention Backend 类
  └── get_builder_cls()
          ↓
Metadata Builder 类
          ↓ 由 AttentionGroup 实例化并持有
Metadata Builder 实例
  └── build(current_batch)
          ↓
本 step 的 Attention Metadata
          ↓
由 AttentionGroup 中的所有 layer 共享
```

需要特别区分：backend 主要负责“选择”，builder 负责“构造”，metadata 是 builder 为某一个 step 构造出的结果，而 `AttentionGroup` 是把这些对象与一组模型层连接起来的容器。

### 三者分别解决什么问题

| 对象 | 主要回答的问题 | 生命周期 | 是否持有运行时缓冲区 |
| --- | --- | --- | --- |
| Attention Backend | 这层使用哪套后端能力和哪种 builder？ | 通常使用类本身，不一定实例化 | 通常不持有 |
| Metadata Builder | 当前 batch 应怎样划分，应使用哪些 state/cache 索引？ | 初始化一次，跨多个 step 复用 | 是 |
| `AttentionGroup` | 哪些层可以共享同一套 metadata 构造逻辑？ | ModelRunner 生命周期内持续存在 | 持有 builder、kernel block table 等 |
| Attention Metadata | 当前这一个 step 的具体执行描述是什么？ | 每个 step 重新产生或更新 | 保存本 step 的 tensor/view |

因此，四者更准确的关系是：

```text
Backend          = 策略和能力入口
Builder          = 持久的 metadata 构造器
Metadata         = builder 为当前 step 产生的结果
AttentionGroup   = backend、builder、layer_names、cache spec 的绑定容器
```

### Attention Backend：后端策略入口

#### 1. Backend 通常是类，不是每层创建一个实例

模型层的 `get_attn_backend()` 返回 `type[AttentionBackend]`，即 backend 类，而不是 backend 实例。例如，Kimi-K3 Ascend KDA 层在 [kimi_kda.py:254](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/kimi_kda.py:254) 中返回：

```python
def get_attn_backend(self) -> type[AttentionBackend]:
    return AscendGDNHostMetadataBackend
```

这里返回的是：

```python
AscendGDNHostMetadataBackend
```

而不是：

```python
AscendGDNHostMetadataBackend()
```

所以 ModelRunner 得到的是一个类型对象：

```text
attn_backend = <class AscendGDNHostMetadataBackend>
```

#### 2. Backend 描述后端能力并选择 builder

以上游 `GDNAttentionBackend` 为例，见 [gdn_attn.py:32](D:/Code/vllm-github/vllm/v1/attention/backends/gdn_attn.py:32)：

```python
class GDNAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDN_ATTN"

    @staticmethod
    def get_builder_cls():
        return GDNAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True
```

它告诉框架：

1. 后端名字是 `GDN_ATTN`；
2. 应该使用 `GDNAttentionMetadataBuilder`；
3. 它属于 SSM/GDN 类型，而不是普通 Softmax attention。

Ascend 的 `AscendGDNHostMetadataBackend` 进一步把 builder 选择改成配置相关的动态分派，见 [gdn_attn_builder.py:1128](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:1128)：

```text
AscendGDNHostMetadataBackend
├── 名字和基础能力继承自 GDN backend
├── 声明这是 SSM 类后端
└── 根据模型配置选择
    ├── AscendGDNHostMetadataBuilder
    └── AscendKDARecoverSSMMetadataBuilder
```

因此，backend 本身并不直接执行每一步的 `build()`。实际关系是：

```text
Backend.get_builder_cls()
    ↓
BuilderClass
    ↓
builder = BuilderClass(...)
    ↓
builder.build(...)
```

### Metadata Builder：有状态的 metadata 工厂

#### 1. Builder 是真实对象

`get_builder_cls()` 返回 builder 类以后，`AttentionGroup` 会执行构造函数：

```python
builder_cls(
    kv_cache_spec,
    layer_names,
    vllm_config,
    device,
)
```

对应代码位于 [utils.py:330](D:/Code/vllm-github/vllm/v1/worker/utils.py:330)：

```python
self.metadata_builders = [
    builder_cls(
        kv_cache_spec_builder,
        self.layer_names,
        vllm_config,
        device,
        **builder_kwargs,
    )
    for _ in range(num_metadata_builders)
]
```

所以：

```text
AscendGDNHostMetadataBuilder       是类
builder_cls(...)                   执行实例化
AttentionGroup.metadata_builders  保存实例
```

#### 2. Builder 为什么是有状态对象

Builder 不是纯函数，因为它会分配并跨 step 复用缓冲区。上游 `GDNAttentionMetadataBuilder.__init__()` 会保存：

```text
compilation_config
speculative_config
checkpoint_builder
num_spec
use_spec_decode
```

并分配：

```text
spec_state_indices_tensor
non_spec_state_indices_tensor
spec_sequence_masks
spec_token_indx
non_spec_token_indx
spec_query_start_loc
non_spec_query_start_loc
num_accepted_tokens
```

相关代码见 [gdn_attn.py:97](D:/Code/vllm-github/vllm/v1/attention/backends/gdn_attn.py:97) 和 [gdn_attn.py:153](D:/Code/vllm-github/vllm/v1/attention/backends/gdn_attn.py:153)。

Ascend builder 还会增加 CPU/NPU 两侧的 spec/non-spec 请求索引缓冲区，见 [gdn_attn_builder.py:344](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:344)。`AscendGDNHostMetadataBuilder` 还持有：

```text
_spec_conv_indices
_non_spec_conv_indices
_conv_output_buffer
```

见 [gdn_attn_builder.py:1016](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:1016)。这些缓冲区用于：

- 避免每个 step 重复申请 tensor；
- 保持 tensor 地址稳定，以支持图捕获和 replay；
- 在 CPU 和 NPU 之间准备 spec/non-spec 请求索引；
- 为 causal-conv 提供连续 cache indices；
- 必要时为多个 GDN/KDA 层提供共享的临时输出空间。

因此 builder 更准确的定义是：一个与 attention group 绑定、有配置、有设备缓冲区、跨 step 复用的 metadata 规划器。

#### 3. Builder 的输入与输出

运行时输入是通用的 `CommonAttentionMetadata`，主要包含：

```text
query_start_loc
seq_lens
block_table_tensor
slot_mapping
is_prefilling
num_reqs
num_actual_tokens
```

Builder 执行：

```python
metadata = builder.build(
    common_prefix_len,
    common_attn_metadata,
    ...,
)
```

输出 GDN 专用的 `GDNAttentionMetadata`：

```text
GDNAttentionMetadata
├── num_prefills / num_prefill_tokens
├── num_decodes / num_decode_tokens
├── num_spec_decodes / num_spec_decode_tokens
├── spec_state_indices_tensor
├── non_spec_state_indices_tensor
├── spec_token_indx / non_spec_token_indx
├── spec_query_start_loc
├── non_spec_query_start_loc
├── non_spec_prefill_metadata
├── non_spec_decode_metadata
└── spec_decode_metadata
```

也就是说，builder 完成的是：

```text
调度器视角的 batch 描述
    ↓
GDN/KDA 算子视角的执行描述
```

### AttentionGroup：把层、backend、cache spec 和 builder 绑在一起

#### 1. `AttentionGroup` 的数据结构

上游定义位于 [utils.py:261](D:/Code/vllm-github/vllm/v1/worker/utils.py:261)：

```python
@dataclass(eq=False)
class AttentionGroup:
    backend: type[AttentionBackend]
    layer_names: list[str]
    kv_cache_spec: KVCacheSpec
    kv_cache_group_id: int

    kernel_block_size: int | None = None
    kernel_block_stride: int = 0
    kernel_block_table: torch.Tensor | None = None
    kernel_block_offsets: torch.Tensor | None = None

    metadata_builders: list[AttentionMetadataBuilder] = ...
```

因此，一个 `AttentionGroup` 至少绑定：

```text
AttentionGroup
├── backend
├── layer_names
├── kv_cache_spec
├── kv_cache_group_id
├── 可选的 kernel block 映射
└── metadata_builders
```

#### 2. 为什么需要分组

假设模型中有多个 KDA/GDN 层，而且它们使用相同的 state/cache layout、相同 backend，并在每个 step 面对相同的请求划分，就没有必要让每一层分别计算：

```text
哪些请求是 prefill？
哪些请求是 decode？
哪些请求是 speculative verify？
每个请求的 state block 在哪里？
token 应该怎样重排？
```

框架可以创建一个 KDA `AttentionGroup`：

```python
AttentionGroup(
    backend=AscendGDNHostMetadataBackend,
    layer_names=[
        "model.layers.1.linear_attn",
        "model.layers.5.linear_attn",
        "model.layers.9.linear_attn",
    ],
    kv_cache_spec=kda_cache_spec,
    kv_cache_group_id=1,
)
```

然后每个 step 只构造一次 KDA metadata，再把同一个 metadata 对象挂到这些 layer name 下，供各层顺序消费。

#### 3. 共享 metadata 不等于共享各层 state cache

多个层共享的是请求结构和索引描述，例如：

- 哪个请求属于 speculative verify；
- 哪个请求属于 prefill；
- 哪个请求属于普通 decode；
- 请求使用 block table 的哪一行或哪一列；
- 每种请求的 token 在展平输入中的位置。

它们不一定共享各层真实的 recurrent state 数值。例如同一个 state block id `17`，对不同层分别表示：

```text
layer.1 的 recurrent_state_cache[17]
layer.5 的 recurrent_state_cache[17]
layer.9 的 recurrent_state_cache[17]
```

物理 cache tensor 属于各自层，但请求到 block 的结构性映射可以相同。因此：

```text
共享 metadata ≠ 共享所有层的状态内容
```

### 三者的对象关系和数量关系

```mermaid
classDiagram
    class ModelLayer {
        +prefix
        +get_attn_backend()
        +forward()
    }

    class AttentionBackend {
        +get_name()
        +get_builder_cls()
        +is_ssm()
        +supports_pcp()
    }

    class AttentionGroup {
        +backend
        +layer_names
        +kv_cache_spec
        +kv_cache_group_id
        +metadata_builders
        +create_metadata_builders()
        +build_metadata()
    }

    class MetadataBuilder {
        +kv_cache_spec
        +layer_names
        +vllm_config
        +device
        +persistent_buffers
        +build()
    }

    class AttentionMetadata {
        +request_partition
        +query_offsets
        +state_indices
        +conv_metadata
        +chunk_metadata
    }

    ModelLayer --> AttentionBackend : get_attn_backend
    AttentionGroup --> AttentionBackend : 持有类引用
    AttentionBackend --> MetadataBuilder : get_builder_cls
    AttentionGroup "1" o-- "1..N" MetadataBuilder : 持有实例
    MetadataBuilder --> AttentionMetadata : 每个 step 构造
    AttentionGroup "1" o-- "1..N" ModelLayer : layer_names 分组
    ModelLayer --> AttentionMetadata : forward 中消费
```

没有 ubatching 时，典型数量关系是：

```text
一个 AttentionGroup
    ├── 一个 backend 类
    ├── 一个 KVCacheSpec
    ├── 多个 layer_names
    └── 一个 metadata builder 实例
```

启用 ubatching 时，通常变成每个 ubatch 一个 builder 实例。相关代码见 [model_runner.py:6481](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v1/model_runner.py:6481)：

```python
num_metadata_builders = (
    1
    if not self.parallel_config.use_ubatching
    else self.parallel_config.num_ubatches
)
```

这是因为 builder 可能持有图捕获需要的持久 buffer；若多个 ubatch 共用同一个 builder，就可能互相覆盖其内容。

### AttentionGroup 的创建与 builder 实例化过程

#### 1. ModelRunner 按 backend 和 cache spec 对层分组

Ascend ModelRunner 逐层读取 backend，见 [model_runner.py:6533](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v1/model_runner.py:6533)：

```python
for layer_name in kv_cache_group_spec.layer_names:
    layer = layers[layer_name]
    attn_backend = layer.get_attn_backend()
```

然后生成分组 key：

```python
key = (
    full_cls_name,
    layer_kv_cache_spec,
    use_mla_rope,
)
```

见 [model_runner.py:6551](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v1/model_runner.py:6551)。这意味着：

```text
backend 相同，但 KVCacheSpec 不同  → 两个 AttentionGroup
KVCacheSpec 相同，但 backend 不同  → 两个 AttentionGroup
backend 和 KVCacheSpec 均相同      → 通常可以进入同一个 AttentionGroup
```

随后创建 `AttentionGroup`，见 [model_runner.py:6569](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v1/model_runner.py:6569)。此时 `metadata_builders` 仍是空列表。

#### 2. `AttentionGroup` 通过 backend 创建 builder

稍后 ModelRunner 调用：

```python
attn_group.create_metadata_builders(...)
```

见 [model_runner.py:6481](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v1/model_runner.py:6481)。进入上游 `AttentionGroup.create_metadata_builders()` 后，首先执行：

```python
builder_cls = self.backend.get_builder_cls()
```

见 [utils.py:306](D:/Code/vllm-github/vllm/v1/worker/utils.py:306)。这里：

```text
self                              = AttentionGroup 实例
self.backend                      = Attention Backend 类
self.backend.get_builder_cls()    = 返回 Metadata Builder 类
```

然后实例化并写入 `self.metadata_builders`。最终可能形成：

```text
AttentionGroup
├── backend
│   └── AscendGDNHostMetadataBackend
├── layer_names
│   ├── layer.1.linear_attn
│   ├── layer.5.linear_attn
│   └── layer.9.linear_attn
├── kv_cache_spec
│   └── MambaSpec(...)
└── metadata_builders
    └── AscendGDNHostMetadataBuilder 实例
```

### 运行时由谁调用 builder

每个推理 step，ModelRunner 先创建通用的 `AscendCommonAttentionMetadata`，随后在 [model_runner.py:4029](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v1/model_runner.py:4029) 中取得 group 和 builder：

```python
attn_group = self.attn_groups[kv_cache_gid][attn_gid]
builder = attn_group.get_metadata_builder(ubid or 0)
```

随后调用：

```python
attn_metadata_i = builder.build(
    common_prefix_len=cascade_attn_prefix_len,
    common_attn_metadata=common_attn_metadata,
    **extra_attn_metadata_args,
)
```

见 [model_runner.py:4103](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v1/model_runner.py:4103)。完成后，把结果绑定到 group 的所有层：

```python
for layer_name in attn_group.layer_names:
    attn_metadata_dict[layer_name] = attn_metadata_i
```

见 [model_runner.py:4123](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v1/model_runner.py:4123)。

```mermaid
flowchart LR
    A["CommonAttentionMetadata<br/>当前 batch 通用描述"]
    B["AttentionGroup"]
    C["group.metadata_builders[ubatch_id]"]
    D["builder.build()"]
    E["GDNAttentionMetadata"]
    F1["layer.1"]
    F2["layer.5"]
    F3["layer.9"]

    A --> D
    B --> C
    C --> D
    D --> E
    E --> F1
    E --> F2
    E --> F3
```

### Kimi-K3 示例

Kimi-K3 模型层首先选择 backend：

```text
AscendKimiK3DeltaAttention.get_attn_backend()
    → AscendGDNHostMetadataBackend
```

证据见 [kimi_kda.py:254](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/kimi_kda.py:254)。假设多个 Kimi KDA 层具有相同 backend 和 KDA cache spec，它们会形成一个 group：

```python
AttentionGroup(
    backend=AscendGDNHostMetadataBackend,
    layer_names=[
        "model.layers.1.self_attn",
        "model.layers.4.self_attn",
        "model.layers.7.self_attn",
    ],
    kv_cache_spec=kda_spec,
    kv_cache_group_id=1,
)
```

因为模型类型是 `kimi_k3`，不会进入 GLM RecoverSSM 分支：

```text
AscendGDNHostMetadataBackend.get_builder_cls()
    → AscendGDNHostMetadataBuilder
```

于是 group 持有：

```text
AttentionGroup.metadata_builders[0]
    = AscendGDNHostMetadataBuilder(...)
```

假设当前 batch 有三个请求：

| 请求 | query length | 类型 |
| --- | ---: | --- |
| request 0 | 128 | prefill |
| request 1 | 1 | ordinary decode |
| request 2 | 6 | speculative verify，基础 token 加 5 个 draft token |

Builder 会根据 `query_start_loc`、draft counts 和 block table 生成类似：

```text
GDNAttentionMetadata
├── num_prefills
├── num_decodes
├── num_spec_decodes = 1
├── non_spec_token_indx
├── spec_token_indx
├── non_spec_prefill_metadata
└── spec_decode_metadata
```

普通 decode 与 speculative decode 混合时，普通 decode 还可能被重新归入能够处理 initial state 的 prefill 路径，具体逻辑见 [gdn_attn_builder.py:789](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:789)。

随后 group 中多个 KDA 层共享这份结构性 metadata。每层 forward 在 [kimi_kda.py:542](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/kimi_kda.py:542) 中按自己的 `self.prefix` 取出 metadata：

```python
attn_metadata = attn_metadata_raw[self.prefix]
```

这些 key 可以指向同一个 metadata 对象，但每层仍使用自己的 convolution state、recurrent state、投影权重、`A_log` 和 `dt_bias`。

### GLM5-Next 普通路径与 RecoverSSM 示例

#### 1. 普通 GLM 路径

GLM 层返回 `Glm5NextGDNHostMetadataBackend`，见 [glm5next/kda.py:402](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:402)。该类继承 `AscendGDNHostMetadataBackend`，同时额外声明 `supports_pcp() = True`。

若配置为：

```python
model_type = "glm5_next"
cache_config.use_replayssm = False
```

则关系为：

```text
Glm5NextLinearAttention
    ↓ get_attn_backend()
Glm5NextGDNHostMetadataBackend
    ↓ 继承 get_builder_cls()
AscendGDNHostMetadataBuilder
    ↓ 由 group 实例化
AttentionGroup.metadata_builders[0]
```

Kimi 与普通 GLM 可以返回同一个 builder，但 backend 类不同：

```text
Kimi backend：AscendGDNHostMetadataBackend
GLM backend： Glm5NextGDNHostMetadataBackend
```

这样框架可以识别 GLM backend 支持 PCP，而不会因为它与 Kimi 使用同一个 builder，就错误地让 Kimi 继承 GLM 的 PCP 能力声明。这也说明 backend 与 builder 并不是严格的一一对应关系。

#### 2. GLM RecoverSSM 路径

若配置变成：

```python
model_type = "glm5_next"
cache_config.use_replayssm = True
```

模型层和 `AttentionGroup` 使用的 backend 不变，仍然是 `Glm5NextGDNHostMetadataBackend`；改变的是 backend 返回的 builder：

```text
Glm5NextGDNHostMetadataBackend
    ↓ 继承 get_builder_cls()
AscendGDNHostMetadataBackend.get_builder_cls()
    ↓ 检查配置
AscendKDARecoverSSMMetadataBuilder
```

所以普通 GLM 与 RecoverSSM GLM 可以概括为：

```text
普通 GLM：
  backend = Glm5NextGDNHostMetadataBackend
  builder = AscendGDNHostMetadataBuilder

GLM RecoverSSM：
  backend = Glm5NextGDNHostMetadataBackend
  builder = AscendKDARecoverSSMMetadataBuilder
```

这说明 backend 更像一个稳定的后端入口，而 builder 是根据当前功能开关选择的具体 metadata 构造实现。

### 为什么不让模型层直接创建 builder

如果每个模型层都直接创建自己的 builder：

```python
self.metadata_builder = AscendGDNHostMetadataBuilder(...)
```

会产生以下问题。

#### 1. 重复计算

同一个 batch 的 `query_start_loc`、spec/non-spec partition、state indices、token reorder indices 和 chunk offsets 会被每个 KDA 层重复计算。如果模型有 20 个 KDA 层，就可能重复 20 次。

#### 2. 重复分配持久 buffer

每层都会分别持有 spec mask、state indices、query offsets 和 conv index buffers，但它们描述的是同一份 batch 结构，没有必要按层重复。

#### 3. 图捕获更复杂

图捕获要求部分输入 tensor 地址稳定。统一由 group 的 builder 管理，可以形成：

```text
一个 group
    → 一组稳定 metadata buffer
    → 多个 layer 顺序消费
```

#### 4. 缺少全局 KV cache 视角

框架还需要统一处理 KV cache group、block size、kernel block size、layer sharing 和 ubatching。这些属于 ModelRunner 和 cache manager 的全局视角，不适合由单个模型层独立决定。

### Backend 与 Attention Impl 的区别

普通 attention backend 往往还会提供 `get_impl_cls()`，因此完整架构有时是：

```text
Attention Backend
├── get_builder_cls()
│       └── 选择 metadata builder
└── get_impl_cls()
        └── 选择 attention kernel implementation
```

两条线分别负责：

```text
metadata 路径：
调度信息 → metadata builder → attention metadata

计算路径：
Q/K/V 或 GDN 投影 → attention impl/kernel → 输出
```

不过在当前 Ascend Kimi/GLM KDA 实现中，模型层本身包含了较多 KDA forward 分派逻辑，例如：

- Kimi：[kimi_kda.py:542](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/kimi_kda.py:542)；
- GLM：[glm5next/kda.py:474](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:474)。

因此，这里的 backend 最关键的职责集中在选择 metadata builder，以及声明 SSM、PCP、CUDAGraph 等后端能力；真正的 KDA 计算分派仍发生在模型层 `_forward()` 及其调用的 NPU 算子中。

### 最终关系总结

可以把三者类比成施工组织：

| vLLM 对象 | 类比 | 职责 |
| --- | --- | --- |
| Attention Backend | 施工方案 | 决定采用哪种后端能力和哪类规划器 |
| Metadata Builder | 工程规划器 | 根据当前材料和运行状态生成施工清单 |
| `AttentionGroup` | 施工项目组 | 绑定一批采用同一方案、同一资源布局的层 |
| Attention Metadata | 当前施工清单 | 记录本 step 哪些请求走哪条路径、使用哪些缓存位置 |
| Attention/KDA forward | 实际施工 | 根据 metadata 调用具体算子 |

最终代码关系可以总结为：

```text
多个 ModelLayer
    │
    │ get_attn_backend()
    ▼
一个 Attention Backend 类
    │
    │ 参与 AttentionGroup 分组
    ▼
AttentionGroup
    ├── backend
    ├── layer_names
    ├── kv_cache_spec
    └── metadata_builders
            ▲
            │ backend.get_builder_cls()
            │ 然后实例化
            │
      Metadata Builder 实例
            │
            │ 每个 step 执行 build()
            ▼
      Attention Metadata
            │
            │ 按 layer_name 放入 forward context
            ▼
      group 中各模型层依次消费
```

最关键的数量关系是：

```text
一个 AttentionGroup
    = 一个 backend 类
    + 一个兼容的 KV-cache spec
    + 一组 layer_names
    + 一个或多个 builder 实例

一个 builder 实例
    = 跨 step 复用的配置和缓冲区

一次 builder.build()
    = 产生或更新一个 step 的 metadata

一个 step 的 group metadata
    = 可被该 group 中多个层共享
```

所以，`AttentionGroup` 是三者关系中的连接点：向上连接模型层和 KV-cache 分组，横向绑定 backend，向下持有 metadata builder，并在运行时让 builder 生成的 metadata 被组内各层共同消费。

## 问题：为什么 GLM RecoverSSM 只允许 `MooncakeConnectorV2` 和 `MooncakePullConnector`？

### 先给结论

当前 vLLM-Ascend 对 GLM RecoverSSM 的限制是：未配置 KV transfer connector 时可以正常使用；一旦配置了 KV transfer，connector 名称只能是 `MooncakeConnectorV2` 或 `MooncakePullConnector`。校验代码位于 [recoverssm_config.py:37](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_config.py:37)：

```python
if transfer is not None and transfer.kv_connector not in (
    "MooncakeConnectorV2",
    "MooncakePullConnector",
):
    raise ValueError(...)
```

这里的根本原因不是“Mooncake”这个名字本身，而是当前只有这套 Mooncake V2/Pull 实现同时具备并验证了以下能力：

1. 把一个有状态层的 cache 描述为**多个异构 tensor**，逐个发布地址、shape、stride、长度和 block scale；
2. 按 `MambaSpec.shapes` 和 `MambaSpec.dtypes` 的完整列表传输，而不是假定永远只有 `conv_state` 与 `ssm_state` 两个 tensor；
3. 理解 RecoverSSM 的“一个 checkpoint state page + 临时 correction/key-gate record”布局；
4. 在 P/D 分离时，为有状态模型保留正确的状态边界，并让 Decode 端重新执行最后一个 prompt token；
5. 在传输期间保持生产端 block 存活，并由消费端同步执行 Mooncake `READ`、汇总成功或失败状态。

因此，这个白名单实际是在声明一个端到端的数据布局与生命周期契约：

```text
RecoverSSM state-page 语义
        +
多 tensor 元数据协议
        +
checkpoint block 选择
        +
P/D 状态边界处理
        +
传输完成与 block 生命周期
        ↓
当前只有 Mooncake V2/Pull 路径完成并测试了这一组合
```

### 两个名称实际上指向同一套 Pull 实现

`MooncakeConnectorV2` 与 `MooncakePullConnector` 并不是两个彼此独立的传输算法。注册表在 [kv_transfer/__init__.py:91](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/__init__.py:91) 到 [kv_transfer/__init__.py:101](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/__init__.py:101) 中把两个名字分别注册为：

```text
MooncakeConnectorV2  → MooncakeConnector
MooncakePullConnector → MooncakePullConnector
```

而在 [mooncake/connector.py:239](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py:239) 定义了真正的 `MooncakePullConnector`；文件末尾 [mooncake/connector.py:271](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py:271) 又建立别名：

```python
MooncakeConnector = MooncakePullConnector
```

所以，两种配置名最终进入的是同一套 scheduler/worker 体系：

```text
kv_connector="MooncakeConnectorV2"
                 ┐
                 ├─→ MooncakePullConnector
kv_connector="MooncakePullConnector"
                 ┘       ├─ MooncakePullConnectorScheduler
                         └─ MooncakePullConnectorWorker
```

保留两个名称主要是为了配置兼容性和命名演进，不表示 RecoverSSM 依赖两种不同协议。

### RecoverSSM 需要传输的不是普通 KV cache

普通 Transformer attention 的远端 cache 通常可以按 K/V page 理解；GLM KDA RecoverSSM 保存的是递归状态及验证记录。GLM 层在 [glm5next/kda.py:209](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:209) 到 [glm5next/kda.py:235](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:235) 先取得基础 KDA state 的 dtype/shape，再在启用 RecoverSSM 时追加两类记录：

```text
一个 GLM KDA RecoverSSM state page
├── 0. convolution state
├── 1. recurrent checkpoint state
├── 2. correction record
└── 3. key/gate record
```

上游 shape 计算位于 [mamba_utils.py:305](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:305) 到 [mamba_utils.py:349](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:349)，record dtype 的追加位于 [mamba_utils.py:152](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:152) 到 [mamba_utils.py:158](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:158)。其抽象结构可写成：

| 序号 | tensor | 典型 shape | dtype | 作用 |
| ---: | --- | --- | --- | --- |
| 0 | convolution state | 与投影宽度、卷积窗口相关 | activation dtype | 保存短卷积历史 |
| 1 | recurrent checkpoint | `[H_local, D, D]` | state dtype | speculative verify 的起始已提交状态 |
| 2 | correction record | `[H_local, T_spec+1, D]` | FP32 | 记录候选 token 对递归状态的校正量 |
| 3 | key/gate record | `[H_local, T_spec+1, 2D]` | activation dtype | 记录重建 accepted state 所需的 key 与 gate 信息 |

例如，本 rank 有 8 个 local head，`head_dim=128`，并配置 4 个 speculative token，则 verify 窗口最多包含“1 个基础 token + 4 个 draft token”，即 5 个位置。忽略卷积维度的具体模型差异时，后三类 tensor 形状为：

```text
recurrent checkpoint : [8, 128, 128]
correction record     : [8,   5, 128]  FP32
key/gate record       : [8,   5, 256]
```

verify kernel 在 [glm5next/kda.py:630](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:630) 到 [glm5next/kda.py:645](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:645) 中取得 `correction_cache` 和 `kg_cache`，再调用 `kda_recoverssm_verify`。这说明后两者不是装饰性的 metadata，而是 speculative verify/commit 数据流中的真实 cache tensor。

### 为什么 RecoverSSM 只分配一个 state page

普通 speculative SSM 可能为基础状态和各个 draft 位置分配多个 state block；RecoverSSM 的目标正是避免为每个 draft token 保存完整的 `D × D` 递归状态。它只保留一个完整 checkpoint，再用较小的 correction/key-gate record 描述候选窗口。

上游 `MambaSpec` 构造逻辑位于 [abstract.py:65](D:/Code/vllm-github/vllm/model_executor/layers/mamba/abstract.py:65) 到 [abstract.py:83](D:/Code/vllm-github/vllm/model_executor/layers/mamba/abstract.py:83)。启用 `use_replayssm` 时：

```python
num_speculative_blocks = 0
```

因此，RecoverSSM 的 block 关系是：

```text
普通 speculative SSM：
  [committed checkpoint] [draft state 1] ... [draft state N]

RecoverSSM：
  [唯一 state page]
      ├── checkpoint
      ├── correction record slots
      └── key/gate record slots
```

Mooncake scheduler 在 [base_scheduler.py:167](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py:167) 到 [base_scheduler.py:177](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py:177) 读取 `num_speculative_blocks`：普通 speculative SSM 会裁掉末尾 scratch blocks；RecoverSSM 的值为 0，所以唯一 state page 被完整保留用于传输。

Pull worker 在 [pull_worker.py:894](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:894) 到 [pull_worker.py:901](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:901) 通过下式选择 checkpoint block：

```python
local_group_block_ids[-spec.num_speculative_blocks - 1]
```

代入两种情况：

```text
普通 spec：num_speculative_blocks=N
  → 取倒数第 N+1 个 block，即 scratch blocks 之前的 checkpoint

RecoverSSM：num_speculative_blocks=0
  → 取最后一个 block，即唯一的 state page
```

### Mooncake V2 如何描述并传输四类 state tensor

Mooncake V2/Pull worker 注册 cache 时，不把一个 layer 简化为一个连续地址。它在 [base_worker.py:278](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py:278) 到 [base_worker.py:345](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py:345) 逐 layer、逐 cache tensor 收集：

```text
base address
block stride
block byte length
block shape
block size scale
```

这些字段被写入 [metadata.py:16](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/metadata.py:16) 到 [metadata.py:35](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/metadata.py:35) 定义的握手 metadata。于是发送端与接收端可以分别拥有不同的物理基址和 stride，但仍能按相同的逻辑 cache 序号匹配四类 tensor。

Pull worker 随后在 [pull_worker.py:953](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:953) 到 [pull_worker.py:975](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:975) 先校验：

```text
本地地址数量
= 远端地址数量
= 本地 shape 数量
= 远端 shape 数量
= spec.dtypes 数量
```

然后执行：

```python
for cache_index, dtype in enumerate(spec.dtypes):
    # 读取该 tensor 的 local/remote base、stride、shape、length
    # 生成该 tensor 对应的 Mooncake READ 地址
```

对于 TP 配置相同、shape 相同的常见情况，它在 [pull_worker.py:977](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:977) 到 [pull_worker.py:984](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:984) 直接传输整个 tensor block slice；最终地址生成发生在 [pull_worker.py:1093](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1093) 到 [pull_worker.py:1100](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1100)。

这套循环没有把 cache 数量写死为 2，所以同一协议既可处理传统 `(conv_state, ssm_state)`，也可处理 RecoverSSM 的四 tensor state page。

### P/D 分离下最后一个 prompt token 为什么要留给 Decode 端

SSM/KDA 与普通 KV attention 的一个关键区别是：状态是按 token 递推更新的。如果 Prefill 端已经执行了最后一个 prompt token，并把更新后的状态 `h(N)` 传给 Decode 端，而 Decode 端为了产生首个生成 token 的 logits 又执行一次这个 prompt token，那么同一个 token 会被递推两次，状态就会错误地变成“从 `h(N)` 再更新一次”。

因此 Mooncake scheduler 会先识别 stateful/Mamba cache group，相关检测见 [base_scheduler.py:127](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py:127) 到 [base_scheduler.py:135](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py:135)；随后在 [base_scheduler.py:188](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py:188) 到 [base_scheduler.py:215](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py:215) 把生产端实际计算/传输边界截到最后一个 prompt token 之前。

设 prompt 为 `x₁, x₂, …, xₙ`，正确边界是：

```text
Prefill 端：执行 x₁ ... xₙ₋₁，得到 hₙ₋₁
                         │
                         └── 传输 hₙ₋₁
                                      │
Decode 端：                            └── 从 hₙ₋₁ 执行 xₙ
                                               ↓
                                      得到 hₙ 和首轮 logits
```

这样既避免 `xₙ` 重复更新递归状态，也保证 Decode 端拥有一个真实 token 来计算 logits 和执行采样。该要求并非 RecoverSSM 独有，但 RecoverSSM 属于 stateful KDA，因此必须服从同一边界协议。

### 为什么旧 Mooncake Connector 没有进入白名单

旧 `MooncakeConnectorV1` 的 Mamba state 传输路径在 [mooncake_connector.py:1232](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py:1232) 到 [mooncake_connector.py:1255](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py:1255) 中直接解包前两个地址和 stride：

```python
local_conv_stride, local_ssm_stride = block_stride[:2]
remote_conv_stride, remote_ssm_stride = remote_block_stride[:2]
```

后续地址列表也只加入 conv 与 SSM state。`MooncakeHybridConnector` 的相应逻辑在 [mooncake_hybrid_connector.py:1708](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py:1708) 到 [mooncake_hybrid_connector.py:1720](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py:1720)，同样显式读取 `dtypes[0]`、`dtypes[1]` 与 `shapes[0]`、`shapes[1]`。

这与 V2/Pull 的差异可以总结为：

| 能力 | 旧 Connector 的 Mamba 路径 | Mooncake V2/Pull |
| --- | --- | --- |
| cache tensor 数量 | 代码固定关注前两个 | 遍历 `len(spec.dtypes)` |
| shape/stride 描述 | 以 conv/SSM 专用逻辑为主 | 每 tensor 独立发布与校验 |
| RecoverSSM 四 tensor page | 没有完整通用契约 | 有显式四 tensor 单测 |
| checkpoint block 选择 | 旧专用流程 | 理解 `num_speculative_blocks=0` |
| 当前配置验证 | 不在白名单 | 在白名单 |

这里需要保留一个准确性限定：在某个很窄的“全新 Prefill → Decode”交接场景中，持久语义可能主要依赖 conv state 与 recurrent checkpoint，临时 correction/key-gate record 可能会在 Decode 端下一次 verify 时被覆盖。因此，不能仅凭旧实现只传两个 tensor，就断言它在所有单一场景下必然立刻产生错误。

真正能够由源码确认的是：旧 connector 没有实现“按 `spec.dtypes` 完整枚举并传输 RecoverSSM 四类 tensor”的通用协议，也没有当前代码中的 RecoverSSM 专项测试覆盖。它因而不能满足 vLLM-Ascend 当前声明和验证过的完整生命周期契约，所以没有进入白名单。类似地，`AscendStoreConnector` 当前也没有这套已声明、已验证的端到端契约；这并不表示它在理论上永远无法扩展支持 RecoverSSM。

### 一次完整传输的执行过程

下面用“GLM RecoverSSM + P/D 分离 + 4 个 speculative token”串起整个过程：

```mermaid
sequenceDiagram
    participant PS as P-side Scheduler
    participant PW as P-side Worker/Cache
    participant DS as D-side Scheduler
    participant DW as MooncakePullWorker
    participant KDA as GLM KDA Verify/Commit

    PS->>PS: 识别 stateful KDA group
    PS->>PS: prompt 传输边界截到最后一个 token 之前
    PS->>PW: 执行前 N-1 个 prompt token
    PW->>PW: 形成 conv + checkpoint + record tensors
    PW->>PW: 发布每个 tensor 的 base/stride/shape/length
    PS-->>DS: 发送远端 block 与握手 metadata
    DS->>DW: 为本地请求选择唯一 checkpoint state page
    DW->>DW: 校验本地/远端 tensor 数量等于 spec.dtypes 数量
    loop 四类 cache tensor
        DW->>PW: Mooncake READ(remote address → local address)
    end
    DW-->>DS: 汇总传输完成或失败
    DS->>KDA: 从传入的 h(N-1) 执行最后一个 prompt token
    KDA->>KDA: 下一轮 verify 写 correction/key-gate records
    KDA->>KDA: 仅按 accepted prefix 提交 recurrent state
```

逐步解释如下：

1. **配置阶段**：`validate_glm_recoverssm()` 接受 `MooncakeConnectorV2` 或 `MooncakePullConnector`，并拒绝尚未适配的 connector。
2. **生产端调度阶段**：scheduler 识别这是 stateful cache group，把最后一个 prompt token 留给 Decode 端。
3. **生产端 cache 注册阶段**：worker 按 layer 遍历四个 cache tensor，发布它们各自的基址、stride、shape、长度和 scale。
4. **握手阶段**：消费端取得远端 cache metadata，建立本地 layer 与远端 layer、cache index 与 cache index 的对应关系。
5. **block 选择阶段**：因为 RecoverSSM 的 `num_speculative_blocks=0`，pull worker 选择最后一个、也是唯一一个 state page。
6. **协议校验阶段**：worker 检查地址、shape、stride 与 dtype 列表长度一致，防止发送端和接收端对 state page 的解释不同。
7. **数据搬运阶段**：worker 对 cache index 0、1、2、3 分别生成地址并提交 Mooncake `READ`，而不是只搬 conv/checkpoint。
8. **生命周期阶段**：生产端 block 在传输完成前不能释放；消费端等待 transfer future，汇总任何失败并反馈给 scheduler。生产端保持 block 的逻辑位于 [pull_scheduler.py:673](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:673) 到 [pull_scheduler.py:711](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:711)，消费端完成/失败汇总位于 [pull_worker.py:527](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:527) 到 [pull_worker.py:607](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:607)，同步 `READ` 与完成上报位于 [pull_worker.py:1403](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1403) 到 [pull_worker.py:1421](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py:1421)。
9. **Decode/verify 阶段**：Decode 端从收到的 checkpoint 边界重新执行最后一个 prompt token；后续 speculative verify 写入 correction/key-gate record，并仅把 accepted prefix 折叠进 committed recurrent state。

### 测试证据与结论边界

配置白名单的单元测试位于 [test_glm5next_recoverssm_config.py:39](D:/Code/vllm-ascend/vllm-ascend/tests/ut/models/test_glm5next_recoverssm_config.py:39) 到 [test_glm5next_recoverssm_config.py:47](D:/Code/vllm-ascend/vllm-ascend/tests/ut/models/test_glm5next_recoverssm_config.py:47)，它明确覆盖：

```text
None
MooncakeConnectorV2
MooncakePullConnector
```

同一文件 [test_glm5next_recoverssm_config.py:58](D:/Code/vllm-ascend/vllm-ascend/tests/ut/models/test_glm5next_recoverssm_config.py:58) 到 [test_glm5next_recoverssm_config.py:73](D:/Code/vllm-ascend/vllm-ascend/tests/ut/models/test_glm5next_recoverssm_config.py:73) 还验证了不支持的 connector 会被拒绝。

Mooncake V2/Pull 对多 tensor RecoverSSM cache 的专项测试位于 [test_pull_worker.py:934](D:/Code/vllm-ascend/vllm-ascend/tests/ut/kv_offload/mooncake_v2/test_pull_worker.py:934) 到 [test_pull_worker.py:995](D:/Code/vllm-ascend/vllm-ascend/tests/ut/kv_offload/mooncake_v2/test_pull_worker.py:995)。测试在 `recoverssm=True` 时，从两个基础 tensor 扩展为四个 tensor：

```python
shapes += [(2, 6, 4), (2, 6, 8)]
dtypes += (torch.float32, torch.float16)
```

checkpoint block 选择还由 [test_pull_worker.py:699](D:/Code/vllm-ascend/vllm-ascend/tests/ut/kv_offload/mooncake_v2/test_pull_worker.py:699) 到 [test_pull_worker.py:727](D:/Code/vllm-ascend/vllm-ascend/tests/ut/kv_offload/mooncake_v2/test_pull_worker.py:727) 覆盖；scheduler 对 RecoverSSM 不裁剪唯一 state page 的行为由 [test_base_scheduler.py:196](D:/Code/vllm-ascend/vllm-ascend/tests/ut/kv_offload/mooncake_v2/test_base_scheduler.py:196) 到 [test_base_scheduler.py:204](D:/Code/vllm-ascend/vllm-ascend/tests/ut/kv_offload/mooncake_v2/test_base_scheduler.py:204) 覆盖。

最终应把证据强度分成三层：

| 层次 | 当前能够确认的结论 |
| --- | --- |
| 静态源码 | Mooncake V2/Pull 具备逐 tensor 元数据、四 tensor 循环、checkpoint page 选择和 stateful P/D 边界处理 |
| 单元测试 | 白名单、四 tensor 地址生成、checkpoint 选择和 state-page 裁剪行为有专项测试源码 |
| 真实运行 | 当前分析没有执行“GLM RecoverSSM + 双实例 P/D + Mooncake”的完整 NPU 端到端传输与数值一致性测试 |

因此，最严谨的表述是：**在当前代码基线中，Mooncake V2/Pull 是唯一被实现并通过专项单元测试表达为满足 GLM RecoverSSM 传输契约的 connector；两个允许名称最终指向同一个 Pull 实现。其他 connector 并非理论上永远不能支持，而是当前缺少等价的四 tensor state-page 协议、生命周期适配和验证证据。**

<a id="mamba-cache-mode-align"></a>

## 问题：`mamba_cache_mode="align"` 意味着什么？

> 本节代码基线仍为：vLLM-Ascend `e5d54295a33907f95baff8fb6f822d5b8df071be`，上游 vLLM `af025e8c1ae311ce2b0f7abf505c752192cb9c44`。以下结论来自静态源码追踪，没有在本节额外执行 KDA RecoverSSM 的端到端 NPU 数值测试。

<a id="align-核心结论"></a>

### 核心结论：align 对齐的是什么

`mamba_cache_mode="align"` 的核心含义是：

> **把 Mamba、GDN、KDA 这一类递归模型的 recurrent state checkpoint，与 vLLM 的逻辑 cache block 边界对齐。**

这里的 `align` 不是 tensor 的内存地址对齐、字节对齐，也不是说矩阵维度必须是 16 或 32 的倍数。它对齐的是两个逻辑坐标：

1. 请求已经完成计算的 token 数；
2. 保存该请求递归状态的 state page/block 编号。

如果 `mamba_block_size=B`，那么 align 模式期望在完成第

$$
B,\ 2B,\ 3B,\ \ldots
$$

个 token 后留下可复用 checkpoint。以 `B=128` 为例，保存的是
\(S_{128}\)、\(S_{256}\)、\(S_{384}\) 等状态，而不是任意位置上的
\(S_{173}\) 或 \(S_{299}\)。

因此可以先把它记成一句话：

$$
\text{state page }p
\quad\Longleftrightarrow\quad
S_{(p+1)B}.
$$

这条等式是理解 prefix caching、chunked prefill、state 恢复以及 RecoverSSM commit 目标位置的共同基础。

<a id="align-为什么需要对齐"></a>

### 为什么递归状态必须在 block 边界对齐

普通全注意力为每个 token 保存一组 KV。命中长度为 \(L\) 的 prefix 后，可以直接读取前 \(L\) 个 token 对应的 KV block。递归模型不同，它通常维护一个被每个 token 持续更新的固定大小状态：

$$
S_t=F(S_{t-1},x_t).
$$

KDA/Gated DeltaNet 的核心更新虽然实现细节更复杂，但可以粗略理解成：

$$
S_t
=
\alpha_t S_{t-1}
+
\beta_t
\left(
v_t-\alpha_t S_{t-1}k_t
\right)k_t^\mathsf{T}.
$$

这意味着 \(S_{300}\) 已经把前 300 个 token 的历史折叠进一个状态，无法像普通 KV cache 那样，从这个 tensor 中“截取前 256 个 token”。如果希望复用一个 256-token 的公共前缀，就必须事先保存精确的 \(S_{256}\)。

align 模式因此采用规则化 checkpoint：

```text
token 1 ... 128   -> state page 0 保存 S_128
token 129 ... 256 -> state page 1 保存 S_256
token 257 ... 384 -> state page 2 保存 S_384
```

这样 Scheduler 的 block table、prefix-cache 命中长度和 Model Runner 恢复的 recurrent state 才能使用同一套 block 坐标。如果 checkpoint 可以落在任意 token 位置，则仅凭 block id 无法判断一个 page 究竟代表 \(S_{255}\)、\(S_{256}\) 还是 \(S_{257}\)。

<a id="align-state-page-不变量"></a>

### align 模式的 state page 不变量

上游 Scheduler 在 [scheduler.py:502](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:502) 到 [scheduler.py:506](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:506) 直接写明了 align 模式下的语义：

> state slot \(p\) 保存执行完 \((p+1)\times\text{block_size}\) 个 token 后的状态。

设 block size 为 \(B\)，则：

| state page \(p\) | 表示的 token 进度 | page 中的状态 |
| ---: | ---: | --- |
| 0 | \(B\) | \(S_B\) |
| 1 | \(2B\) | \(S_{2B}\) |
| 2 | \(3B\) | \(S_{3B}\) |
| \(p\) | \((p+1)B\) | \(S_{(p+1)B}\) |

注意这里存在一个容易混淆的“减一”关系。已计算 token 数为 \(N\) 且 \(N>0\) 时，对应 checkpoint page 通常是：

$$
p=\left\lfloor\frac{N-1}{B}\right\rfloor.
$$

当 \(N=128\)、\(B=128\) 时得到 \(p=0\)，而不是 1。因为 page 0 本身代表第一个 128-token 区间结束后的状态。

<a id="align-state-page-vs-kv-block"></a>

### Mamba state page 与普通 KV block 的区别

上游在 [kv_cache_interface.py:1034](D:/Code/vllm-github/vllm/v1/kv_cache_interface.py:1034) 到 [kv_cache_interface.py:1048](D:/Code/vllm-github/vllm/v1/kv_cache_interface.py:1048) 定义 `MambaSpec`。它虽然沿用了 block/page 抽象，但一个 Mamba state page 的含义并不是“连续 \(B\) 个 token 的 \(B\) 份状态”，而是：

> **在一个 block 边界上保存的一份完整 recurrent-state snapshot。**

| 属性 | Attention KV block | Mamba/KDA state page |
| --- | --- | --- |
| page 的内容 | \(B\) 个 token 的 K/V | 一个边界上的完整 recurrent state |
| 能否按 token 截取 | 可以按 slot 定位 token KV | 通常不可以从 \(S_t\) 反推出 \(S_{t-1}\) |
| block size 的作用 | 一页容纳多少 token KV | 多久保存一次 state checkpoint |
| prefix 命中后恢复什么 | 多个 KV pages | 命中边界的一份 state snapshot |

`MambaSpec.state_content_size_bytes` 在 [kv_cache_interface.py:1050](D:/Code/vllm-github/vllm/v1/kv_cache_interface.py:1050) 到 [kv_cache_interface.py:1055](D:/Code/vllm-github/vllm/v1/kv_cache_interface.py:1055) 计算一份 state snapshot 的实际内容大小；block table 宽度的计算位于 [kv_cache_interface.py:1084](D:/Code/vllm-github/vllm/v1/kv_cache_interface.py:1084) 到 [kv_cache_interface.py:1094](D:/Code/vllm-github/vllm/v1/kv_cache_interface.py:1094)，活跃内存估算位于 [kv_cache_interface.py:1076](D:/Code/vllm-github/vllm/v1/kv_cache_interface.py:1076) 到 [kv_cache_interface.py:1082](D:/Code/vllm-github/vllm/v1/kv_cache_interface.py:1082)。

所以，`mamba_block_size=128` 不是“一个 Mamba page 内存了 128 份 recurrent state”，而是“每完成 128 个 token，形成一个可寻址 checkpoint 边界”。

<a id="align-配置入口"></a>

### 配置如何进入 align 模式

上游模型配置在 [config.py:711](D:/Code/vllm-github/vllm/model_executor/models/config.py:711) 到 [config.py:727](D:/Code/vllm-github/vllm/model_executor/models/config.py:727) 建立 prefix caching 与 align 的联系：

1. 启用 prefix caching；
2. 模型包含需要 Mamba/SSM state cache 的层；
3. 使用 chunked prefill，使执行边界能够停在 state block 边界；
4. 将 `mamba_cache_mode` 设为 `"align"`。

未进入这一条件时，配置会在 [config.py:728](D:/Code/vllm-github/vllm/model_executor/models/config.py:728) 到 [config.py:735](D:/Code/vllm-github/vllm/model_executor/models/config.py:735) 走 `"none"` 路径。

所以，`--enable-prefix-caching` 与 align 的关系不是“这个命令行选项本身就是 align metadata”，而是：

```text
--enable-prefix-caching
        |
        v
模型配置决定是否需要可复用的 SSM checkpoint
        |
        v
mamba_cache_mode = "align"
        |
        v
Scheduler + V2 Model Runner 遵守 block-boundary state 语义
```

命令行开关是触发条件之一；align 才是 state cache 在运行时采用的具体组织模式。

<a id="align-scheduler-切分"></a>

### Scheduler 如何按 block 边界切分 Prefill

align 模式不能只改变 cache 的名字，还必须约束一次调度实际执行到哪里。Scheduler 的入口判断位于 [scheduler.py:375](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:375) 到 [scheduler.py:379](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:379)，对齐处理的调用位于 [scheduler.py:723](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:723) 到 [scheduler.py:727](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:727)。

具体计算在 [scheduler.py:507](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:507) 到 [scheduler.py:516](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:516) 中完成，随后在 [scheduler.py:538](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:538) 到 [scheduler.py:556](D:/Code/vllm-github/vllm/v1/core/sched/scheduler.py:556) 选择本轮可以停止的位置。

以 prompt 长度 300、`B=128` 为例，理想化的 chunked-prefill 进度是：

```text
第 1 轮：执行 token [0, 128)   -> 得到并保存 S_128
第 2 轮：执行 token [128, 256) -> 得到并保存 S_256
第 3 轮：执行 token [256, 300) -> 得到当前运行态 S_300
```

前两轮恰好结束在 block 边界，因此能形成稳定的 prefix-cache checkpoint。最后 44 个 token 不足一个完整 block；不能把 \(S_{300}\) 自动等同于 page 2 上的标准 \(S_{384}\)。Scheduler 这样切分不是为了算子 tile 对齐，而是为了保证“逻辑 block id → 精确 token 历史状态”的映射不会漂移。

<a id="align-v2-model-runner"></a>

### V2 Model Runner 如何恢复和保存 state

Scheduler 决定逻辑边界，真正把 cache page 搬到本轮运行槽位的是 V2 Model Runner 的 model-state 层。

`MambaHybridModelState` 在 [mamba_hybrid.py:89](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:89) 到 [mamba_hybrid.py:107](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:107) 建立运行所需的持久 buffer。新请求进入 batch 时，[mamba_hybrid.py:112](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:112) 到 [mamba_hybrid.py:125](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:125) 使用：

$$
\text{state_page_idx}
=
\left\lfloor
\frac{\text{num_computed_tokens}-1}{\text{mamba_block_size}}
\right\rfloor
$$

定位初始 state page。

V2 Model Runner 在准备 attention metadata 前先执行 model-state preprocess。调用顺序位于 [model_runner.py:1814](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1814) 到 [model_runner.py:1827](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1827)，随后才在 [model_runner.py:1917](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1917) 到 [model_runner.py:1928](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1928) 准备 backend metadata。

```text
SchedulerOutput
  -> 按 num_computed_tokens 找到命中的 state page
  -> 从持久 cache page 取出 checkpoint
  -> 搬入当前 batch/request 的运行槽位
  -> 构造本轮 query 与 state-slot 映射
  -> backend metadata builder 构造 KDA/GDN metadata
  -> 模型层逐 token 或逐 chunk 更新运行态
  -> postprocess 把应持久化的边界状态写回目标 page
```

通用 state 搬运 kernel 位于 [mamba_utils.py:503](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:503) 到 [mamba_utils.py:545](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:545)，`MambaHybridModelState` 对它的调用位于 [mamba_hybrid.py:202](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:202) 到 [mamba_hybrid.py:228](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:228)。

这说明 align 不是 metadata builder 单独完成的功能，而是横跨 Scheduler、block table、model state、搬运 kernel、backend metadata 和执行后的写回。

<a id="align-metadata-两层含义"></a>

### align metadata 的两层含义

源码语境中的“align metadata”至少有两层，不能混为一个概念。

第一层是通用 Mamba state-slot 对齐信息。V2 model state 在 [mamba_hybrid.py:304](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:304) 到 [mamba_hybrid.py:318](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:318) 计算对齐索引并注入 backend metadata。底层索引计算位于 [mamba_utils.py:59](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:59) 到 [mamba_utils.py:81](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:81)。

对一个已处理长度为 \(L\) 的请求，第一个相关 state slot 可概括为：

$$
\text{first_slot}
=
\left\lfloor
\frac{L-1}{B}
\right\rfloor.
$$

第二层是具体 KDA/RecoverSSM backend 对这些索引的解释：哪些 request 是 speculative decode、每个请求产生多少候选状态、被接受的 candidate 应写入哪个 state page。Kimi-K3 builder 在 [kda_metadata.py:370](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:370) 到 [kda_metadata.py:390](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:390) 消费 model state 提供的对齐信息。

```text
通用 align metadata
    = token 进度 / block table / state-slot 的映射

KDA RecoverSSM align metadata
    = 在上述映射之上，再描述 speculative candidate
      与最终 accepted state 的提交位置
```

<a id="align-recoverssm-metadata"></a>

### RecoverSSM 为什么还需要额外的 align metadata

普通 decode 每次通常只推进一个 token，状态写回目标比较直接。RecoverSSM 一次 verify 会临时计算多个 speculative token 对应的候选状态，随后 sampler 只接受其中一个前缀长度。因此它还要回答：

1. 哪个候选状态代表最终接受前缀？
2. 这个候选状态应提交到哪个对齐 state page？

上游用 `KDARecoverSSMAlignMetadata` 表达这层信息，其定义位于 [kda_metadata.py:245](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:245) 到 [kda_metadata.py:257](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:257)，构造位于 [kda_metadata.py:666](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:666) 到 [kda_metadata.py:681](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:681)。

verify 后，commit 路径在 [kda_metadata.py:271](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:271) 到 [kda_metadata.py:290](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:290) 把接受结果与对齐目标传给 state 提交逻辑；V2 model-state postprocess 位于 [mamba_hybrid.py:350](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:350) 到 [mamba_hybrid.py:402](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:402)。

| 信息 | 回答的问题 |
| --- | --- |
| RecoverSSM accepted length/state index | 多个候选状态中最终接受哪一个 |
| align state-slot/block index | 被接受的状态应该落到哪个持久 page |

即：RecoverSSM 决定“提交哪一个状态”，align metadata 决定“把它提交到哪里”。

<a id="align-完整示例"></a>

### 完整示例：300-token Prompt 与 2 个 speculative token

设 `mamba_block_size=128`，prompt 长度为 300，下一轮 draft 提供 2 个 speculative token，再加 1 个正常 target token，共有 3 个候选推进位置。

| 执行进度 | 标准 state page | 说明 |
| ---: | ---: | --- |
| 128 | 0 | 保存 \(S_{128}\) |
| 256 | 1 | 保存 \(S_{256}\) |
| 300 | 非完整边界运行态 | 当前 request state 为 \(S_{300}\) |

根据

$$
\left\lfloor\frac{300-1}{128}\right\rfloor=2,
$$

当前请求接下来涉及的首个逻辑 state slot 是 2。若为三个候选推进位置准备槽位，对齐索引可抽象为 `[2, 3, 4]`。这并不表示此时已经存在 \(S_{384}\)、\(S_{512}\)、\(S_{640}\) 三个合法 checkpoint，而是为本轮候选状态准备逻辑目标/暂存映射；最终只有 accepted prefix 对应的 candidate 进入 commit。

```mermaid
flowchart LR
    A["Scheduler<br/>按 128-token 边界切 Prefill"]
    B["Block table<br/>page 0=S128, page 1=S256"]
    C["V2 MambaHybridModelState<br/>恢复 checkpoint/当前运行态"]
    D["aligned state-slot indices<br/>首槽 floor((300-1)/128)=2"]
    E["KDA builder<br/>RecoverSSM align metadata"]
    F["Verify 3 个候选位置"]
    G["Sampler 得到 accepted length"]
    H["Postprocess/commit<br/>选择 candidate 并写入目标 page"]

    A --> B --> C --> D --> E --> F --> G --> H
```

多 cache group、多 request 时，对齐索引通常还需要同时表达 group、request 与 state slot，可概括为：

$$
[\text{num_mamba_groups},\ \text{num_requests},\ \text{num_state_slots}].
$$

具体 shape 会随 builder、graph padding 与 speculative 配置变化，不能把这个概括误当成所有路径都固定不变的 ABI。

<a id="align-vs-none"></a>

### align 与 none 的区别

| 维度 | `mamba_cache_mode="align"` | `mamba_cache_mode="none"` |
| --- | --- | --- |
| state 与 cache block | 建立规则化边界映射 | 不建立 prefix-cache 所需的边界映射 |
| Scheduler | 考虑 state block 对齐停止点 | 不执行这套对齐切分 |
| Prefix caching | 提供可复用 state checkpoint 基础 | 通常不能按 block 命中并恢复 recurrent state |
| V2 model state | 计算并传递 aligned state-slot | 不走同一套对齐 metadata |
| RecoverSSM | 可将 accepted candidate 对齐提交到 page | 采用非 prefix-cache 的当前运行态/专用语义 |
| 代价 | 额外 state pages、block table、搬运和写回 | 管理较简单，但失去此类 prefix 复用能力 |

`none` 并不等于“不使用 Mamba/KDA state”。模型仍必须维护当前请求的 recurrent state，否则不能继续 decode。它表示的是：**不使用 align 模式那套按 cache block 边界保存、寻址和复用 state checkpoint 的机制。**

<a id="align-ascend-支持边界"></a>

### vLLM-Ascend 当前支持边界

需要把“通用 GDN 路径知道 align 模式”与“GLM KDA RecoverSSM 已支持 prefix caching + align”分开。

vLLM-Ascend 的通用 GDN metadata builder 会读取 `mamba_cache_mode`，并取得对应 block-table tensor；逻辑位于 [gdn_attn_builder.py:703](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:703) 到 [gdn_attn_builder.py:723](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:723)。这说明 Ascend 公共 GDN 基础设施认识 `align`/block-table 抽象。

但是 GLM RecoverSSM 的配置校验在 [recoverssm_config.py:29](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_config.py:29) 到 [recoverssm_config.py:30](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_config.py:30) 明确限制当前组合，不能由“通用基础设施存在”推导出“GLM RecoverSSM + prefix caching + align 已完整打通”。

准确结论是：

1. **上游 vLLM** 已定义 state block 对齐、Scheduler 切分、V2 model-state 搬运以及 KDA RecoverSSM align metadata 的完整基础链路。
2. **vLLM-Ascend 通用 GDN 路径** 可以识别 `mamba_cache_mode` 并处理 block table。
3. **当前 GLM RecoverSSM 专用配置** 仍拒绝 align/prefix-caching 组合，说明 NPU 专用 verify、commit、graph padding 或 state-page 生命周期尚未被声明为完整支持。

所以，“Ascend 这里只能是 `mamba_cache_mode="none"` 或不启用 prefix caching”描述的是当前 **GLM RecoverSSM 组合的支持边界**，不是说 vLLM-Ascend 所有 GDN/Mamba 模型永远不能使用 align。

<a id="align-总结"></a>

### 总结

```text
stateful 模型的历史被折叠进 S_t
        |
        v
任意 S_t 不能像 KV cache 一样按 token 截取
        |
        v
必须在固定 token block 边界保存 checkpoint
        |
        v
Scheduler 将 Prefill 停在 B、2B、3B... 边界
        |
        v
V2 Model Runner 用 block table 恢复/保存对应 state page
        |
        v
KDA RecoverSSM 把 accepted candidate 提交到正确对齐 page
```

最简洁而准确的定义是：

> **align 模式把“请求执行到第几个 token”转换成稳定的“应读取或写入哪个 recurrent-state page”的映射，从而让 stateful 模型能够使用 block-based prefix caching，并让 RecoverSSM 的 accepted state 有明确的提交目标。**

---

<a id="v2-prepare-attn-example"></a>

## 问题：GPUModelRunner.prepare_attn 的过程与具体示例

<a id="v2-prepare-attn-question"></a>

### 原问题

> vllm.v1.worker.gpu.model\_runner.GPUModelRunner.prepare\_attn的过程，用一个例子好好解释一下吗？

<a id="v2-prepare-attn-answer"></a>

### 完整回答

`GPUModelRunner.prepare_attn()` 的核心工作是：**把已经准备好的 batch 信息，转换成 attention 访问缓存所需的两种地址信息：`block_tables` 和 `slot_mappings`。**

它本身**不执行 attention，不写入 K/V，也不直接创建最终的 attention metadata**。

下面按当前上游代码 `af025e8c1a` 的 **V2 runner**，用一个普通 Full Attention、不开启上下文并行的例子解释。

<a id="v2-prepare-attn-step1"></a>

#### 1. 先准备一个具体例子

假设每个 KV block 能容纳 **4 个 token**。这个数仅用于方便演示。

本轮 batch 包含两个请求：

| batch 位置 | 请求 | 请求持久槽位 | 已计算 token 数 | 本轮处理 token 数 | 本轮 token 的位置 |
|---|---|---:|---:|---:|---|
| 0 | B，decode | 7 | 5 | 1 | `[5]` |
| 1 | A，分块 prefill | 3 | 2 | 3 | `[2, 3, 4]` |

这里 token 位置从 0 开始。因此，B 已经计算位置 `0～4`，本轮计算位置 `5`。

之前的 `prepare_inputs()` 已经准备好以下信息，传入 `prepare_attn()`：

```python
input_batch.idx_mapping = [7, 3]
input_batch.query_start_loc = [0, 1, 4]
input_batch.positions = [5, 2, 3, 4]
```

三个变量分别表示：

```text
idx_mapping：
    batch 第 0 个请求 → 持久槽位 7
    batch 第 1 个请求 → 持久槽位 3

query_start_loc：
    B 的 token 位于扁平 token 数组的 [0, 1)
    A 的 token 位于扁平 token 数组的 [1, 4)

positions：
    扁平 token 数组每个元素，在其所属请求中的绝对位置
    [B的位置5, A的位置2, A的位置3, A的位置4]
```

再假设此前分配的 KV block 记录如下：

```text
持久 block table：

请求槽位 7（B）：[10, 20]
请求槽位 3（A）：[ 6,  9]
```

其中 `[10, 20]` 的含义是：

- B 的逻辑第 0 个 block，即位置 `0～3`，存放在物理 block 10。
- B 的逻辑第 1 个 block，即位置 `4～7`，存放在物理 block 20。

**请求槽位 7、物理 block 20、token 位置 5，是三种不同的索引。**

<a id="v2-prepare-attn-step2"></a>

#### 2. 第一步：检查是否交给 PCP 专用路径

方法开头是：

```python
if self.pcp_manager is not None:
    return self.pcp_manager.prepare_attn(input_batch)
```

也就是说，如果存在 PCP manager，就直接交给它完成准备。

本例没有开启上下文并行，因此继续执行下面的通用路径。见 [model_runner.py:1558](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1558)。

<a id="v2-prepare-attn-step3"></a>

#### 3. 第二步：按本轮 batch 顺序整理 block tables

接下来调用：

```python
block_tables = self.block_tables.gather_block_tables(
    input_batch.idx_mapping,
    num_reqs_padded=input_batch.num_reqs_after_padding,
)
```

见 [model_runner.py:1564](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1564)。

持久 block table 按“请求槽位”组织，但本轮模型输入按“batch 位置”组织，所以需要通过 `[7, 3]` 把对应的行取出来：

```text
持久 block table                     本轮 block table

第 7 行：[10, 20] ───────────────→ 第 0 行：[10, 20]  ← B
第 3 行：[ 6,  9] ───────────────→ 第 1 行：[ 6,  9]  ← A
```

底层 kernel 的执行过程是：

1. 根据当前 `batch_idx` 读取请求槽位 `req_idx`。
2. 读取这个请求的有效 block 数。
3. 从持久 block table 的 `req_idx` 行复制 block ID。
4. 写入本轮 block table 的 `batch_idx` 行。

见 [block_table.py:259](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:259)。

因此，本例的有效结果是：

```python
block_tables = (
    tensor([
        [10, 20],   # B
        [ 6,  9],   # A
    ]),
)
```

外面的 tuple 按 **KV cache group** 组织。本例只有一个 group，所以 tuple 只有一个元素。实际每行宽度是预分配的 `max_num_blocks`，这里仅展示有效部分。

**这一步只是整理 block ID，没有移动或复制这些 block 中的 K/V 数据。**

<a id="v2-prepare-attn-step4"></a>

#### 4. 第三步：计算每个新 token 的 slot mapping

随后调用：

```python
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    input_batch.query_start_loc,
    input_batch.positions,
    num_tokens_padded=input_batch.num_tokens_after_padding,
)
```

见 [model_runner.py:1570](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1570)。

`block_table` 只告诉我们“一个逻辑 block 对应哪个物理 block”，但写入本轮 K/V 时，还需要知道**每个 token 究竟写入物理 block 内的哪个位置**。

不开启上下文并行时，换算方式是：

```python
logical_block_index = position // block_size
offset_in_block = position % block_size

physical_block_id = persistent_block_table[req_state_idx, logical_block_index]

slot_id = physical_block_id * block_size + offset_in_block
```

实际 kernel 先用 `idx_mapping` 找请求槽位，用 `query_start_loc` 找该请求对应的 token 区间，再读取 `positions` 完成换算。见 [block_table.py:314](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:314)、[block_table.py:341](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:341)。

将本例逐个代入：

| 扁平 token 下标 | 请求 | position | 逻辑 block：`position // 4` | 物理 block | 块内偏移：`position % 4` | slot ID |
|---|---|---:|---:|---:|---:|---:|
| 0 | B | 5 | 1 | 20 | 1 | `20 × 4 + 1 = 81` |
| 1 | A | 2 | 0 | 6 | 2 | `6 × 4 + 2 = 26` |
| 2 | A | 3 | 0 | 6 | 3 | `6 × 4 + 3 = 27` |
| 3 | A | 4 | 1 | 9 | 0 | `9 × 4 + 0 = 36` |

最终得到：

```python
slot_mappings = tensor([
    [81, 26, 27, 36]
])
# shape: [num_kv_cache_groups, num_tokens]
```

这里 A 的位置 `3 → 4` 跨越了逻辑 block 边界，因此物理地址从 `27` 跳到了 `36`。**逻辑 token 连续，并不意味着物理缓存地址连续。**

另外一个容易忽略的细节是：**计算 slot mapping 时，kernel 通过 `idx_mapping` 直接查询持久 block table，并不是读取上一步重新排列后的输出表。**两个步骤都使用同一份持久映射，只是分别生成不同用途的结果。见 [block_table.py:343](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:343)。

<a id="v2-prepare-attn-step5"></a>

#### 5. 如果存在 padding，会怎样？

假设本轮实际 4 个 token，但图执行要求补齐到 8 个，那么返回的 slot mapping 是：

```python
[[81, 26, 27, 36, -1, -1, -1, -1]]
```

`-1` 表示无效 slot，避免 padding token 对应到真实的缓存位置。kernel 会从实际 token 数之后填充 `PAD_SLOT_ID`。见 [block_table.py:296](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:296)。

如果请求行数也需要 padding，`gather_block_tables()` 会把补齐的请求行清零。见 [block_table.py:252](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:252)。

这些输出使用的是**预先分配的 GPU buffer**，每轮更新内容并返回相应切片，不是每轮重新分配整套存储。分配位置见 [block_table.py:72](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:72)，返回切片的位置见 [block_table.py:172](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:172)、[block_table.py:218](D:/Code/vllm-github/vllm/v1/worker/gpu/block_table.py:218)。

<a id="v2-prepare-attn-step6"></a>

#### 6. 返回结果之后，才继续准备 attention metadata

这个方法最终返回：

```python
return block_tables, slot_mappings
```

V2 runner 在执行路径中先调用它，随后再把这些信息传给 `self.model_state.prepare_attn(...)`，准备模型所需的 attention metadata。两处调用分别见 [model_runner.py:1817](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1817)、[model_runner.py:1917](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1917)。

因此可以把整个过程记成：

```text
InputBatch
    │
    ├─ idx_mapping ─────────────────→ 按 batch 顺序整理 block_tables
    │
    └─ idx_mapping + query_start_loc
                   + positions ─────→ 计算逐 token 的 slot_mappings
                                          │
                         返回两种缓存地址信息
                                          ↓
                         model_state.prepare_attn(...)
                                          ↓
                             attention metadata
```

一句话总结：**`block_tables` 回答“这个请求的各段缓存在哪里”，`slot_mappings` 回答“本轮每个 token 的 K/V 应该写在哪里”；`GPUModelRunner.prepare_attn()` 就负责准备这两份映射。**

以上是按源码进行的静态推演，示例中的 block ID 是为说明过程而设定的。

<oai-mem-citation>
<citation_entries>
MEMORY.md:409-409|note=[Follow v2 runner only analysis boundary]
</citation_entries>
<rollout_ids>
</rollout_ids>
</oai-mem-citation>

---

<a id="v2-preprocess-state-example"></a>

## 问题：MambaHybridModelState.preprocess_state 的过程与衔接示例

<a id="v2-preprocess-state-question"></a>

### 原问题

> vllm.v1.worker.gpu.model\_states.mamba\_hybrid.MambaHybridModelState.preprocess\_state的过程，用一个例子好好解释一下吗？    最好可以和上一个问题的例子衔接起来。

<a id="v2-preprocess-state-answer"></a>

### 完整回答

可以。先把它与上一个方法区别开：

- **`GPUModelRunner.prepare_attn()`：准备缓存地址映射，不搬动缓存内容。**
- **`MambaHybridModelState.preprocess_state()`：在 `align` 模式下，必要时把已有的 recurrent state 复制到本轮使用的 state block，并更新相关索引。**

以下基于上游 `af025e8c1a` 的 **V2 runner**。我们继续使用请求 B、A，以及请求持久槽位 `7、3`，但需要在之前的 Full Attention 例子上增加一组 Mamba/线性注意力缓存。

<a id="v2-preprocess-state-step1"></a>

#### 1. 它处于什么位置？

V2 runner 的实际调用顺序是：

```text
prepare_inputs()
    │ 准备 idx_mapping、query_start_loc、positions 等
    ↓
GPUModelRunner.prepare_attn()
    │ 整理 block_tables、计算 slot_mappings
    ↓
MambaHybridModelState.preprocess_state()
    │ 必要时迁移 recurrent state
    ↓
MambaHybridModelState.prepare_attn()
    │ 将更新后的状态信息整理为 attention metadata
    ↓
模型 forward
```

前三个调用直接相邻，见 [model_runner.py:1814](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1814) 至第 1827 行。

这里特别要区分两个同名方法：

- `GPUModelRunner.prepare_attn()` 是上一问讲的“准备缓存地址”。
- `MambaHybridModelState.prepare_attn()` 是后续“准备模型 attention metadata”。

本次的 `preprocess_state()` 位于二者之间。

<a id="v2-preprocess-state-step2"></a>

#### 2. 先说明适用条件：不是每轮都复制

方法一开始就是：

```python
if not self._align_mode:
    return

num_reqs = input_batch.num_reqs
if num_reqs == 0:
    return
```

而 `_align_mode` 的定义是：

```python
self._align_mode = self.cache_config.mamba_cache_mode == "align"
```

来源：[mamba_hybrid.py:93](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:93)、[mamba_hybrid.py:193](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:193)。

所以：

**如果配置是 `mamba_cache_mode="none"`，这个方法直接返回，不执行后面的状态迁移。**不能仅因为模型包含 GDN/KDA/Mamba，就认为这里一定会复制状态。

即使是 `align`，也只是每轮启动检查；对于没有切换 state block 的请求，复制 kernel 会直接跳过。

<a id="v2-preprocess-state-step3"></a>

#### 3. 衔接上一问的例子：增加一组 recurrent-state 缓存

上一问的 batch 是：

| batch 位置 | 请求 | 请求持久槽位 | 已计算 token 数 | 本轮处理数 | 本轮位置 |
|---|---|---:|---:|---:|---|
| 0 | B，decode | 7 | 5 | 1 | `[5]` |
| 1 | A，分块 prefill | 3 | 2 | 3 | `[2, 3, 4]` |

因此仍然有：

```python
idx_mapping = [7, 3]
query_start_loc = [0, 1, 4]
```

之前假设 Full Attention 的 block table 为：

```text
B：[10, 20]
A：[ 6,  9]
```

现在假设模型是混合架构，**另外还有一个 Mamba cache group**：

```text
Mamba 持久 block table：

请求槽位 7，B：[30, 31, 32]
请求槽位 3，A：[40, 41, 42]
```

这些是 Mamba state 的物理 block ID，不能和 Full Attention 的 `[10,20]` 混为一谈。复制函数会根据 state 所属的 group 查询对应 block table。见 [mamba_utils.py:240](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:240)。

继续用 `mamba_block_size=4` 做算术演示，并假设进入本轮前：

```python
_mamba_state_idx_gpu[7] = 1  # B 的当前运行态在逻辑列 1，对应物理 block 31
_mamba_state_idx_gpu[3] = 0  # A 的当前运行态在逻辑列 0，对应物理 block 40

num_accepted_tokens_gpu[7] = 1
num_accepted_tokens_gpu[3] = 1
```

这里 `_mamba_state_idx_gpu` 存的是 **block table 的列号**，不是物理 block ID，更不是请求槽位。

> 例子边界：上一问没有启用 align 调度约束。这里保留其 token 数，目的是演示本方法收到这些输入后的计算；真实 align Scheduler 可能把 A 的 prefill 在 block 边界处切开，因此不保证会实际产生这个 batch。后面再给一个不依赖 A 跨界的 decode 例子。

<a id="v2-preprocess-state-step4"></a>

#### 4. 第一个 kernel：保存旧位置，计算新位置

方法先启动：

```python
preprocess_mamba_align_fused_kernel(...)
```

见 [mamba_hybrid.py:210](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:210)。

它处理的是**状态索引和控制信息**，尚未复制真正的 recurrent-state 张量。

##### 4.1 通过 batch 位置找到请求槽位

对应关系仍然是：

```text
batch_idx=0 → idx_mapping[0]=7 → 处理 B
batch_idx=1 → idx_mapping[1]=3 → 处理 A
```

随后读取该槽位上的旧运行态列号，以及上一轮的接受计数。见 [mamba_utils.py:529](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:529)。

##### 4.2 先保存复制源，避免更新后找不到旧状态

核心操作可以写成：

```python
src_col[req_idx] = old_state_idx
src_off[req_idx] = max(num_accepted_tokens[req_idx] - 1, 0)
```

本例没有投机接受偏移，因此：

```text
B：src_col[7]=1，src_off[7]=0
A：src_col[3]=0，src_off[3]=0
```

见 [mamba_utils.py:534](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:534)。

`src_off` 的意义稍后再解释；当前可以理解为“从旧状态中选择正确接受位置所需的偏移”。

##### 4.3 根据本轮结束位置，决定新的运行态列号

代码是：

```python
query_len = query_end - query_start
computed_after = num_computed + query_len

new_state_idx = (
    computed_after + MAMBA_BLOCK_SIZE - 1
) // MAMBA_BLOCK_SIZE - 1
```

见 [mamba_utils.py:538](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:538)。

对于正的 `computed_after`，它等价于：

```python
new_state_idx = (computed_after - 1) // MAMBA_BLOCK_SIZE
```

也就是：**本轮最后一个 token 所在的逻辑 block 列。**

逐个代入：

| 请求 | 已计算数 | 本轮 query 长度 | `computed_after` | 新列号 | 旧列号 | 是否切换 |
|---|---:|---:|---:|---:|---:|---|
| B | 5 | `1-0=1` | 6 | `(6-1)//4=1` | 1 | 否 |
| A | 2 | `4-1=3` | 5 | `(5-1)//4=1` | 0 | 是 |

于是更新为：

```python
_mamba_state_idx_gpu[7] = 1
_mamba_state_idx_gpu[3] = 1
```

注意：**这里依据本轮预计处理完的位置选择工作 block，并不代表本轮 token 已经计算完成。真正的 forward 还没有执行。**

##### 4.4 切换 block 时，重置接受计数

代码接着执行：

```python
should_reset = (old_state_idx >= 0) & (old_state_idx != new_state_idx)

if should_reset:
    num_accepted_tokens[req_idx] = 1
```

见 [mamba_utils.py:544](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:544)。

因此：

- B 没换 block，不重置。
- A 从列 0 换到列 1，将计数设成 1。

本例原本就是 1，所以数值看起来没变化；投机解码情况下，这一步才会明显改变数值。

<a id="v2-preprocess-state-step5"></a>

#### 5. 第二个 kernel：真正复制 recurrent state

接下来调用：

```python
ctx.run_fused_precopy(
    num_reqs,
    self._mamba_state_idx_gpu,
    self._mamba_src_col_gpu,
    self._mamba_src_off_gpu,
    input_batch.idx_mapping,
)
```

见 [mamba_hybrid.py:222](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:222)。

它会启动复制 kernel，按照请求以及各层、各 state 类型的布局元数据执行复制。见 [mamba_utils.py:1224](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:1224)。

##### B：没有换列，直接跳过

B 对应：

```text
src_col=1
dst_col=1
```

复制 kernel 判断：

```python
if src_col < 0 or src_col == dst_col:
    return
```

所以 B 不发生状态复制，继续使用物理 block 31。

见 [mamba_utils.py:601](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:601)。

##### A：换列，把旧状态复制到新工作 block

A 对应：

```text
src_col=0 → Mamba block table[3, 0]=40
dst_col=1 → Mamba block table[3, 1]=41
```

因此，概念上的操作是：

```text
物理 block 40 中的历史状态
             │
             │ 复制，不执行模型递推
             ▼
物理 block 41 中的初始状态
```

为了避免下标歧义，定义 `S(n)` 为“已经处理了 n 个 token 后的 recurrent state”。

A 进入本轮时只处理了两个 token，因此复制的是：

```text
block 40：S(2)
      │
      └─复制→ block 41：S(2)
```

**不是把 `S(2)` 直接变成 `S(5)`。**

后续 forward 才会读取新工作 block 中的 `S(2)`，处理位置 `2、3、4` 的 token，计算出后续状态。这个预复制的目的，就是让 forward 能在新的工作 block 上接着历史状态继续计算。

复制的实际内容不仅可能有 SSM/recurrent state，还可能有卷积历史窗口；具体由模型提供的 state-copy 布局决定。初始化时获取并验证这些复制规则，见 [mamba_hybrid.py:149](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:149)。

<a id="v2-preprocess-state-step6"></a>

#### 6. 用 B 的后续 decode，理解为什么必须先复制

不依赖上面 A 的调度假设，我们继续看 B。

假设 B 后续已经完成 8 个 token，即位置 `0～7`。此时运行态位于逻辑列 1：

```text
逻辑列 1 → 物理 block 31 → S(8)
```

下一轮 decode 要计算位置 `8`，于是：

```python
num_computed = 8
query_len = 1

new_state_idx = (8 + 1 - 1) // 4
              = 2
```

本轮预处理就会执行：

```text
旧列 1 / block 31：S(8)
          │
          └─复制→ 新列 2 / block 32：S(8)
                                     │
                                     └─后续 forward 处理位置 8
                                                  ↓
                                             更新为 S(9)
```

这样，旧 block 中位于边界的 `S(8)` 不会因为下一次 decode 的递推而被直接覆盖，新 block 则接力承担后续运行态。

这正是它与普通 Full Attention 的重要区别：

- Full Attention 的历史 token K/V 可以保留在原来的 block 中，后续通过 block table 读取。
- recurrent 模型需要从一个已有历史状态继续递推；切换工作 state block 时，必须让新 block 先拥有正确的初始状态。

<a id="v2-preprocess-state-step7"></a>

#### 7. `src_off` 和“重置接受计数为 1”有什么关系？

上一轮如果进行了投机验证，正确的历史状态不一定就是源 block 中偏移 0 的那份状态。

代码先保存：

```python
token_bias = max(num_accepted_tokens - 1, 0)
```

底层复制规则区分两类状态：

| 状态类型 | `token_bias` 的用途 |
|---|---|
| 卷积 state | 在源卷积历史窗口中移动起点，复制正确的窗口 |
| temporal/SSM state | 从 `src_col + token_bias` 对应的候选状态列取出状态，复制到目标列 |

规则见 [mamba_utils.py:213](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:213)。

例如上一轮接受计数为 3：

```text
旧位置需要使用的偏移 = 3 - 1 = 2
```

跨 block 迁移时，复制操作已经按偏移 2 选择了正确状态，并把它放到新的起始位置。

因此后续读取新位置时，应该使用：

```text
新偏移 = 1 - 1 = 0
```

这就是为什么必须：

1. **先保存旧的偏移。**
2. 按旧偏移复制正确状态。
3. 将后续使用的接受计数重置成 1。

否则，后续 forward 若继续使用原来的偏移 2，就可能在已经整理好的新状态上再次偏移。

而且，这个重置必须发生在 `MambaHybridModelState.prepare_attn()` 之前，因为后者在投机解码路径中会按 `idx_mapping` 收集该计数，传给后续计算。见 [mamba_hybrid.py:275](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:275)。

<a id="v2-preprocess-state-step8"></a>

#### 8. 两个容易忽略的细节

**第一，虽然方法接收 `block_tables` 参数，但这个实现没有直接读取它。**

复制 context 在初始化时已经绑定了按持久请求槽位组织的 Mamba block tables，因此复制时通过 `idx_mapping` 找到请求槽位，再查询对应的源、目标物理 block。

见 [mamba_hybrid.py:169](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:169)。这也解释了为什么上一问生成的 batch 顺序表，并不是这里复制的直接寻址来源。

**第二，它使用 GPU 上的真实已计算 token 数。**

调用者传入的是：

```python
self.req_states.num_computed_tokens.gpu
```

而不是 CPU 的乐观估计值。因为异步调度下 CPU 镜像可能只是上界，不能用它决定准确的状态迁移位置。相关说明见 [mamba_hybrid.py:202](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:202)。

最终可以把两问连起来记成：

> **`GPUModelRunner.prepare_attn()` 先告诉后续计算“缓存地址在哪里”；`MambaHybridModelState.preprocess_state()` 则在 align 模式下确保“本轮要使用的 recurrent-state 地址里，已经放好了正确的历史状态”。**

以上是源码静态推演；示例 block ID 和 block size 用于解释索引关系，不代表实际运行配置。

<oai-mem-citation>
<citation_entries>
MEMORY.md:409-409|note=[Follow v2 runner only analysis boundary]
</citation_entries>
<rollout_ids>
</rollout_ids>
</oai-mem-citation>

---

<a id="v2-mamba-state-ownership"></a>

## 问题：卷积 state、temporal/SSM state 的存储归属与 MambaHybridModelState 的对象级别

<a id="v2-mamba-state-ownership-question"></a>

### 原问题

> 上面回答提到的卷积 state  和temporal/SSM state  是在哪个对象下面管理 的？MambaHybridModelState吗？MambaHybridModelState又是个什么级别的对象？每个层一个吗？

<a id="v2-mamba-state-ownership-answer"></a>

### 完整回答

**不是每层一个 `MambaHybridModelState`。它是 V2 ModelRunner 级别的状态管理对象；真正的卷积 state、temporal/SSM state，则通过各个层对象的 `kv_cache` 属性持有和访问。**

可以分成“状态数据”和“管理信息”两层理解。以下基于当前上游 `af025e8c1a`。

<a id="v2-mamba-state-ownership-step1"></a>

#### 1. 真正的 state 数据在哪里？

在各个 Mamba/线性注意力层对象的 `kv_cache` 中。

初始化状态复制 context 时，代码逐个遍历 Mamba group 中的层，取出：

```python
attention = forward_context[layer_name]
kv_caches = attention.kv_cache
```

然后再逐个处理该层的 state tensor。见 [mamba_utils.py:992](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:992) 至第 1005 行。

对于具有卷积状态和递归状态的层，可以概念性地理解为：

```text
某个 Mamba/线性注意力层
└─ kv_cache
   ├─ conv state tensor       ← 卷积历史窗口
   └─ temporal/SSM tensor     ← 递归历史状态
```

具体 tensor 数量、顺序和布局由模型的 state spec 与复制规则决定，不应把所有模型都固定理解成只有两个 tensor。

**这些 tensor 是该层的状态缓存池，不是仅保存一个请求的状态。**不同请求通过 block table 映射到池中的不同物理 block。

<a id="v2-mamba-state-ownership-step2"></a>

#### 2. `MambaHybridModelState` 管理什么？

它主要协调**请求级控制信息和跨层状态操作**，例如：

| 字段 | 作用 |
|---|---|
| `num_accepted_tokens_gpu` | 每个请求上一轮的接受计数 |
| `_mamba_state_idx_gpu` | 每个请求当前运行态所在的逻辑 block 列 |
| `_mamba_src_col_gpu` | 本轮状态迁移的源列 |
| `_mamba_src_off_gpu` | 本轮迁移采用的接受偏移 |
| `_mamba_ctx` | 记录各层 state 的地址和布局，执行批量复制 |

这些字段见 [mamba_hybrid.py:85](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:85) 至第 110 行。

其中，`_mamba_ctx` 记录的是各层 state tensor 的 GPU 地址、block stride、元素大小、卷积窗口等**布局元数据**，并不是重新保存一套完整 state。见 [mamba_utils.py:933](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:933)。

所以，准确说法是：

> **各层的 `kv_cache` 提供实际状态存储；`MambaHybridModelState` 通过 context 统一协调这些状态的迁移和相关 metadata。**

<a id="v2-mamba-state-ownership-step3"></a>

#### 3. 它是什么级别的对象？

V2 runner 加载模型后，创建：

```python
self.model_state = init_model_state(
    self.vllm_config, self.model, self.encoder_cache, self.device
)
```

见 [model_runner.py:431](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:431)。

对于走默认选择逻辑的 hybrid/attention-free 模型，会选择 `MambaHybridModelState`；模型也可以提供自定义实现。见 [model_states/__init__.py:32](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/__init__.py:32)、[model_states/__init__.py:52](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/__init__.py:52)。

对象关系可以画成：

```text
一个 V2 GPUModelRunner（本 worker/rank）
│
├─ model_state：一个 MambaHybridModelState
│  ├─ 各请求的接受计数、状态列号等
│  └─ _mamba_ctx：各层 state 的地址/布局及复制操作
│
└─ model：本 rank 上的模型
   ├─ 第 L 层
   │  └─ kv_cache：该层自己的 conv / SSM state tensors
   ├─ 第 M 层
   │  └─ kv_cache：该层自己的 conv / SSM state tensors
   └─ ……
```

因此，**它不是每层一个、不是每请求一个，也不是每个 step 新建一个，而是由这个 runner 持有并跨 step 使用的对象。**多 rank 部署下，各 runner 分别管理其本地模型部分，不能理解为整个分布式服务只有一个。

<a id="v2-mamba-state-ownership-step4"></a>

#### 4. 衔接之前 B 的例子

之前 B 的映射是：

```text
请求持久槽位：7
旧状态列：1 → 物理 block 31
新状态列：2 → 物理 block 32
```

`MambaHybridModelState` 中记录“请求 7 从列 1 迁移到列 2”。随后 `_mamba_ctx` 对相关层的实际 state 执行复制。

假设第 L、M 层属于同一个 Mamba cache group：

```text
第 L 层：自己的 conv / SSM state，block 31 → block 32
第 M 层：自己的 conv / SSM state，block 31 → block 32
```

**两层使用相同的 block ID，不代表它们共享同一份状态数据。**每层的 tensor 基地址不同，所以各自的 block 31 存储的是各自这一层的历史状态。context 正是通过“每层 state 的基地址 + 对应 block 的偏移”定位实际内存。

一句话总结：**`MambaHybridModelState` 是 runner 级的统一管理者，各层 `kv_cache` 中的 tensor 才是实际的状态数据。**

<oai-mem-citation>
<citation_entries>
MEMORY.md:409-409|note=[Follow v2 runner only analysis boundary]
</citation_entries>
<rollout_ids>
</rollout_ids>
</oai-mem-citation>

---

<a id="kimi-k3-kv-cache-structure"></a>

## 问题：Kimi-K3 的 kv_cache 具体对象与结构

<a id="kimi-k3-kv-cache-question"></a>

### 原问题

> 在vllm中，对于kimi k3来说，Mamba/线性注意力层对象的 `kv_cache`  具体是在哪个对象中？其结构是怎样的？

<a id="kimi-k3-kv-cache-answer"></a>

### 完整回答

对于当前上游 vLLM 的 **Kimi-K3 NVIDIA 实现**，`kv_cache` 具体挂在每个 KDA 层的 **`KimiK3DeltaAttention` 实例**上，也就是 decoder layer 的 `self_attn.kv_cache`。

**普通模式下，它是包含两个 Tensor 的 tuple；启用 KDA RecoverSSM 后，则包含四个 Tensor。**不是存放在 `MambaHybridModelState` 中的一组层级数组。

下面按当前提交 `af025e8c1a`、V2 runner 路径说明。

<a id="kimi-k3-kv-cache-step1"></a>

#### 1. 具体是哪个对象？

Kimi 的 decoder layer 构造时，如果这一层是 KDA 层，且使用 Kimi-K3 的 full-rank gate，会创建：

```python
self.self_attn = KimiK3DeltaAttention(
    config,
    vllm_config,
    prefix=f"{prefix}.self_attn",
    ...
)
```

见 [model.py:840](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/model.py:840)。

因此，对于带多模态外壳的 `KimiK3ForConditionalGeneration`，对象路径是：

```text
GPUModelRunner.model
└─ language_model
   └─ model
      └─ layers[i]：KimiDecoderLayer
         └─ self_attn：KimiK3DeltaAttention
            └─ kv_cache：tuple[Tensor, ...]
```

其中 `language_model` 的创建见 [model.py:1777](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/model.py:1777)；语言模型内部 `model` 和 `layers` 的创建分别见 [model.py:1543](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/model.py:1543)、[model.py:1117](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/model.py:1117)。

如果直接加载语言模型外壳，则没有最外面的 `language_model` 这一层：

```python
runner.model.model.layers[i].self_attn.kv_cache
```

这里的 `i` 必须是 **KDA 层**；MLA 层不是这里讨论的状态结构。

此外，同一个 `self_attn` 对象还会注册到：

```python
compilation_config.static_forward_context[prefix] = self
```

见 [kda.py:824](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:824)。

所以，通过模型层级访问到的对象，与通过 `static_forward_context[layer_name]` 找到的对象，是同一个对象。

<a id="kimi-k3-kv-cache-step2"></a>

#### 2. 普通模式：两个 state Tensor

Kimi-K3 的执行代码直接这样解包：

```python
conv_state, recurrent_state, *recoverssm_records = self.kv_cache
```

见 [kda.py:946](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:946)。

不开启 RecoverSSM 时，结构为：

```python
self.kv_cache = (
    conv_state,       # 下标 0：Q/K/V 的卷积历史窗口
    recurrent_state,  # 下标 1：KDA 递归状态矩阵
)
```

为了说明 shape，定义：

| 符号 | 含义 |
|---|---|
| `N` | 该层缓存视图中的物理 state block 数 |
| `H` | 模型配置的 KDA 总 head 数 |
| `P` | TP 并行度 |
| `h = H/P` | 本 rank 的 head 数 |
| `D` | 每个 head 的维度 |
| `K` | short convolution kernel size |
| `T` | 配置的 speculative token 数 |
| `W = K-1+T` | 分配的卷积历史窗口长度 |

这些参数在 `get_state_shape()` 中传给 KDA shape calculator。见 [kda.py:564](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:564)。

<a id="kimi-k3-kv-cache-conv"></a>

##### 2.1 `kv_cache[0]`：卷积 state

Kimi-K3 中，Q、K、V 各自的本地通道数都是 `h × D`，所以合计：

```text
卷积通道数 = 3 × h × D
```

卷积 state 的存储 shape 有两种：

```text
SD 布局：[N, W, 3*h*D]
DS 布局：[N, 3*h*D, W]
```

实际 shape 计算见 [mamba_utils.py:320](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:320)，布局选择见 [mamba_utils.py:173](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:173)。

执行时，代码将 SD 布局转置成卷积 kernel 所需的形式：

```python
if not is_conv_state_dim_first():
    conv_state = conv_state.transpose(-1, -2)
```

于是 kernel 使用的逻辑视图统一为：

```text
[N, 3*h*D, W]
```

然后按通道拆成三份：

```python
q_conv_state, k_conv_state, v_conv_state = conv_state.split(
    self.local_projection_size, dim=-2
)
```

每份 shape 是：

```text
[N, h*D, W]
```

见 [kda.py:947](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:947)、[kda.py:1037](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:1037)。

**所以不是 `kv_cache` 中分别保存三个 Q/K/V Tensor，而是先用一个卷积 Tensor 打包三者，执行时再拆成视图。**

<a id="kimi-k3-kv-cache-ssm"></a>

##### 2.2 `kv_cache[1]`：recurrent/SSM state

其 shape 是：

```text
[N, h, D, D]
```

即每个物理 block 为本 rank 的每个 head 保存一个 `D × D` 的递归状态矩阵。见 [mamba_utils.py:327](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:327)。

这里要特别注意：

**`N` 是物理 state block 数，不是当前 batch 的请求数；`D × D` 是固定大小的历史状态，不是一个随序列长度增长的逐 token K/V 数组。**

dtype 方面：

- 卷积 state 由 `mamba_cache_dtype` 和模型 dtype 决定。
- recurrent state 在 `mamba_ssm_cache_dtype="auto"` 时使用 `float32`，也支持显式配置 `bfloat16`。

见 [mamba_utils.py:133](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:133)。

<a id="kimi-k3-kv-cache-step3"></a>

#### 3. RecoverSSM 模式：增加两份记录 Tensor

当：

```python
self.cache_config.use_kda_recoverssm
```

为真时，shape 和 dtype calculator 会在上述两个状态之后追加两份记录。见 [kda.py:574](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:574)。

完整结构为：

```python
self.kv_cache = (
    conv_state,
    recurrent_state,
    correction_cache,
    kg_cache,
)
```

其中后两项的名称可以从实际 kernel 调用确认：

```python
correction_cache=recoverssm_records[0]
kg_cache=recoverssm_records[1]
```

见 [kda.py:1128](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda.py:1128)。

令 `Q = 1 + T`，各项结构为：

| 下标 | 内容 | Shape | dtype |
|---|---|---|---|
| 0 | 卷积历史 | `[N, W, 3*h*D]` 或 `[N, 3*h*D, W]` | 按卷积缓存配置 |
| 1 | recurrent/checkpoint state | `[N, h, D, D]` | 默认 FP32，可配置 BF16 |
| 2 | `correction_cache` | `[N, h, Q, D]` | FP32 |
| 3 | `kg_cache` | `[N, h, Q, 2*D]` | 模型 activation dtype |

追加 shape 见 [mamba_utils.py:331](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:331)，追加 dtype 见 [mamba_utils.py:152](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:152)。

因此，**对 Kimi-K3 来说，“conv state + SSM state”只描述了基础两项；RecoverSSM 模式下还必须算上后两项记录。**

<a id="kimi-k3-kv-cache-step4"></a>

#### 4. 这些 Tensor 是怎样绑定到对象上的？

这是一个“分配原始缓存 → 拆分视图 → 绑定到层”的过程。

##### 第一步：V2 runner 初始化缓存

V2 runner 调用：

```python
kv_caches_dict = init_kv_cache(...)
```

见 [model_runner.py:775](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:775)。

`init_kv_cache()` 分配缓存后，调用 `bind_kv_cache_to_layers()`。见 [attn_utils.py:420](D:/Code/vllm-github/vllm/v1/worker/gpu/attn_utils.py:420)、[attn_utils.py:437](D:/Code/vllm-github/vllm/v1/worker/gpu/attn_utils.py:437)。

##### 第二步：按层名找到 `KimiK3DeltaAttention`

绑定逻辑是：

```python
for layer_name, kv_cache in kv_caches.items():
    forward_context[layer_name].bind_kv_cache(kv_cache)
```

见 [utils.py:879](D:/Code/vllm-github/vllm/v1/worker/utils.py:879)。

由于前面注册的正是该层 `self_attn` 对象，因此这里最终调用它继承的 `MambaBase.bind_kv_cache()`。

##### 第三步：把原始字节 page 拆成 state 视图

原始缓存视图为：

```text
[N, 1, 1, C]，int8
```

其中 `C` 是每个物理 page 的字节容量。

绑定方法按照每项 state 的 shape 和 dtype，依次计算所需字节数，切出对应区域，重新解释 dtype，再 reshape：

```python
pages = kv_cache.squeeze(dim=(1, 2))
states = []
offset = 0

for shape, dtype in zip(self.get_state_shape(), self.get_state_dtype()):
    nbytes = prod(shape) * get_dtype_size(dtype)
    state = pages[:, offset : offset + nbytes].view(dtype)
    states.append(state.view(-1, *shape))
    offset += nbytes

self.kv_cache = tuple(states)
```

见 [abstract.py:28](D:/Code/vllm-github/vllm/model_executor/layers/mamba/abstract.py:28)。

因此，一个 RecoverSSM page 可以概念性地画成：

```text
该层物理 page b 的原始字节
┌────────────┬───────────────┬────────────┬──────────┬───────────┐
│ conv state │ recurrent     │ correction │ kg       │ 可选填充  │
│            │ state         │ record     │ record   │           │
└────────────┴───────────────┴────────────┴──────────┴───────────┘
       ↑             ↑             ↑           ↑
 kv_cache[0][b] kv_cache[1][b] kv_cache[2][b] kv_cache[3][b]
```

**这四个 Tensor 是原始缓存上的视图，不是绑定时重新复制出来的四份数据。**不同 state 视图跨 block 的物理步长由整页布局决定，不能仅凭其 shape 就认为各自整个 Tensor 都是独立连续分配的。

<a id="kimi-k3-kv-cache-step5"></a>

#### 5. 一个具体 shape 例子

假设仅用于演示的配置为：

```text
H = 8 个 heads
TP = 2
D = 128
卷积 kernel size K = 4
speculative token 数 T = 2
物理 state blocks N = 100
```

那么：

```text
h = 8 / 2 = 4
W = 4 - 1 + 2 = 5
Q = 1 + 2 = 3
3*h*D = 1536
```

在 SD 布局、RecoverSSM 模式下：

```python
layer.self_attn.kv_cache[0].shape  # [100, 5, 1536]
layer.self_attn.kv_cache[1].shape  # [100, 4, 128, 128]
layer.self_attn.kv_cache[2].shape  # [100, 4, 3, 128]
layer.self_attn.kv_cache[3].shape  # [100, 4, 3, 256]
```

衔接之前请求 B 的例子：如果它的某个状态列映射到物理 block 31，那么这一层中：

```python
layer.self_attn.kv_cache[0][31]  # B 对应的卷积历史
layer.self_attn.kv_cache[1][31]  # B 对应的 KDA 历史状态矩阵
```

RecoverSSM 模式下，同一物理 page 对应的两份记录还可以通过 `[2][31]`、`[3][31]` 访问。

另一层也可以使用 block ID 31，但访问的是**另一层自己的 state 视图和历史内容**。

总之：**Kimi-K3 的实际状态存放在每个 KDA 层的 `KimiK3DeltaAttention.kv_cache` 中；`MambaHybridModelState` 统一管理请求级索引和跨层操作，并不是这些 state Tensor 的层级容器。**

<oai-mem-citation>
<citation_entries>
MEMORY.md:409-409|note=[Follow v2 runner only analysis boundary]
</citation_entries>
<rollout_ids>
</rollout_ids>
</oai-mem-citation>

---

<a id="v2-hybrid-prepare-attn"></a>

## 问题：MambaHybridModelState.prepare_attn 的执行过程与示例

<a id="v2-hybrid-prepare-attn-question"></a>

### 原问题

> vllm.v1.worker.gpu.model\_states.mamba\_hybrid.MambaHybridModelState.prepare\_attn的执行过程，用一个例子好好解释一下吗？

<a id="v2-hybrid-prepare-attn-answer"></a>

### 完整回答

`MambaHybridModelState.prepare_attn()` 的作用是：**把本轮 batch 的请求信息、缓存地址，以及 Mamba/KDA 特有的状态信息，交给各个 attention metadata builder，最终得到“层名 → metadata”的字典。**

它不计算模型输出，也不复制 recurrent state。可以把之前讨论的三个方法连起来：

```text
GPUModelRunner.prepare_attn()
    准备 block tables、slot mappings
                  ↓
MambaHybridModelState.preprocess_state()
    align 模式下，必要时迁移历史 state
                  ↓
MambaHybridModelState.prepare_attn()
    把这些信息组织成各层执行所需的 metadata
                  ↓
模型 forward
```

以下基于当前上游提交 `af025e8c1a` 的 **V2 runner**。调用入口见 [model_runner.py:1917](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1917)。

<a id="v2-hybrid-prepare-attn-step1"></a>

#### 1. 继续使用 B、A，但让例子符合 block 边界

继续使用：

- 请求 B：持久槽位 7，decode。
- 请求 A：持久槽位 3，分块 prefill。
- Mamba block size：4，仅用于演示。
- 开启 `mamba_cache_mode="align"`。
- 主例子先不启用投机解码，不做 CUDA Graph capture，也没有 padding。

为了避免上一问提到的 align 调度边界问题，**把 A 本轮处理的 token 数从 3 调整为 2**，使它恰好执行到第 4 个 token：

| batch 位置 | 请求 | 持久槽位 | 已计算 token 数 | 本轮 token 数 | 本轮 positions | 本轮结束后的 seq_len |
|---|---|---:|---:|---:|---|---:|
| 0 | B，decode | 7 | 5 | 1 | `[5]` | 6 |
| 1 | A，prefill | 3 | 2 | 2 | `[2, 3]` | 4 |

因此，输入已经包含：

```python
idx_mapping = [7, 3]

num_scheduled_tokens = [1, 2]
query_start_loc = [0, 1, 3]
positions = [5, 2, 3]

seq_lens = [6, 4]
is_prefilling_np = [False, True]
```

假设没有异步进度偏差，本例的 CPU 长度上界也是：

```python
seq_lens_cpu_upper_bound = [6, 4]
```

上一阶段整理好的、**按 batch 顺序排列**的 block tables 为：

```text
Full Attention group：
    B：[10, 20]
    A：[ 6,  9]

Mamba/KDA group：
    B：[30, 31, 32]
    A：[40, 41, 42]
```

这里仍然只展示相关列，不表示真实分配必须恰好有这些列。

<a id="v2-hybrid-prepare-attn-step2"></a>

#### 2. 第一步：确定 metadata 使用的 batch 大小和长度信息

方法先检查：

```python
assert ubatch_idx == 0, "DBO is not supported"
assert model_specific_attn_metadata is None
```

然后根据执行模式决定数量：

```python
if cudagraph_mode == CUDAGraphMode.FULL:
    num_reqs = input_batch.num_reqs_after_padding
    num_tokens = input_batch.num_tokens_after_padding
else:
    num_reqs = input_batch.num_reqs
    num_tokens = input_batch.num_tokens
```

见 [mamba_hybrid.py:242](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:242)。

本例不使用 FULL graph，因此：

```python
num_reqs = 2
num_tokens = 3
```

随后准备：

```python
query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
```

并确定：

- `max_query_len`：优先使用 `input_batch.max_query_len`；没有提供时取本轮各请求 token 数的最大值。
- `max_seq_len`：普通执行取 CPU sequence-length 上界的最大值；capture 时使用模型最大长度。

见 [mamba_hybrid.py:250](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:250)。

本例假设没有另外提供更大的 `max_query_len`：

```text
query_start_loc_cpu = [0, 1, 3]
max_query_len = 2
max_seq_len = 6
```

这些信息让 builder 知道：**有几个请求、多少 token、每个请求在扁平 token 数组里占哪一段，以及应该按多大的长度范围准备计算。**

<a id="v2-hybrid-prepare-attn-step3"></a>

#### 3. 第二步：整理 prefill/decode 身份

代码首先取得：

```python
is_prefilling_np = input_batch.is_prefilling_np
```

如果存在 `prefill_runs_as_decode_np`，还会执行：

```python
is_prefilling_np = (
    is_prefilling_np & ~input_batch.prefill_runs_as_decode_np
)
```

然后建立 CPU bool Tensor：

```python
is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
is_prefilling[:input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)
```

见 [mamba_hybrid.py:263](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:263)。

本例没有需要转入 decode 路径的 prompt 尾段，因此：

```python
is_prefilling = tensor([False, True])  # CPU
```

即：

```text
第 0 行 B：decode
第 1 行 A：prefill
```

这里的身份信息很重要：**不能只看 `query_len==1` 就认为一定是普通 decode，因为一个 prefill 分块也可能只有一个 token。**

对于可以按 decode 执行的特定 prompt 尾段，代码会明确调整身份，避免它带着占位 draft token 进入不支持回滚的 prefill 路径。

<a id="v2-hybrid-prepare-attn-step4"></a>

#### 4. 第三步：准备投机解码的两个辅助字段

方法先设定：

```python
num_accepted_tokens = None
num_decode_draft_tokens_cpu = None
```

只有满足：

```python
not for_capture and self.vllm_config.num_speculative_tokens > 0
```

时，才在这里构造它们。见 [mamba_hybrid.py:273](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:273)。

因此，**主例子没有启用投机解码，这两个字段都保持 `None`。**

为了说明这个分支，暂时假设配置允许 2 个 speculative tokens，但本轮 B 没有 draft token，仍只处理 1 个 token。

##### 4.1 将接受计数从“请求槽位顺序”转成“batch 顺序”

代码是：

```python
num_accepted_tokens[:input_batch.num_reqs] = (
    self.num_accepted_tokens_gpu[input_batch.idx_mapping]
)
```

假设经过前面的 `preprocess_state()` 后：

```python
self.num_accepted_tokens_gpu[7] = 1
self.num_accepted_tokens_gpu[3] = 1
```

那么本轮得到：

```python
num_accepted_tokens = [1, 1]  # GPU，按 B、A 顺序
```

注意，读取的是 **preprocess 之后的值**。如果前面发生跨 block 状态迁移并重置了接受计数，这里就能看到重置后的结果。

##### 4.2 构造 draft 数标记

代码先把所有行初始化为 `-1`，再为符合 decode 条件的请求填写实际 draft 数：

```python
is_decode = (
    ~is_prefilling_np
    & (num_scheduled_tokens > 0)
    & (num_scheduled_tokens <= num_speculative_tokens + 1)
)
```

本例中：

```text
B：非 prefill，query_len=1，满足条件
A：prefill，不满足条件
```

如果 B 没有 draft，就得到：

```python
num_decode_draft_tokens_cpu = [0, -1]
```

含义是：

| 值 | 含义 |
|---|---|
| `0` | decode 请求，本轮没有 draft token |
| 正数 | decode 请求，本轮有相应数量的 draft token |
| `-1` | 不作为该投机 decode 分组的请求，例如 prefill |

见 [mamba_hybrid.py:281](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:281)。

**这里 `0` 和 `-1` 不能混用。**Kimi-K3 builder 用 `>=0` 初步识别 speculative-path 请求，因此配置启用投机解码时，即使 B 本轮没有 draft，也可能需要走能正确处理上一轮接受偏移的路径。见 [kda_metadata.py:392](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:392)。

下面继续回到“不启用投机”的主例子。

<a id="v2-hybrid-prepare-attn-step5"></a>

#### 5. 第四步：align 模式下计算物理 state IDs

这是它与普通模型 metadata 准备过程的重要区别。

代码会查找 Mamba groups 中支持 `mamba_aligned_state_indices` 的 builder，然后统一计算：

```python
all_group_indices = self._mamba_ctx.compute_aligned_state_indices(
    input_batch.seq_lens, num_reqs
)
```

再把对应 group 的结果赋给 builder：

```python
builder.mamba_aligned_state_indices = all_group_indices[group_idx]
```

见 [mamba_hybrid.py:304](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:304)。

##### 5.1 先确定应使用 block table 的哪一列

底层 kernel 计算：

```python
first_state_slot = max((seq_len - 1) // block_size, 0)
```

然后从该列开始读取物理 state block ID。见 [mamba_utils.py:59](D:/Code/vllm-github/vllm/v1/worker/mamba_utils.py:59) 至第 87 行。

本例：

| 请求 | seq_len | block size | 起始逻辑列 | 该列物理 block ID |
|---|---:|---:|---:|---:|
| B | 6 | 4 | `(6-1)//4 = 1` | 31 |
| A | 4 | 4 | `(4-1)//4 = 0` | 40 |

因此，无 speculative state slots 时：

```python
all_group_indices = [
    [
        [31],  # B
        [40],  # A
    ]
]
```

概念上的 shape 是：

```text
[num_mamba_groups, num_reqs, num_state_slots]
```

本例只有一个 Mamba group，每个请求需要一个 state slot，因此是：

```text
[1, 2, 1]
```

Kimi-K3 builder 获得其中的：

```python
builder.mamba_aligned_state_indices = [[31], [40]]
```

##### 5.2 这一步和 `preprocess_state()` 的区别

两者围绕相同的状态位置工作，但操作不同：

```text
preprocess_state：
    必要时把历史状态数据复制到目标物理 block。

本方法的 aligned indices 计算：
    把目标物理 block ID 整理出来，告诉后续 builder/kernel 用哪个。
```

**这里没有再复制一遍 state；计算的是索引。**

对于普通投机模式，可能需要从起始列开始读取多个候选 state slot；因此不能把最后一维永远理解为 1。具体数量来自 state spec 和已经初始化的 context。

<a id="v2-hybrid-prepare-attn-step6"></a>

#### 6. 第五步：封装 Mamba 特有的信息

代码接着创建：

```python
mamba_attn_metadata = MambaHybridAttnMetadata(
    is_prefilling=is_prefilling,
    num_accepted_tokens=num_accepted_tokens,
    num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
)
```

见 [mamba_hybrid.py:320](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:320)。

主例子中它包含：

```python
MambaHybridAttnMetadata(
    is_prefilling=[False, True],
    num_accepted_tokens=None,
    num_decode_draft_tokens_cpu=None,
)
```

**这还不是最终的 `KimiK3KDAMetadata`。**它是传给公共 metadata 构建过程的模型专用参数包。

这个参数包提供两类接口：

- `get_extra_common_attn_kwargs()`：提供公共字段 `is_prefilling`。
- `get_extra_attn_kwargs()`：针对 Mamba/GDN 等适用 builder，提供接受计数和 draft 数。

见 [mamba_hybrid.py:40](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:40) 至第 71 行。

Kimi-K3 的 builder 继承 `GDNAttentionMetadataBuilder`，因此属于后一类参数的接收者。见 [kda_metadata.py:302](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:302)。

<a id="v2-hybrid-prepare-attn-step7"></a>

#### 7. 第六步：按 cache group、AttentionGroup 构建最终 metadata

随后调用公共函数：

```python
attn_metadata = build_attn_metadata(
    attn_groups=attn_groups,
    num_reqs=num_reqs,
    num_tokens=num_tokens,
    ...
    block_tables=block_tables,
    slot_mappings=slot_mappings,
    model_specific_attn_metadata=mamba_attn_metadata,
)
```

完整调用见 [mamba_hybrid.py:325](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:325)。

内部有两个层次。

##### 7.1 每个 KV cache group 创建公共 metadata

公共函数取出当前 group 的：

```python
block_table = block_tables[i]
slot_mapping = slot_mappings[i]
```

然后构造 `CommonAttentionMetadata`。

见 [attn_utils.py:500](D:/Code/vllm-github/vllm/v1/worker/gpu/attn_utils.py:500)、[attn_utils.py:526](D:/Code/vllm-github/vllm/v1/worker/gpu/attn_utils.py:526)。

本例的共同内容包括：

```text
num_reqs              = 2
num_actual_tokens     = 3
query_start_loc       = [0, 1, 3]
seq_lens              = [6, 4]
max_query_len         = 2
max_seq_len           = 6
is_prefilling         = [False, True]
```

不同 group 的差异主要体现在各自的 block table、slot mapping 等缓存信息上：

```text
Full Attention group → 使用 Full Attention 的缓存映射
KDA group            → 使用 Mamba/KDA 的缓存映射
```

**不会把 Full Attention 的物理 block 20，误当成 KDA 的物理 state block 31。**

##### 7.2 每个 AttentionGroup 调用自己的 builder

随后遍历当前 cache group 下的 `AttentionGroup`，获取相应 builder，调用构建方法。见 [attn_utils.py:549](D:/Code/vllm-github/vllm/v1/worker/gpu/attn_utils.py:549) 至第 575 行。

对于 Kimi-K3：

```text
CommonAttentionMetadata
        +
Mamba 专用参数
        +
builder.mamba_aligned_state_indices
        ↓
KimiK3KDAMetadataBuilder.build()
        ↓
KimiK3KDAMetadata
```

Kimi-K3 builder 在 align 模式下，直接使用预先计算的：

```python
block_table_tensor = self.mamba_aligned_state_indices[:m.num_reqs]
```

见 [kda_metadata.py:375](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:375)。

因此，本例实际使用的 state IDs 就是：

```python
[[31], [40]]
```

而不是直接把完整的：

```python
[[30, 31, 32], [40, 41, 42]]
```

当作本轮起始状态。

##### 7.3 本例中 Kimi-K3 builder 会得出什么？

在不启用投机解码的主例子中：

- B 的 query 长度是 1，并且有历史状态，属于 decode。
- A 的 query 长度是 2，属于 prefill 路径。

因此关键结果可以概括为：

```python
num_decodes = 1
num_decode_tokens = 1

num_prefills = 1
num_prefill_tokens = 2

num_spec_decodes = 0

non_spec_state_indices_tensor = [31, 40]
non_spec_query_start_loc = [0, 1, 3]
```

分类逻辑及非投机 state 索引生成见 [kda_metadata.py:422](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:422) 至第 458 行。

其中 `non_spec` 表示“不是 speculative 分组”，**不等于只包含 prefill**。本例 B 的普通 decode 和 A 的 prefill 都属于这个非投机集合。

##### 7.4 按层名登记结果，同组层共享 metadata

构建结果最终这样放入字典：

```python
for layer_name in attn_group.layer_names:
    attn_metadata[layer_name] = metadata
```

见 [attn_utils.py:578](D:/Code/vllm-github/vllm/v1/worker/gpu/attn_utils.py:578)。

假设两个 KDA 层属于同一个 `AttentionGroup`：

```python
attn_metadata = {
    "layer_L.self_attn": kda_metadata,
    "layer_M.self_attn": kda_metadata,
    "layer_N.self_attn": full_attention_metadata,
}
```

这里层名只是示意。前两项引用同一个 metadata 对象，但两层自己的 `kv_cache` 数据依然独立。

另外，当前代码还对**相同 spec、相同 builder 类型且支持更新 block table 的 Mamba groups**做复用：后续 group 可以复用 batch 级 metadata，再更新自己的缓存映射。并非任何情况下都重新完整构建。见 [attn_utils.py:552](D:/Code/vllm-github/vllm/v1/worker/gpu/attn_utils.py:552)。

<a id="v2-hybrid-prepare-attn-step8"></a>

#### 8. 第七步：如果启用 RecoverSSM，记录本轮 metadata

方法最后还有：

```python
if self.recoverssm is not None:
    self.recoverssm.record_step(
        attn_metadata, attn_groups, for_capture=for_capture
    )

return attn_metadata
```

见 [mamba_hybrid.py:344](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:344)。

`record_step()` 会：

1. 遍历各个 `AttentionGroup`。
2. 从该组第一层的字典项取得 metadata，避免按每层重复收集同组对象。
3. 如果它属于 `RecoverSSMMetadata`，保存到本轮 `_step` 中。
4. capture 时不保留本轮记录，而是清空 `_step`。

见 [recoverssm.py:19](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/recoverssm.py:19)。

**此时只是记录，尚未提交接受后的 state。**后续 `commit_step()` 才根据实际采样/接受结果调用 metadata 的状态提交接口。见 [recoverssm.py:38](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/recoverssm.py:38)。

<a id="v2-hybrid-prepare-attn-step9"></a>

#### 9. 把整个例子串起来

```text
输入：
    请求顺序                  [B, A]
    请求持久槽位              [7, 3]
    本轮 query 长度           [1, 2]
    query_start_loc           [0, 1, 3]
    seq_lens                  [6, 4]
              │
              ▼
确定本轮大小和请求身份：
    num_reqs=2，num_tokens=3
    is_prefilling=[False, True]
              │
              ▼
准备投机辅助信息：
    本例未启用 → 两个字段为 None
              │
              ▼
计算 align state IDs：
    B：逻辑列 1 → 物理 block 31
    A：逻辑列 0 → 物理 block 40
              │
              ▼
封装 MambaHybridAttnMetadata
              │
              ▼
按 cache group 创建 CommonAttentionMetadata
              │
              ▼
各 AttentionGroup 调用自己的 builder
    KDA：1 个 decode + 1 个 prefill，state IDs=[31,40]
    Full Attention：构建对应后端的 metadata
              │
              ▼
返回：
    {层名: 对应 metadata}
```

所以，这个方法可以理解为：**把“请求在做什么”“本轮有哪些 token”“历史状态在哪里”三类信息汇总，再交给具体 backend 的 builder 翻译成执行所需的 metadata。**

以上是当前代码的静态执行推演；示例 block ID 和 block size 为说明索引关系而设定，没有运行 GPU 验证。

<oai-mem-citation>
<citation_entries>
MEMORY.md:409-409|note=[Follow v2 runner only analysis boundary]
</citation_entries>
<rollout_ids>
</rollout_ids>
</oai-mem-citation>

---

<a id="recoverssm-step-role"></a>

## 问题：RecoverSSMState 的 self._step 后续有什么作用

<a id="recoverssm-step-role-question"></a>

### 原问题

> RecoverSSMState中的self.\_step字段，后面有什么作用呢？简单回答即可

<a id="recoverssm-step-role-answer"></a>

### 完整回答

`RecoverSSMState.self._step` 用于**暂存本轮的 RecoverSSM metadata，供本轮验证结束后提交正确的历史状态**。

过程是：

```text
prepare_attn()
    → record_step()：将本轮 metadata 存入 self._step
    → forward + 采样/验证：确定实际接受多少 token
    → commit_step()：取出 self._step，提交接受位置对应的 state
```

`commit_step()` 对其中每份 metadata 调用：

```python
metadata.commit_recoverssm_state(num_sampled)
```

如果返回了 align 后处理信息，还会更新请求的运行态列号，并将接受偏移重置为中性值，供下一轮使用。

**`self._step` 保存的是 metadata 引用，不是 SSM 状态数据本身。**它在 `commit_step()` 取出后立即清为 `None`，避免被下一轮误用。

代码见 [recoverssm.py:19](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/recoverssm.py:19)、[recoverssm.py:46](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/recoverssm.py:46)。

---

<a id="kda-partition-fields"></a>

## 问题：请求级 partition 如何得到 KimiK3KDAMetadata——实例与字段速查

<a id="kda-partition-fields-scope"></a>

### 1. 合并问题与结论

本节合并最近两个问题：

1. “第二阶段：请求级 partition”，vLLM 与 vLLM-Ascend 分别如何实现？
2. 返回的 `KimiK3KDAMetadata` 各字段是什么意思？

> 本节代码基线（2026-10-31）：vLLM `5829ca82e82ec0b17c3da0100446cbca25cb1149`；vLLM-Ascend `e131256399c84309c72ad2592b8c211d366f6d25`。仅讨论 v2 runner。以下为静态源码推演，未执行 GPU/NPU 数值验证；示例编号为假设值。

**partition 是先给请求分组，再生成各组的 token 索引、请求边界和状态块索引；`KimiK3KDAMetadata` 就是保存这些结果的“本轮计算说明书”。它不是 KV/SSM 状态数据本身。**

上游主体位于 [KimiK3KDAMetadataBuilder.build():359](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:359)。Ascend GLM RecoverSSM 的 builder 继承它，并直接调用 `super().build()`，因此核心请求划分是复用的，见 [recoverssm_metadata.py:36](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_metadata.py:36)。

```text
v2 model_state.prepare_attn
    → AttentionGroup 的 builder
    → 请求划分：spec / active non-spec
    → token 索引 + 状态索引 + 子批次边界
    → 返回 KimiK3KDAMetadata
    → forward 根据这些描述执行计算
```

v2 调用入口见 [model_runner.py:1996](D:/Code/vllm-github/vllm/v1/worker/gpu/model_runner.py:1996)。Ascend 的 RecoverSSM builder 选择见 [gdn_attn_builder.py:1306](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:1306)。

<a id="kda-partition-fields-example"></a>

### 2. 三个请求的完整例子

假设开启 RecoverSSM，最大 draft 数为 2；非 capture、无 PCP、无 graph padding，缓存模式为 `none`。本轮输入顺序为 B、C、A：

| batch 行号 | 请求 | 业务阶段 | 本轮 token 数 | draft 数 | is_prefilling | 物理状态块 |
|---:|---|---|---:|---:|---|---:|
| 0 | B | 普通 decode | 1 | 0 | False | 41 |
| 1 | C | speculative decode | 3 | 2 | False | 73 |
| 2 | A | 已有历史状态的 chunked prefill | 4 | 0 | True | 18 |

```text
原始 token 行号：0   1  2  3   4  5  6  7
token：         b0  c0 c1 c2  a0 a1 a2 a3
请求：           B  └─ C ─┘  └─── A ───┘

query_start_loc = [0,1,4,8]
query_lens      = [1,3,4]
is_prefilling   = [False,False,True]
```

#### 第一步：从 draft 标记得到初始分类

上游 model state 通常把普通 decode 标为 `0`；Ascend 此处通常标为 `-1`：

```text
上游 draft 标记：[ 0, 2,-1] → >=0 → [True, True, False]
Ascend 标记：   [-1, 2,-1] → >=0 → [False,True, False]
```

来源分别见 [上游 mamba_hybrid.py:281](D:/Code/vllm-github/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:281) 和 [Ascend mamba_hybrid.py:444](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/v2/model_states/mamba_hybrid.py:444)。

#### 第二步：RecoverSSM 把活动普通 decode 也纳入 spec 分支

在已启用 speculative 路径且 draft 标记非 `None` 的前提下，RecoverSSM 继续执行：

```python
active_decode = (~is_prefilling) & (query_lens > 0)
spec_mask = (draft_counts >= 0) | active_decode
spec_mask &= query_lens <= max_draft_tokens + 1
```

本例 `active_decode=[True,True,False]`，允许的最大 query 长度为 3。因此两边最终都得到：

```text
spec_mask = [True,True,False]
spec 请求 = [B,C]
```

**spec 在这里表示验证/状态恢复计算分支，不等于“该请求一定有 draft”。所以普通 decode B 也计入 `num_spec_decodes`。**代码见 [kda_metadata.py:393](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:393)。

#### 第三步：选择活动 non-spec 请求并确定计算路径

```python
active_non_spec = (~spec_mask) & (query_lens > 0)
```

结果为 `[False,False,True]`，只有 A。因为 A 是 prefill 且长度为 4，non-spec 子批次走 prefill 路径。如果活动 non-spec 请求全是真正的单 token decode，才走 packed decode；只要其中有 prefill 或长度不为 1，就统一使用 prefill 路径。见 [kda_metadata.py:476](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:476)。

#### 第四步：为两个子批次准备索引和边界

把请求 mask 按 query 长度展开，得到 token mask：

```text
请求 mask：[T,T,F]
长度：     [1,3,4]
token mask：[T,T,T,T,F,F,F,F]
```

稳定排序生成两组原始 token 行索引，保持每个请求内部 token 顺序不变；同时按请求 mask 选择物理状态块，并对各组 query 长度重新累计：

| 结果 | spec 子批次 | non-spec 子批次 |
|---|---|---|
| 请求 | B、C | A |
| 原始 token 行索引 | `[0,1,2,3]` | `[4,5,6,7]` |
| 子批次 token | `[b0,c0,c1,c2]` | `[a0,a1,a2,a3]` |
| 子批次 query 边界 | `[0,1,4]` | `[0,4]` |
| 物理状态块索引 | `[[41],[73]]` | `[18]` |

请求索引构造见 [kda_metadata.py:524](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:524)，token 稳定划分见 [kda_metadata.py:530](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:530)，状态索引和累计边界见 [kda_metadata.py:549](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:549)。此时只是构造描述；Ascend GLM forward 随后才用 `index_select` 取出实际投影张量，见 [kda.py:559](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:559)。

<a id="kda-partition-fields-core"></a>

### 3. 返回对象的核心字段

通用字段定义见 [gdn_attn.py:93](D:/Code/vllm-github/vllm/v1/attention/backends/gdn_attn.py:93)，KDA 新增字段见 [kda_metadata.py:260](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:260)，返回构造见 [kda_metadata.py:706](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:706)。下面的列表是 tensor 值的简写。

| 字段 | 直接含义 | 本例值 |
|---|---|---|
| `num_prefills` | 走 prefill 分支的请求数 | `1` |
| `num_prefill_tokens` | prefill 分支本轮 token 数 | `4` |
| `num_decodes` | 走普通 non-spec decode 分支的请求数 | `0` |
| `num_decode_tokens` | 普通 non-spec decode 分支 token 数 | `0` |
| `num_spec_decodes` | 走 spec 分支的请求数 | `2` |
| `num_spec_decode_tokens` | spec 分支 token 数，包含基础 token 和 draft | `4` |
| `num_actual_tokens` | 本轮 metadata 描述的总 token 数 | `8` |
| `spec_token_indx` | spec token 对应原始输入的行号 | `[0,1,2,3]` |
| `non_spec_token_indx` | non-spec token 对应原始输入的行号 | `[4,5,6,7]` |
| `spec_query_start_loc` | spec 子批次中各请求的累计 token 边界 | `[0,1,4]` |
| `non_spec_query_start_loc` | non-spec 子批次的累计 token 边界 | `[0,4]` |
| `spec_token_start` | spec token 连续时在原始输入中的起点 | `0` |
| `non_spec_token_start` | non-spec token 连续时在原始输入中的起点 | `4` |
| `spec_state_indices_tensor` | 按 spec 请求顺序排列的物理状态块编号 | `[[41],[73]]` |
| `non_spec_state_indices_tensor` | 按 non-spec 请求顺序排列的物理状态块编号 | `[18]` |
| `has_initial_state` | non-spec 请求是否已有可续算的历史状态 | `[True]` |
| `num_accepted_tokens` | 状态/卷积算子使用的 accepted 参数，不是本轮最终验收结果 | RecoverSSM 中为 `[1,1]` |

三个读法最重要：

- `[0,1,4]` 表示 B 使用子批次 `tokens[0:1]`，C 使用 `tokens[1:4]`，不是绝对 position。
- `[[41],[73]]` 是状态块地址索引，不是 recurrent tensor 本身。RecoverSSM 每请求一个 checkpoint 槽，本例 shape 为 `[2,1]`；原生推测路径可能有多个状态槽。
- RecoverSSM 会把 `num_accepted_tokens` 替换成全 1 buffer，见 [kda_metadata.py:598](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:598)。当前轮的实际接受数量在采样后另行传给 commit。

某些索引为 `None` 不等于没有数据：纯 spec batch 不需要混合重排，可以不生成 token 索引；packed non-spec decode 也可以不使用累计 query 边界。图模式下张量还可能包含 padding 行，不应仅凭 `actual` 字段名推断有效范围。

<a id="kda-partition-fields-commit"></a>

### 4. RecoverSSM 提交字段

| 字段 | 含义 | 本例 |
|---|---|---|
| `recoverssm_commit` | 本轮状态提交的位置和请求映射描述 | 包含下面四个子字段 |
| `recoverssm_context` | 执行 commit 的上下文，关联各层、缓存和执行资源 | 由 builder 获取并复用的上下文 |
| `recoverssm_commit.state_indices` | 提交涉及的状态块索引 | `[[41],[73]]` |
| `recoverssm_commit.query_start_loc` | spec 请求的 token 边界，用于定位验证记录 | `[0,1,4]` |
| `recoverssm_commit.request_indices` | spec 子批次行号到原始 batch 行号的映射 | `[0,1]` |
| `recoverssm_commit.align` | align 模式附加信息；非 align 为 `None` | 本例 `None` |

`request_indices` 是原始 **batch 行号**，不是持久请求槽位。`align` 非空时包括 `block_table`（逻辑到物理块映射）、`num_computed_tokens`（本轮前已计算长度）、`block_size`（Mamba 逻辑块的 token 容量）。定义见 [kda_metadata.py:245](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:245)。

简单记忆：`recoverssm_commit` 说明“这一轮提交到哪里”，`recoverssm_context` 负责“实际执行提交”。未启用 RecoverSSM 或没有相关 spec 请求时，这些字段可以为 `None`。

<a id="kda-partition-fields-extra"></a>

### 5. 其他字段速查

这些字段主要服务底层 kernel，初次理解 partition 时可以略过。

| 字段 | 含义及当前上游 KDA builder 的填充情况 |
|---|---|
| `nums_dict` | 按卷积计算块大小组织的任务数量、请求列表、chunk 偏移等 |
| `batch_ptr` | 卷积计算任务对应哪个请求；Python 中为 tensor |
| `token_chunk_offset_ptr` | 卷积任务对应请求内哪个 token chunk；Python 中为 tensor |
| `flashinfer_prefill_query_start_loc` | FlashInfer 使用的 non-spec query 边界，转换为 int64；对应 backend 启用时构造 |
| `flashinfer_prefill_seq_order` | FlashInfer 按 query 长度降序排列后的请求顺序；按条件构造 |
| `checkpoint` | prefill 中间缓存状态的保存描述，不是模型权重 checkpoint；无相应计划时可以为 None |
| `flashinfer_checkpoint_plan` | FlashInfer 中间状态输出计划；当前 KDA builder 未显式填充，默认 None |
| `spec_sequence_masks` | 通用设备端请求级 spec mask；当前 KDA 返回时显式为 None |
| `spec_sequence_masks_cpu` | 通用 CPU 请求级 spec mask；当前 KDA 返回时默认 None，内部用过不代表返回时保留 |
| `uniform_spec_sequence_length` | spec 请求统一长度；当前 KDA 默认 None |
| `chunk_indices` / `chunk_offsets` | FLA prefill 分块索引与偏移；当前 KDA builder 默认 None，由 KDA prefill 包装层准备自己的分块信息 |
| `prefill_query_start_loc` | 仅 prefill 部分的 query 边界；上游 KDA builder 默认 None |
| `prefill_state_indices` | 仅 prefill 部分的状态块索引；上游 KDA builder 默认 None |
| `prefill_has_initial_state` | 仅 prefill 部分的历史状态标记；上游 KDA builder 默认 None |
| `aiter_prefill_metadata` | AITER prefill 专用描述；当前 KDA 默认 None |

卷积辅助字段构造见 [kda_metadata.py:604](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:604)，FlashInfer 和 checkpoint 构造见 [kda_metadata.py:685](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:685)。上表“默认 None”指上游刚返回时；Ascend 可以随后补充 `prefill_*` 和 NPU 专用描述。

<a id="kda-partition-fields-ascend"></a>

### 6. Ascend 的差异与边界情况

#### Ascend RecoverSSM：共享 partition，前后做适配

| 时机 | Ascend 处理 | 为什么需要 |
|---|---|---|
| 调用父类前 | 把实际请求之后的 query span 压成 0，并把 padding draft 标记设为 -1 | 防止 FIA padding 行进入真实采样/commit 请求映射 |
| 调用父类期间 | 暂时关闭上游 CUDA graph staging | 复用划分算法，不执行 CUDA 专用 staging |
| 父类返回后 | 增加 `spec_decode_metadata`、`non_spec_prefill_metadata`、`non_spec_decode_metadata` 等 NPU 算子描述，并按条件 stage 持久 buffer | 让同一套划分结果能供 Ascend 算子和图执行使用 |

例如真实请求仍为 B、C、A，后面有两个 FIA padding 请求：

```text
规范化前 query_start_loc：[0,1,4,8,11,14]
规范化后 query_start_loc：[0,1,4,8, 8, 8]
规范化后 query_lens：     [1,3,4,0,0]
```

后两行因为 `query_len=0`，不会进入活动请求集合。实现见 [recoverssm_metadata.py:39](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_metadata.py:39)、[recoverssm_metadata.py:56](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_metadata.py:56)、[recoverssm_metadata.py:76](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/recoverssm_metadata.py:76)。

#### 普通 Ascend GDN 不能套用 RecoverSSM 的分类结果

普通 GDN builder 不执行上述 RecoverSSM 的“补入活动普通 decode”规则。在同一个 B、C、A 例子里：

| 路径 | B 普通 decode | C 带 draft | A prefill |
|---|---|---|---|
| 上游 KDA RecoverSSM | spec | spec | non-spec prefill |
| Ascend GLM RecoverSSM | spec | spec | non-spec prefill |
| 普通 Ascend GDN，本例有 draft | non-spec prefill kernel | spec | non-spec prefill |

普通 Ascend GDN 在混合 spec 场景下，让 non-spec 请求共用 prefill 路径，因此 B 业务上仍是 decode，但计入 prefill 计算分支。见 [gdn_attn_builder.py:341](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:341)、[gdn_attn_builder.py:748](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py:748)。

#### 没有 spec 请求或全部为 spec 时

- 没有 spec 请求：上游 KDA 用“是否有历史状态”和 query 长度区分 prefill/decode。首个单 token prompt 仍应走 prefill；已有历史的单 token continuation 可以走 decode。共享 splitter 依赖已排序的 batch，不是任意顺序的通用重排器。见 [kda_metadata.py:423](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:423)、[utils.py:853](D:/Code/vllm-github/vllm/v1/attention/backends/utils.py:853)。
- 全部为 spec：直接使用连续的请求状态行和 query 边界，不必生成混合 token 重排索引。见 [kda_metadata.py:505](D:/Code/vllm-github/vllm/models/kimi_k3/nvidia/kda_metadata.py:505)。

**最终只需记住四组字段：`num_*` 回答“多少”；`*_token_indx` 和 `*_query_start_loc` 回答“token 在哪里”；`*_state_indices_tensor` 回答“状态在哪里”；`recoverssm_commit` 回答“结束后怎样提交”。**


---

## 追加问答：Qwen3.6 GDN 与 GLM5Next KDA 单 token 计算逐步对照（2026-11-04）

### 问题

请你结合本机目录 D:\Code\vllm-ascend\vllm-ascend 和 D:\Code\vllm-github的代码内容【有文件更新，要重新扫描】，帮我看看：vllm-ascend当前支持GLM5的KDA计算，同时也支持Qwen3.6-35B-A3B模型的GDN计算。请你列出一个表格，将一个 token 在一个 GDN 层 或KDA层中的计算过程细致地列出来，并且注明异同点。并且每一行都要给出KDA 和GDN计算的代码出处。开始做吧。  


### 回答

**重新扫描后，两条路径的核心递推可以统一为“衰减旧状态 → 预测当前 value → 计算 correction → 外积更新 → 用 query 读取”，但它们在输入投影、衰减门的形状和公式、head 对应关系、Q/K 归一化，以及输出门控上都有具体差异。**

首先限定本次分析对象，避免将不同实现混在一起：

- **GDN**：`Qwen/Qwen3.6-35B-A3B` 对应的 Qwen3.5 MoE 架构，在 Ascend 上执行的 `AscendGatedDeltaNetAttention`。
- **KDA**：当前仓库的 **`Glm5NextLinearAttention`**，即 `glm5_next` 系列的 KDA 实现。它不能泛指所有叫“GLM5”的架构，也不是上一轮的 Kimi-K3 实现。
- 主表分析 **普通 decode 中，一个请求的一个 token**。默认 TP=1、PCP=1；从已经送入线性注意力模块的 `hidden_states` 开始，到输出投影结束。外层 RMSNorm、残差、MoE、mHC 不属于这张表的范围。
- 采用非 310P compatibility 的 Ascend 路径，且主表不启用 RecoverSSM；后文单独说明投机验证的区别。

本次重新读取的版本为：

| 仓库 | 当前提交 | 工作区情况 |
|---|---|---|
| `D:\Code\vllm-ascend\vllm-ascend` | `bee583c95f7e3222fd79a4deba206a6b2d9694b3` | 无本地改动 |
| `D:\Code\vllm-github` | `5225a1f17f9cf721efd5ad793e6b63798ca30306` | 仅有未跟踪的 `.opencode/` |
| 补充检查的 `D:\Code\flash-linear-attention-npu` | `b19bf2a067b84eee7d44adc8f4f046a850ad9871` | 仅有未跟踪的 `.codegraph/` |

第三个仓库是必要的补充证据：**当前两条普通 decode 路径都调用外部 `fla_npu` AscendC 算子**。前两个仓库能证明调用参数和数据流，第三个仓库才包含矩阵更新的底层实现。以下会明确标注 FLA kernel；本次未验证它与某个运行环境已安装的二进制版本一致。

**先确认实际调用链**

v2 runner 的入口由 [worker.py:596–608](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/worker/worker.py:596) 选择。

Qwen 路径中，上游 [qwen3_5.py:147–154](D:/Code/vllm-github/vllm/model_executor/models/qwen3_5.py:147) 创建 `QwenGatedDeltaNetAttention`，Ascend patch 将其 `forward` 和 `_forward_core` 替换为 NPU 实现，见 [patch_qwen3_5.py:215–225](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/patch/worker/patch_qwen3_5.py:215)。

GLM 路径中，模型直接为 KDA 层创建 `Glm5NextLinearAttention`，见 [glm5next/model.py:320–328](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/model.py:320)。

```text
v2 NPUModelRunner
  │
  ├─ Qwen3.5 MoE 架构（Qwen3.6-35B-A3B）
  │    └─ QwenGatedDeltaNetAttention
  │         └─ Ascend patch：forward / _forward_core
  │              └─ fla_npu.recurrent_gated_delta_rule
  │
  └─ Glm5Next
       └─ Glm5NextLinearAttention
            └─ recurrent_kda 包装
                 └─ run_recurrent_kda
                      └─ fla_npu.recurrent_kda
```

**阅读主表前，先统一符号和形状**

令 $x_t$ 是当前 token 进入注意力模块的 hidden state。为了与实际 kernel 对齐，统一使用：

$$
S_t\in\mathbb{R}^{V\times K},\qquad
q_t,k_t\in\mathbb{R}^{K},\qquad
v_t,u_t,o_t\in\mathbb{R}^{V}
$$

也就是说，**状态矩阵的行是 value 维度，列是 key 维度**。

对于 Qwen3.6-35B-A3B，在 TP=1 时：

- $x_t:[2048]$。
- Q/K：各 `[16,128]`。
- V、输出门控 $z$：各 `[32,128]`。
- 状态衰减输入 $a$、更新门输入 $b$：各 `[32]`。
- 整层 recurrent state：逻辑形状 `[32,128,128]`，每个 value head 一个矩阵。

Qwen 的维度读取见 [qwen_gdn_linear_attn.py:705–711](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:705)，状态方向见 [mamba_utils.py:288–292](D:/Code/vllm-github/vllm/model_executor/layers/mamba/mamba_utils.py:288)。

GLM KDA 的 head 数没有在问题中给定具体权重配置，下面记为 $H$。当前实现要求 BF16 激活且 `head_dim=128`，因此：

- Q/K/V：均为 `[H,128]`。
- 状态衰减输入 `g1`、输出门控输入 `g2`：均为 `[H,128]`。
- 更新门输入 `beta_raw`：`[H]`。
- 整层 recurrent state：逻辑形状 `[H,128,128]`。

约束和 head 配置见 [glm5next/kda.py:273–305](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:273)。实际缓存还包含 page/slot 维度，以上不代表物理分配的完整 shape。

**单 token 逐步对照表**

表内的运算顺序是便于理解的数据依赖顺序；实际实现会融合部分操作，并非每一行都单独启动一个 kernel。

| 步骤 | Qwen GDN：计算过程与源码 | GLM5Next KDA：计算过程与源码 | 异同点 |
|---|---|---|---|
| **1. 输入投影** | 通常计算 `in_proj_qkvz(x)` 与 `in_proj_ba(x)`，得到 Q/K/V、输出门 $z$、更新门输入 $b$、衰减输入 $a$。Qwen3.5 使用非 interleaved 布局。存在独立 QKV/Z 投影兼容分支。见 [GDN:392–412](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:392)。 | 一次合并 GEMM：`in_proj_qkvbfg_a(x)`，拆成 `qkv, beta_raw, f_a, g_a`。其中 `f_a`、`g_a` 各只有 128 维。见 [KDA:457–467](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:457)，投影宽度见 [KDA:307–325](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:307)。 | 都从当前 $x_t$ 产生内容和门控。**GLM 不是直接一次投影得到最终两个向量门，而是先产生两个中间向量。** |
| **2. 形成状态衰减的原始输入** | $a_t=W_ax_t$，每个 value head 一个标量，本模型得到 `[32]`。`a` 从 BA 投影拆出。见 [GDN:408–412](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:408)、[上游 BA 定义:758–763](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:758)。 | `g1=f_b_proj(f_a)`，即 $r_t=W_{f_b}(W_{f_a}x_t)$，再 reshape 为 `[1,T,H,128]`。这两次投影之间代码没有插入激活。见 [KDA:475–476](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:475)。 | **GDN：每 head 一个原始标量；GLM KDA：每 head、每 key 维度一个原始值。** GLM 使用两级投影。 |
| **3. 形成输出门的原始输入** | $z_t=W_zx_t$，本模型 `[32,128]`；通常包含在 QKVZ 合并投影中。见 [GDN:402–407](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:402)。 | `g2=g_b_proj(g_a)`，即 $z_t^{KDA}=W_{g_b}(W_{g_a}x_t)$，reshape 为 `[T,H,128]`。见 [KDA:478–480](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:478)。 | 两者输出门都是向量，但生成方式不同。**输出门不参与 recurrent state 更新。** |
| **4. 定位历史缓存** | 从当前 layer 的 metadata 获取请求对应的 state index；`self.kv_cache[0]` 是卷积状态，`[1]` 是 SSM 状态。见 [GDN:487–496](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:487)、[decode:646–656](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:646)。 | 同样从 metadata 取索引；`conv_state, recurrent_state, *records = constant_caches`。必要时将卷积状态转成 AscendC 接口要求的视图。见 [KDA:537–560](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:537)。 | 都维护**卷积历史＋矩阵状态**两类历史。批内 token 行号不是缓存槽号。 |
| **5. Q/K/V 因果卷积与激活** | 对打包后的 Q/K/V 做逐通道 causal convolution，再做 SiLU；Qwen 的卷积宽度为 4。调用 `causal_conv1d_update`，同时更新卷积历史。见 [GDN:642–658](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:642)。 | Q/K/V 分别有卷积权重，但运行时拼成一个 QKV 卷积调用；同样做 SiLU 并更新历史。见 [KDA 合并权重:562–580](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:562)、[decode:647–659](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:647)、[SiLU 参数:69–79](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/ops/causal_conv1d.py:69)。 | 都是**逐通道时间卷积**，拼接 QKV 不意味着 Q/K/V 之间进行通道混合。状态门、更新门和输出门不经过此卷积。 |
| **6. 拆分 Q/K/V 并建立 head 对应** | 得到 Q/K `[1,T,16,128]`、V `[1,T,32,128]`。value head $h_v$ 使用 Q/K head $\lfloor h_v/2\rfloor$。见 [GDN:678–685](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:678)、[FLA GDN head 映射:484–485](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:484)。 | Q/K/V 各拆出 `local_projection_size`，均 reshape 为 `[1,T,H,128]`。见 [KDA:659–662](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:659)。 | **Qwen 是 16 组 Q/K 对应 32 组 V/state；这里的 GLM KDA 是相同 head 数的一一对应。** |
| **7. Q/K L2 归一化** | 在 recurrent 算子外调用 `l2norm_fwd`：$\hat q=q/\sqrt{\sum q_i^2+\epsilon}$，K 同理，默认 $\epsilon=10^{-6}$。见 [GDN:894–897](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:894)、[归一化实现:95–101](D:/Code/vllm-github/vllm/third_party/flash_linear_attention/ops/l2norm.py:95)。 | 打开 `use_qk_l2norm_in_kernel=True`，在 AscendC 内部执行：非零向量除以实际 L2 norm，零向量保持零。见 [KDA 调用:49–50](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/kda.py:49)、[FLA KDA:458–474](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:458)。 | 都归一化 Q/K，**但当前位置、epsilon 规则和中间舍入不同**。不要假定逐位相同。 |
| **8. Query 缩放** | $q'_t=\hat q_t/\sqrt K$，调用端传 `scale=K**-0.5`，底层缩放 Q。见 [GDN:898–906](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:898)、[FLA GDN:245](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:245)。 | 同样 $q'_t=\hat q_t/\sqrt K$。见 [KDA 参数:46](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/kda.py:46)、[FLA KDA:585–589](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:585)。 | 相同。$K=128$ 时缩放约为 0.088388。K 本身不乘这个 query scale。 |
| **9. 更新强度 $\beta$** | $\beta_{t,h}=\sigma(b_{t,h})$。在独立 gating kernel 中用 FP32 计算，再转为 beta 输出 dtype。见 [GDN 调用:690](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:690)、[gating:54–56](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/triton/fused_gdn_gating.py:54)。 | $\beta_{t,h}=\sigma(\text{beta\_raw}_{t,h})$。普通 decode 保留 raw beta，由 recurrent kernel 内部计算 sigmoid。见 [KDA:469–474](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:469)、[FLA KDA:927](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:927)。 | 数学形式相同，均是每 head 一个标量。不同在融合位置和中间 dtype。 |
| **10. 计算 log-decay** | $\ell_{t,h}=-e^{A_{\log,h}}\operatorname{softplus}(a_{t,h}+d_h)$。输出为 FP32 的 `[1,T,32]`。见 [GDN gating:43–52](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/triton/fused_gdn_gating.py:43)、[输出 dtype:79–80](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/triton/fused_gdn_gating.py:79)。 | 当前 GLM 使用 bounded gate：$\ell_{t,h,j}=L\,\sigma(e^{A_{\log,h}}(r_{t,h,j}+d_{h,j}))$，其中 $-5\le L<0$。见 [GLM 约束:282–283](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:282)、[FLA KDA:477–504](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:477)。 | **不只是标量与向量不同，门函数本身也不同：Qwen 是负 softplus，GLM 是有界 sigmoid。** |
| **11. 衰减旧状态** | 先令 $\alpha=e^\ell$，然后 $\bar S_{v,k}=\alpha S_{v,k}$，整个 head 的矩阵乘同一个标量。见 [FLA GDN:406–407](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:406)。 | 先令 $d_k=e^{\ell_k}$，然后 $\bar S_{v,k}=S_{v,k}d_k$，即按 key 列衰减。见 [FLA KDA exp:594](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:594)、[状态衰减:803](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:803)。 | **核心递推差异：GDN 整矩阵同率遗忘；KDA 各 key 维度独立遗忘。** |
| **12. 用当前 key 读取旧记忆** | $\hat v_t=\bar S_t\hat k_t$，每个 value 维度沿 key 维度求和。见 [FLA GDN:415–417](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:415)。 | 同样 $\hat v_t=\bar S_t\hat k_t$。见 [FLA KDA:805–807](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:805)。 | 运算形式相同，但使用的是**衰减之后**的状态；衰减方式不同，预测值通常不同。 |
| **13. 计算预测误差** | $e_t=v_t-\hat v_t$。见 [FLA GDN:419](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:419)。 | 同样 $e_t=v_t-\hat v_t$。见 [FLA KDA:809](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:809)。 | 相同。这一步体现 delta rule：写入的是预测误差，不是直接累加原始 V。 |
| **14. 计算 correction** | $u_t=\beta_t e_t$，shape 为 `[128]`/value head。见 [FLA GDN:421](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:421)。 | 同样 $u_t=\beta_t e_t$，shape 为 `[128]`/head。见 [FLA KDA:811](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:811)。 | 相同形式。**correction 已包含 beta，也依赖此前的状态。** |
| **15. 外积写入新记忆** | $\Delta S_t=u_t\hat k_t^\top$，$S_t=\bar S_t+\Delta S_t$。见 [FLA GDN:423–425](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:423)。 | 同样 $S_t=\bar S_t+u_t\hat k_t^\top$。见 [FLA KDA:813–815](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:813)。 | 都是一个 rank-1 外积更新。**不是 Q×K 的 token 间注意力分数矩阵。** |
| **16. 用 query 读取新状态** | $o_t=S_tq'_t$，得到 `[128]`/value head，整 token 输出 `[32,128]`。见 [FLA GDN:427–429](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:427)。 | 同样 $o_t=S_tq'_t$，整 token 输出 `[H,128]`。见 [FLA KDA:817–819](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:817)。 | 相同，读取的是**已写入当前 token 信息的新状态**，不是更新前的状态。 |
| **17. 保存 recurrent state** | 按 metadata 指定的状态槽写回 $S_t$。Qwen 的配置默认采用 FP32 SSM state；底层也有按 state dtype 转换的逻辑。见 [FLA GDN:430–435](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:430)、[写回:515–531](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.h:515)。 | 调用明确设置 `inplace_final_state=True`、`state_v_first=True`；将结果写回对应 VK 状态槽。见 [KDA 参数:47–49](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/kda.py:47)、[FLA KDA:821–837](D:/Code/flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/op_kernel/recurrent_kda.h:821)。 | 普通 decode 都持久化当前状态。**输出归一化、输出门控不会再修改这个状态矩阵。** |
| **18. 对输出做逐 head RMSNorm** | 对 $o_t$ 的 value 维度做 RMSNorm，先 norm 后 gate。见 [GDN:450–455](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:450)、[上游 norm 配置:818–824](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:818)。 | `o_norm(core_attn_out,g2)`，Ascend 替换实现计算 RMSNorm 后再乘门。见 [KDA:494](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:494)、[NPU RMSNorm:248–263](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/triton/kda/kda.py:248)。 | 都是逐 head 的输出归一化。它与第 7 步 Q/K 的 L2 归一化不是同一个操作。 |
| **19. 输出门控** | $y_t=\operatorname{RMSNorm}(o_t)\odot\operatorname{SiLU}(z_t)$。默认 gate 是 SiLU；实现允许配置其他类型。见 [上游:811–823](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:811)、[Ascend 调用:454](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:454)。 | $y_t=\operatorname{RMSNorm}(o_t)\odot\sigma(g2_t)$。GLM 显式设置 `activation="sigmoid"`。见 [KDA:389](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:389)、[NPU gate:280–282](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/triton/kda/kda.py:280)。 | **Qwen 默认 SiLU，GLM 明确 sigmoid。** 不能把这两个输出门当成完全一样。 |
| **20. 拼接 heads 并输出投影** | 将 `[32,128]` 拼成 `[4096]`，通过 `out_proj` 回到 hidden size `[2048]`。见 [GDN:455–457](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:455)、[上游投影定义:827–834](D:/Code/vllm-github/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:827)。 | 将 `[H,128]` 拼成 `[128H]`，经 `o_proj` 回到 GLM 的 hidden size。见 [KDA:495–496](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:495)、[定义:390–395](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:390)。 | 结构相同，宽度由模型配置决定。TP>1 时还涉及 RowParallelLinear 的输出归约，主表 TP=1 不展开通信。 |

**把最关键的状态计算收拢成两组公式**

下面的 $\hat k$ 已完成 L2 归一化，$q'$ 已完成归一化和 $1/\sqrt K$ 缩放。

Qwen GDN：

$$
\ell_t=-e^{A_{\log}}\operatorname{softplus}(a_t+d),
\qquad
\alpha_t=e^{\ell_t},
\qquad
\beta_t=\sigma(b_t)
$$

$$
\boxed{
\begin{aligned}
\bar S_t &= \alpha_t S_{t-1}\\
\hat v_t &= \bar S_t\hat k_t\\
u_t &= \beta_t(v_t-\hat v_t)\\
S_t &= \bar S_t+u_t\hat k_t^\top\\
o_t &= S_tq'_t
\end{aligned}
}
$$

当前 GLM5Next KDA：

$$
r_t=W_{f_b}(W_{f_a}x_t)
$$

$$
\ell_{t,j}
=
L\,\sigma\!\left(e^{A_{\log}}(r_{t,j}+d_j)\right),
\qquad
D_t=\operatorname{diag}\!\left(e^{\ell_{t,1}},\ldots,e^{\ell_{t,K}}\right)
$$

$$
\boxed{
\begin{aligned}
\bar S_t &= S_{t-1}D_t\\
\hat v_t &= \bar S_t\hat k_t\\
u_t &= \beta_t(v_t-\hat v_t)\\
S_t &= \bar S_t+u_t\hat k_t^\top\\
o_t &= S_tq'_t
\end{aligned}
}
$$

两者共有的结构是后四行，最核心的不同是第一行：

- GDN 使用一个标量控制整个 head 的历史保留程度。
- KDA 使用 $K$ 个衰减系数，分别控制状态矩阵的各个 key 列。
- 因为预测 $\hat v_t$ 使用衰减后的状态，所以 gate 的差异还会继续影响 correction，而不只是最后矩阵上多乘一个向量。

另外，GLM 这里的 $L$ 约束的是 **log-decay**：

$$
L<\ell_{t,j}<0
\quad\Longrightarrow\quad
e^L<e^{\ell_{t,j}}<1
$$

例如若配置 $L=-5$，衰减系数的理论下界约为 $e^{-5}=0.006738$。这是当前 GLM bounded gate 的特征，不能泛化成所有 KDA 模型都采用这一门函数。

**有三个容易混淆的“门”，需要明确分开**

| 门 | 作用对象 | 是否影响未来 token 的 recurrent state |
|---|---|---|
| 状态衰减门：GDN 的 $\alpha$，KDA 的 $D$ | 旧状态矩阵 | 是 |
| 更新门：$\beta$ | 当前预测误差／correction | 是 |
| 输出门：Qwen 的 SiLU($z$)，GLM 的 sigmoid($g2$) | 当前 attention 输出 | 不直接修改状态矩阵 |

其中，**GLM 源码里的 `g1` 是状态衰减的原始输入，`g2` 是输出门的原始输入**，不要因为都叫 `g` 就混成一个门。二者分别生成于 [kda.py:475–480](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:475)，`g1` 被送入 recurrent core，`g2` 被送入输出 norm。

**切换到 prefill 或 RecoverSSM 时，表中的哪些部分会变化？**

主表描述的是单步递推语义。其他阶段主要改变计算组织和状态写回方式：

| 场景 | GDN 代码路径 | KDA 代码路径 | 与主表的关系 |
|---|---|---|---|
| Prefill | `num_prefills>0` 后进入 chunk/fused chunk 处理，见 [gdn.py:769](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:769) | 调用 `chunk_kda`，见 [kda.py:733–747](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:733) | 多 token 通过分块计算组织；不能认为实际 kernel 一定逐 token 调用主表中的操作。 |
| 普通 speculative verification | 使用多个状态索引和接受长度调用 recurrent 算子，见 [gdn.py:713–733](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:713) | 未开启 RecoverSSM 时调用 `recurrent_kda`，见 [kda.py:691–705](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:691) | 每个验证 token 的递推形式相同，但状态槽选择和写回服务于拒绝回退。 |
| RecoverSSM verification | 本次扫描的 GDN speculative 分支仍是上述普通 recurrent 调用，[gdn.py:718–733](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/ops/gdn.py:718) | `self.use_recoverssm` 时调用 `kda_recoverssm_verify`，保留 checkpoint 并记录更新，见 [kda.py:670–690](D:/Code/vllm-ascend/vllm-ascend/vllm_ascend/models/glm5next/kda.py:670) | KDA 仍计算每步状态和输出，但**第 17 步的持久化方式改变**：验证时不覆盖 checkpoint，接受结果出来后再提交。 |

这次扫描得到的一个具体变化是：当前 GLM KDA 的普通 decode 已通过 `vllm_ascend.ops.kda` 调用 `fla_npu`，不能沿用旧笔记，把本地某个 Triton recurrent 文件默认视为它现在必走的实现。上面的普通递推表引用的是当前调用链及补充检查的 AscendC 源码；RecoverSSM 分支则另外标出。

本次完成的是静态源码核对，没有修改代码，也没有运行 NPU 数值测试。**已经能确定计算公式、投影结构、接口 shape 和状态更新顺序；具体机器选择哪一套设备 kernel，以及浮点误差大小，仍需结合已安装的 `fla_npu` 版本和实际启动配置验证。**
