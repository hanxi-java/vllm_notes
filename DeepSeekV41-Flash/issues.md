# 搜寻 DeepSeek V4.1 Flash 优化议题

> 请你帮我搜寻,在https://github.com/vllm-project/vllm/issues中有哪些和deepseek v4.1 flash模型性能优化的相关issue

<details><summary>6 previous messages</summary>

> 我会从 vLLM 的 GitHub Issues 里检索模型名、简称和相关性能术语，再核对正文与讨论，标明每条 issue 对应的推理阶段、优化方向和当前状态。
>
> <details><summary>Created a file, ran 6 commands, searched the web</summary>
>
> - Ran `Get-Command gh,git,python,curl.exe -ErrorAction SilentlyContinue | Select-Object Name,Source`
>
> - Ran `$ProgressPreference = 'SilentlyContinue'
> $issueQuery = [uri]::EscapeDataString('repo:vllm-project/vllm is:issue "DeepSeek-V4.1-Flash"')
> $apiUrl = 'https://api.github.com/search/issues?q=' + $issueQuery + '&per_page=5'
> $issueSearch = Invoke-RestMethod -Uri $apiUrl -Headers @{'User-Agent'='Codex-issue-research';Accept='application/vnd.github+json'} -TimeoutSec 20
> $issueSearch | Select-Object total_count,incomplete_results
> $issueSearch.items | Select-Object number,title,state | Format-Table -Wrap`
>
> Searched the web for `site:github.com/vllm-project/vllm/issues "DeepSeek" "V4.1" "Flash" performance ...`
>
> - Wrote `./work/issue_lookup.py` (+121 -0)
>
> Searched the web for `site:github.com/vllm-project/vllm/issues "V4.1" "performance optimization" ROCm MI355X MI325X RFC optimization tracking issue Hopper H200 ...`
>
> - Ran `python -X utf8 work/issue_lookup.py search 'model|3|"DeepSeek-V4.1-Flash"' 'label|3|label:DSv4.1' 'version|4|"V4.1" in:title' 'alias|2|"DSV4.1" in:title' 'dspark|2|DSpark in:title'`
>
> - Ran `[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
> python -X utf8 work/issue_lookup.py bodies 57448 63439 57738 57383 62965 69993`
>
> - Ran `[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
> python -X utf8 work/issue_lookup.py bodies 59038 66587 56506`
>
> - Ran `[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
> python -X utf8 work/issue_lookup.py list`
>
> </details>
>
> 已经找到主跟踪单 #57448，以及没有把模型名写进标题、但用 V4.1-Flash 实测的性能 RFC。我会继续核对早期跟踪单是否已迁移，以及讨论里的数字是端到端收益、单个算子耗时，还是尚待验证的目标。
>
> <details><summary>Created 2 files, ran 40 commands, searched the web</summary>
>
> Searched the web for `https://github.com/vllm-project/vllm/issues/56217`
>
> - Ran `python -X utf8 work/issue_lookup.py comments 56217 56389 57448 56400 56892 58233 56797 57738 57383 61830 56506 66587 59038`
>
> - Ran `python -X utf8 work/issue_lookup.py search 'body_v|6|"V4.1" in:body created:>=2026-09-01' 'body_ds|4|"DSV4.1" in:body created:>=2026-09-01' 'body_flat|4|"DSV41" in:title,body created:>=2026-09-01'`
>
> - Ran `python -X utf8 work/issue_lookup.py bodies 56217 56400 61830 63757 70401 65969 62839`
>
> - Ran `python -X utf8 work/issue_lookup.py discussion 56400 56797 61830 57383 57738 58233`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; prior={int(i['number']) for f in CACHE.glob('search_*.json') if 'body_' not in f.name for i in json.loads(f.read_text(encoding='utf-8'))['items']}; print('\n'.join('{} {} {}'.format(n,i['state'],i['title']) for n,i in sorted(read_all().items(),reverse=True) if n not in prior))"`
>
> - Wrote `./work/issue_digest.py` (+25 -0)
>
> - Ran `python -X utf8 work/issue_digest.py match 1300 58799 58624 59109 65359 66949 66873 71767 71516 70233 70222 68711 67688 64401 64307 62100 63363 64824 64100 59498 57228 65358 68034 59305 59054`
>
> - Ran `python -X utf8 work/issue_digest.py last 930 56892 56506 56797 58233 57383 57738 66587 59038`
>
> - Ran `python -X utf8 work/issue_digest.py body 2100 59038 66587 56506 63340 67901 69993 66467 64002 63343 63157 60904 68544`
>
> - Ran `python -X utf8 work/issue_digest.py body 2100 70401 65969 62839 63757 62965 66122 63757 64446 56684 57772 56797 57144`
>
> - Ran `python -X utf8 work/issue_digest.py body 2700 66949 60904 68544 63340 67901 59038 69993 63343`
>
> - Ran `python -X utf8 work/issue_digest.py body 3000 65359 66873 58799 57772 58233 57144 56626`
>
> - Ran `python -X utf8 work/issue_digest.py body 2300 64307 62100 71516 71767 67688 63363 64002 66467`
>
> - Ran `python -X utf8 work/issue_lookup.py search 'path|3|"deepseek_v41" in:title,body created:>=2026-09-01' 'version_flat|3|"DeepSeekV41" in:title,body created:>=2026-09-01' 'infer|2|DeepInfer in:title,body created:>=2026-09-01' 'engram|2|Engram in:title' 'flat_ver|3|V41 in:title,body created:>=2026-09-01'`
>
> - Ran `python -X utf8 work/issue_digest.py body 2400 67901 59038 58799 63157 65618`
>
> - Ran `python -X utf8 work/issue_digest.py body 1700 60904 68544 64824 63363 64192 58233 57772`
>
> - Ran `python -X utf8 work/issue_digest.py comments 420 66587 59038 57738 57383`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; prior={i['number'] for f in CACHE.glob('search_*.json') if not any(f.name.startswith('search_'+a+'_') for a in ('path','version_flat','infer','engram','flat_ver')) for i in json.loads(f.read_text(encoding='utf-8'))['items']}; print('\n'.join('{} {} {}'.format(n,i['state'],i['title']) for n,i in sorted(read_all().items(),reverse=True) if n not in prior))"`
>
> - Ran `python -X utf8 work/issue_digest.py body 2500 67688 64002 66467 69993 63340`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; print('\n'.join(str((i['number'],i['state'],i['title'])) for f in CACHE.glob('search_label_*.json') for i in json.loads(f.read_text(encoding='utf-8'))['items']))"`
>
> - Ran `python -X utf8 work/issue_digest.py match 1000 71126 71122 57413 59665 64100 68016 60904 68544 61024 68034 68711 62839 66122 57144 66949 66467 70401 64446`
>
> - Ran `python -X utf8 work/issue_digest.py body 4700 63363 69993 64192`
>
> - Ran `python -X utf8 work/issue_digest.py body 4500 57383 56797 64446`
>
> - Ran `python -X utf8 work/issue_digest.py body 4100 67688 57772 58233`
>
> - Wrote `./work/issue_events.py` (+24 -0)
>
> - Ran `python -X utf8 work/issue_digest.py body 5800 66467 58799 64446`
>
> - Ran `python -X utf8 work/issue_events.py events 56217 56400 62965`
>
> Searched the web for `https://github.com/vllm-project/vllm/issues/67688`
>
> - Ran `python -X utf8 work/issue_events.py entry 57109 57257 57432 57872 61834 62901 63921 67219`
>
> Searched the web for `https://github.com/vllm-project/vllm/issues/57448`
>
> - Ran `python -X utf8 work/issue_lookup.py search 'perf_direct|4|"V4.1" label:performance created:>=2026-09-01' 'swa|3|"bounded replay" in:body created:>=2026-09-01' 'gvr|2|"GVR" in:title,body created:>=2026-09-01' 'tagflash|3|"DSV4.1-Flash" created:>=2026-09-01'`
>
> - Ran `python -X utf8 work/issue_lookup.py comments 63343 57144 57772 56684 70401 65969 65359 64002 66467 67901`
>
> - Ran `python -X utf8 work/issue_digest.py comments 1150 65359 65969 57772`
>
> - Ran `python -X utf8 work/issue_digest.py last 850 63343 57144 64002 66467 67901 70401 56684`
>
> - Ran `python -X utf8 work/issue_digest.py body 8200 66587`
>
> - Ran `python -X utf8 work/issue_digest.py body 4500 63340 58799 71516`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; names=('swa','tagflash','gvr','perf_direct'); matches=lambda f:any(f.name.startswith('search_'+a+'_') for a in names); prior={i['number'] for f in CACHE.glob('search_*.json') if not matches(f) for i in json.loads(f.read_text(encoding='utf-8'))['items']}; print('\n'.join('{} {} {}'.format(n,i['state'],i['title']) for n,i in sorted(read_all().items(),reverse=True) if n not in prior)); print('distinct',len(read_all())); print([(i['number'], i['title']) for i in json.loads((CACHE/'search_perf_direct_1.json').read_text(encoding='utf-8'))['items']])"`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[63439]['body'].splitlines()[2]); lines=d[58233]['body'].splitlines(); print('\n'.join(lines[-8:])); lines=d[65969]['body'].splitlines(); print('\n'.join(lines[-19:])); print(d[56892]['closed_at']); print(d[56400]['state_reason']); print(d[56506]['state_reason']); print(d[56217]['state_reason'])"`
>
> - Ran `python -X utf8 work/issue_digest.py body 1900 71516 71767 63340 66873 65618 63157 67521`
>
> - Ran `python -X utf8 work/issue_digest.py last 1600 67901 56684 70401`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); lines=d[66467]['body'].splitlines(); j=next(n for n,s in enumerate(lines) if 'DeepSeek-V4.1 Engram**' in s); print('\n'.join(lines[j:j+25])); print(d[62965]['body'][-1450:]); print(d[71516]['created_at'], d[71516]['updated_at']); print(d[57738]['state'], d[57383]['state'])"`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; issue=json.loads((CACHE/'entry_57872.json').read_text(encoding='utf-8')); lines=issue['body'].splitlines(); print('\n'.join(l for l in lines if any(t in l.lower() for t in ('ttft', 'h20','geomean','16384','131072','32768','baseline','benchmark','ms', '1.5x','median', '1 ×','1x','asymmetric')) )[:6400]); a=json.loads((CACHE/'comments_57738_1.json').read_text(encoding='utf-8')); print(a[0]['body'][:2200]); print(next((e['body'][-1500:] for e in json.loads((CACHE/'comments_56892_1.json').read_text(encoding='utf-8')) if e['id']==7267374442),''))"`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print('\n'.join(line for line in d[71767]['body'].splitlines() if any(k in line for k in ('3.45','peak','18.37','GiB','E2E')))[:2500]); print(d[64401]['body'][-800:]); print(d[63340]['body'][-820:]); print(d[56892]['state'],d[70718]['state'],d[63157]['state']); print(d[58233]['comments'])"`
>
> - Ran `python -X utf8 work/issue_events.py entry 63155 56686`
>
> </details>
>
> 有两条容易被标题误导的记录。SM120 的 CUDA Graph 问题已经关闭，作者在结帖时更正了早期判断。MI308X 帖子里“吞吐翻倍”的对照还同时改变了专家并行配置，我会引用后续复测的结果。
>
> <details><summary>Ran 4 commands, searched the web</summary>
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); s=d[66873]['body'].splitlines(); print('\n'.join(l for l in s if any(t in l for t in ('25 GbE','V4.1','25GbE','DGX Spark')) )[:2800]); print(d[63757]['body'][-2100:]); print(d[63439]['state'],d[63757]['state'],d[70401]['state']); i=d[56797]; print(i['body'][-1900:]); print(d[69993]['body'].splitlines()[:6])"`
>
> Searched the web for `https://github.com/vllm-project/vllm/issues/67901#issuecomment-7305965972`
>
> - Ran `python -X utf8 work/issue_lookup.py search 'oct|3|"DeepSeek-V4.1-Flash-1017"' 'spaces|3|"DeepSeek V4.1 Flash"' 'specgb|3|"specialized decode" GB300 in:title,body'`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); ids=[57448,56217,56400,57738,57383,63439,67688,56684,65969,64002,66467,62965,71516,71767,61830,57772,58799,64446,56797,56892,65359,66873,58233,56506,66587,59038,70401,67901,63340,68544,63757,63157,69993]; print('\n'.join('{} {} {} {}'.format(n,d[n]['state'],d[n]['created_at'][:10],d[n]['updated_at'][:10]) for n in ids)); print(len(ids))"`
>
> - Ran `python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; names=('oct','spaces','specgb'); matches=lambda f:any(f.name.startswith('search_'+a+'_') for a in names); prior={i['number'] for f in CACHE.glob('search_*.json') if not matches(f) for i in json.loads(f.read_text(encoding='utf-8'))['items']}; print('new:',[(n,i['title']) for n,i in sorted(read_all().items(),reverse=True) if n not in prior]); print('total',len(read_all())); print('specgb:',[(i['number'],i['title']) for i in json.loads((CACHE/'search_specgb_1.json').read_text(encoding='utf-8'))['items']]); print('\n'.join(l for l in read_all()[63757]['body'].splitlines() if any(q in l for q in ('MI3','speedup','V4.1', '2016', 'Measured')) )[:2100])"`
>
> </details>
</details>

截至 **2026 年 12 月 7 日**，vLLM 上游最值得先看的两条是 **#57448（开放）** 和 **#56217（已关闭）**。前者是 DeepSeek V4.1 的模型总跟踪单，把 MegaAttention、稀疏 Indexer、DeepSelect、Mega-mHC、Mega-Gate、MegaMoE、DSpark 和滑动窗口重放都关联到了具体实现 PR。后者专门记录 DeepSeek-V4.1-Flash 发布初期的高性能算子集成。更早的 #56400 还保留了 Engram、流水线并行和 ROCm 的工作清单。[模型总跟踪 #57448](https://github.com/vllm-project/vllm/issues/57448) · [算子优化跟踪 #56217](https://github.com/vllm-project/vllm/issues/56217) · [早期模型跟踪 #56400](https://github.com/vllm-project/vllm/issues/56400)

我按模型全名、`DSv4.1`、`DSV41` 和 `1017` 版本交叉检索了开放及已关闭的 issue。下面保留能对应到具体性能瓶颈、优化设计或模型实测的条目。表中数字均来自对应作者的测试。

## 1. Prefill、首 token 延迟与 P/D 分离

| 性能问题 | Issue 里值得看的内容 | 状态与链接 |
|---|---|---|
| **长上下文下，GPU 等 CPU** | 16×B200、2P1D、约 130K token 输入、2,048 个并发会话。作者把空转追到主机侧 token ID、block ID 的 Python 列表处理、序列化和垃圾回收。一组 A/B 中，平均输出 token 间隔从 **14.0 ms 降到 9.0 ms**。这是分析 V2 Runner 端到端性能最直接的一条。 | 开放 · [#63439](https://github.com/vllm-project/vllm/issues/63439) |
| **P/D 分离后，最后 128 个 prompt token 由谁算** | 两个 RFC 值得对照读。**#57383** 提议 P 只处理前 `N−128` 个 token，最后 128 个交给 D 首次计算。**#57738** 则让 P 的编码器处理完整 prompt，只保留第 20 层生成共享 KV 和 Indexer 状态所需的投影，再由 D 重放尾窗并初始化 DSpark。后者已有 Mooncake 原型及早期 H20 测量。 | 两条均开放 · [#57383](https://github.com/vllm-project/vllm/issues/57383) · [#57738](https://github.com/vllm-project/vllm/issues/57738) · [原型 PR #57872](https://github.com/vllm-project/vllm/pull/57872) |
| **多 DP rank 的 Prefill 调度不同步** | 某个 rank 积压时开始 prefill，其余 rank 在 MoE 集合通信处一起等，却没处理自己的 prompt。作者提出让整个 DP 组同步放行。在 **4×B300、DP4+EP、突发长上下文流量**下，prefill 吞吐提高 **22%**，高缓存命中请求的中位首 token 延迟从 **2.4 s 降到 0.7 s**。 | 开放 · [#67688](https://github.com/vllm-project/vllm/issues/67688) |
| **新 Prefill 长度触发在线编译** | 8×B200、TP8 下，首次遇到某些 chunk 长度时，DeepGEMM 为输出投影即时编译，单个 prefill step 从约 **0.15 s 拉长到 3.4 s**。讨论了对长度分桶并在启动时预热。适合排查平均吞吐正常、偶发首 token 延迟很高的问题。 | 开放 · [#56684](https://github.com/vllm-project/vllm/issues/56684) |
| **8×H200、并发 8，首 token 等数分钟** | 中文现场报告，给出了完整服务配置和缓存、PCIe、GPU 利用率现象。后续有用户报告在特定集群关闭 Engram CPU offload 后恢复，原帖的根因仍待确认。 | 开放 · [#58233](https://github.com/vllm-project/vllm/issues/58233) · [后续反馈](https://github.com/vllm-project/vllm/issues/58233#issuecomment-6944274640) |

## 2. Decode、稀疏 Indexer、MoE 与多卡通信

| 优化方向 | Issue 里值得看的内容 | 状态与链接 |
|---|---|---|
| **H20 上只对候选块计算 Indexer 分数** | V4.1 的前层已经选出候选块，报告中的 SM90 消费层仍对全上下文打分，再用掩码筛选。**H20、TP8、1M 上下文、约 10 并发**时，第 24、28、32、36 层合计耗时 **8.28 ms/步**，占整个 decode step 约 **20%**。这是研究长上下文稀疏注意力最值得读的一条。 | 开放 · [#61830](https://github.com/vllm-project/vllm/issues/61830) |
| **Hopper 上的 MoE 专家计算** | **#57772** 讨论给 H100/H20 增加融合 MoE 路径，评论里有 V4.1-Flash 的 H20 部署数据。**#58799** 进一步定位到 FP8 CUTLASS MoE 的 kernel 选择。在 H20 EP8、288 个输入 token、均匀路由时，所测 **MoE 算子**从 **1.81 ms 降到 0.56 ms**。 | 两条均开放 · [#57772](https://github.com/vllm-project/vllm/issues/57772) · [#58799](https://github.com/vllm-project/vllm/issues/58799) |
| **mHC 与 AllReduce 融合** | 研究 Attention 输出到 FFN 输入之间的 AllReduce、mHC 和后续消费算子。在 **2×H100、TP2、单 token** 的轮换权重微基准里，原型相对最强对照降低约 **4.7%** 的边界耗时。这个数字对应局部微基准。 | 开放 · [#64446](https://github.com/vllm-project/vllm/issues/64446) |
| **DSpark 推测接受长度偏低** | 2×8 H20、每轮草拟 5 个 token，GSM8K 上平均接受长度为 **2.82**，低于报告者对照的 **3.51**。维护者把问题关联到 FlashInfer 的 DSpark 非因果注意力修复。适合排查启用推测解码后收益偏小。 | 已关闭 · [#56797](https://github.com/vllm-project/vllm/issues/56797) · [维护者回复](https://github.com/vllm-project/vllm/issues/56797#issuecomment-5721889122) |
| **SM120 上 CUDA Graph 与 MoE 后端选择** | RTX PRO 6000 的长篇实测。作者在结帖时确认，后续构建已经能够捕获 decode 图，剩余吞吐差距主要来自 **MoE 后端选择**。长 prefill 的 Xid 31 另开了 #70718。阅读时应以结帖更新为准。 | 主帖已关闭 · [#56892 结帖更新](https://github.com/vllm-project/vllm/issues/56892#issuecomment-7267374442) · [后续 #70718](https://github.com/vllm-project/vllm/issues/70718) |
| **TP 小消息 AllGather** | 针对 Engram、压缩器和 drafter 的频繁 AllGather。作者在 8×RTX 6000D、并发 16 的长上下文测试中报告端到端吞吐提升 **12%–26%**。另一台 PCIe 机器全量切换后出现回退，讨论给出了消息大小、NUMA 拓扑和 kernel 配置的对照。 | 开放 · [#65359](https://github.com/vllm-project/vllm/issues/65359) · [另一台机器的对照](https://github.com/vllm-project/vllm/issues/65359#issuecomment-6949059139) |
| **慢速跨节点 TP** | 在 25 GbE RoCE 上复制部分 Attention 权重，省去相应的跨节点 AllReduce。V4.1-Flash NVFP4、TP4、DSpark 开启时，作者测得并发 32 的总输出吞吐从 **230 增至 315 tok/s**，单并发则略有回退。 | 开放 · [#66873](https://github.com/vllm-project/vllm/issues/66873) |

## 3. Engram、KV Cache 与长上下文并发容量

| 优化方向 | Issue 里值得看的内容 | 状态与链接 |
|---|---|---|
| **HiSparse 选择性卸载共享 KV** | 将第 **2、20** 层拥有的共享 KV 池放在 CPU，decode 时只取选中的行，Indexer K 和滑动窗口状态保留在 GPU。**8×H100、24 个近 1M 上下文会话**下，纯 decode 吞吐从 **548 提到 733–748 tok/s**。同时，实际峰值 batch 从 14 增至 24，P95 decode 步间隔从 **21.9 ms 增至 31.7–33.6 ms**，清楚展示了并发容量与逐步延迟的取舍。 | 开放 · [#65969](https://github.com/vllm-project/vllm/issues/65969) |
| **跨 P/D 实例共享 Engram 表** | Prefill 和 Decode 独立启动、甚至采用不同 TP 布局时，可能各自保留一份巨大的只读主存表。RFC 跟踪跨实例共享、跨 GPU 分片，以及通过 NVLink/RDMA 访问 Engram 的几条实现。 | 开放 · [#64002](https://github.com/vllm-project/vllm/issues/64002) |
| **Engram 磁盘卸载的随机读** | 用批量 `io_uring` 读取并把 I/O 与计算重叠。单台 DGX Station GB300 的 V4.1-Flash 实验中，32K 输入、并发 16 时，原型的首 token 延迟从并行 `pread` 的 **146 s 降到 33.5 s**。同一表还给出了主存卸载的 **29.7 s** 作为参照。 | 开放 · [#66467](https://github.com/vllm-project/vllm/issues/66467) |
| **Decoder replay 图重复占用显存** | GB200、DP4、16K prefill 配置下，decoder replay 图单独预留了约 **5.18 GiB/rank**。该 issue 追踪让 replay 图与模型图在同一条 stream 上捕获、复用显存池，关联修复已合入。 | 已关闭 · [#62965](https://github.com/vllm-project/vllm/issues/62965) · [修复 PR #63155](https://github.com/vllm-project/vllm/pull/63155) |
| **近期两条容量问题** | **#71516** 用 Ascend 上 V4.1 的 BF16 KV 配置说明，不同缓存组共用固定大小的物理槽会产生内部浪费。**#71767** 讨论专家负载均衡在显存 profiling 时多预留一整层 MoE 权重，挤占 KV 预算。两条都适合追踪“同样显存还能多容纳多少请求”。 | 两条均开放 · [#71516](https://github.com/vllm-project/vllm/issues/71516) · [#71767](https://github.com/vllm-project/vllm/issues/71767) |

## 4. AMD / ROCm 专项

| 平台或方向 | Issue 里值得看的内容 | 状态与链接 |
|---|---|---|
| **MI355X 优化总表** | **#66587** 按 decode、Attention/Indexer、prefill、MoE/GEMM 等列出实现 PR、测试形状和收益。**#56506** 保留了早期瓶颈分析，尤其是 mHC 的大量小 kernel、DSA 评分与 Top-K、MXFP8 权重反量化。看实现进展读前者，看优化依据读后者。 | [#66587 开放](https://github.com/vllm-project/vllm/issues/66587) · [#56506 已关闭](https://github.com/vllm-project/vllm/issues/56506) |
| **MI325X / gfx942** | 专门跟踪 Indexer、QuickReduce、decoder replay、Engram 和 MonoKernel。作者早期在 **262K 输入、并发 2/4/6/8** 的服务测试里，记录了加入 decoder replay 后，首 token 延迟的几何平均值从 **34.71 s 降到 18.96 s**。12 月 2 日的更新还列出了随后合入的工作。 | 开放 · [#59038](https://github.com/vllm-project/vllm/issues/59038) |
| **长 Prefill 的 ShardQ** | 提议在 ROCm 上按 query token 同时切分 Indexer 和稀疏 Attention，降低长输入的首 token 延迟。帖子引用的 **1M 上下文、1.66× 加速**来自 **8×H20 的 NVIDIA 实验**，ROCm 移植是该 issue 正在追踪的工作。 | 开放 · [#70401](https://github.com/vllm-project/vllm/issues/70401) |
| **MI308X 的 MXFP4 专家重打包** | 原帖标题写“decode 吞吐翻倍”，作者后来确认原始对照同时开启了 EP8。控制配置并修正激活截断后，C8 复测的验证轮次吞吐约为基线的 **1.01–1.04×**，中位首 token 延迟下降 **18%–22%**，可用 KV 容量减少 **31.6%**。 | 开放 · [#67901](https://github.com/vllm-project/vllm/issues/67901) · [作者确认与复测](https://github.com/vllm-project/vllm/issues/67901#issuecomment-7305965972) |
| **AMD 专用 Decode / MonoKernel** | **#68544** 有独立的 DeepSeek-V4.1 小节，可以逐项追踪 AMD 专用 decode 实现。**#63340** 专门讨论如何把原先面向 256 CU 的任务划分适配到 **128 CU 的 MI350P**。 | 两条均开放 · [#68544](https://github.com/vllm-project/vllm/issues/68544) · [#63340](https://github.com/vllm-project/vllm/issues/63340) |

后续可以用两个 GitHub 筛选入口跟进。模型标签适合看明确归类的工作，全文搜索还能找到 #63439、#67688 这种标题里没有模型名、正文却有 V4.1-Flash 实测的 issue。[按 DSv4.1 标签查看全部 issue](https://github.com/vllm-project/vllm/issues?q=is%3Aissue%20label%3ADSv4.1) · [按模型全名查看开放 issue](https://github.com/vllm-project/vllm/issues?q=is%3Aissue%20is%3Aopen%20%22DeepSeek-V4.1-Flash%22)

> 请你帮我搜寻,在[https://github.com/vllm-project/vllm-ascend/issues](https://github.com/vllm-project/vllm-ascend/issues) [中有哪些和deepseek](https://github.com/vllm-project/vllm/issues中有哪些和deepseek) v4.1 flash模型性能优化的相关issue

<details><summary>6 previous messages</summary>

> 我会查 vLLM-Ascend 仓库里开放和已关闭的 issue，也会检索模型简称和 1017 版本，核对哪些条目有昇腾实测、哪些还在讨论优化方案。
>
> <details><summary>Edited a file, ran 24 commands, searched the web</summary>
>
> - Ran `Get-Content -LiteralPath 'work/issue_lookup.py','work/issue_digest.py','work/issue_events.py' -Encoding UTF8`
>
> - Ran `$ProgressPreference = 'SilentlyContinue'
> $issueQuery = [uri]::EscapeDataString('repo:vllm-project/vllm-ascend is:issue "DeepSeek-V4.1-Flash"')
> $apiUrl = 'https://api.github.com/search/issues?q=' + $issueQuery + '&per_page=8'
> $issueSearch = Invoke-RestMethod -Uri $apiUrl -Headers @{'User-Agent'='Codex-issue-research';Accept='application/vnd.github+json'} -TimeoutSec 25
> $issueSearch | Select-Object total_count,incomplete_results
> $issueSearch.items | Select-Object number,title,state | Format-Table -Wrap`
>
> Searched the web for `site:github.com/vllm-project/vllm-ascend/issues "V4.1" Flash performance optimization throughput latency DeepSeek tracking 950 A5 A3 ...`
>
> - Wrote `./work/issue_lookup.py` (+3 -2)
>
> Searched the web for `site:github.com/vllm-project/vllm-ascend/issues "DeepSeek V4.1" "roadmap" A3 950 A2 performance RFC optimization decode Flash tracker ...`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_lookup.py search 'model|4|"DeepSeek-V4.1-Flash"' 'version|5|"V4.1" in:title,body created:>=2026-08-01' 'flat|3|"DSV41" in:title,body' 'dotted|3|"DSV4.1" in:title,body' 'dspark|3|DSpark in:title'`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 10000 24571 22432 21471 19463`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_lookup.py list`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 2200 23312 19910 21039 23666 18593 20198 21461 22898`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 2200 16375 16368 24458 24242 20300 20620 17452 17453`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 2200 23779 22864 19268 21471 24825 20222 17488`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 2200 21463 22308 22306 16828 19970 20547 24713 24476`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 2200 22432 21942 19463 20334 21540 20565 22613 22692 18533`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_lookup.py comments 23779 22864 21471 19463 19970 22308 22306 16828 23312 23666 20334 17488 21942`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 6400 19910 21461 20198 23666`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py comments 1400 19463 21471 22864 23779 23312 23666 21942`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 6500 22432 21942 19463`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 7000 24571`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 5200 21471 23779 22864 19268`
>
> Searched the web for `site:github.com/vllm-project/vllm-ascend/issues "V4.1" performance optimization Triton long context TP sharding DeepSeek-V4.1 Flash Ascend mHC prefetch indexer roadmap graph replay attention ...`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[19910]['body']); print(d[21461]['body'][2050:6200]); print(d[21942]['body'][-2900:]); print(d[22432]['body'][-3700:])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[16828]['body'][:7500]); print(d[22308]['body'][:3200]); print(d[19970]['body'][-1500:]); print(d[24825]['body'][:3400]); print(d[19268]['body'][1600:4300])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print('\n'.join(l for l in d[24571]['body'].splitlines() if l.startswith('#') or 'after ' in l and ('ms' in l or '×' in l))[:4300]); print(d[24242]['body'][-2100:]); print(d[24458]['body'][:1500]); print(d[20198]['body']); print(d[20300]['body'][-800:])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_lookup.py search 'perf|6|label:performance created:>=2026-09-08' 'engram|3|Engram in:title created:>=2026-09-01' 'flat_v41|4|V41 in:title,body created:>=2026-09-01' 'path|4|"deepseek_v41" in:title,body created:>=2026-09-01' 'swa|3|"bounded replay" in:title,body created:>=2026-09-01'`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py body 2800 20222 23666 21540 18593 23312 24825 24321`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py match 850 24825 24476 24321 24242 23695 22898 22613 22692 22512 21904 21540 21324 21118 21039 20841 20565 19845 19551 18593 18533 17452 16464 16419 20547 20620 21729`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); s=d[24571]['body'].splitlines(); k=next(idx for idx,t in enumerate(s) if t.startswith('#### Step 2')); print('\n'.join(s[k:k+58])[:9400]); print('\n'.join(line for line in d[16375]['body'].splitlines() if line.startswith('#') or '16368' in line)[:1600]); print('\n'.join(line for line in d[16368]['body'].splitlines() if line.startswith('#') or '16375' in line)[:1300])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; names=('perf','engram','flat_v41','path','swa'); extra=lambda f:any(f.name.startswith('search_'+a+'_') for a in names); prior={i['number'] for f in CACHE.glob('search_*.json') if not extra(f) for i in json.loads(f.read_text(encoding='utf-8'))['items']}; print('\n'.join('{} {} {}'.format(n,i['state'],i['title']) for n,i in sorted(read_all().items(),reverse=True) if n not in prior)); print('total',len(read_all()))"`
>
> </details>
>
> 找到了 12 月 4 日新开的 Ascend 950 性能路线图 #24571，也找到了 A2、A3 上有模型实测的专项 issue。同一个词在这些帖里可能指不同指标，我会标清哪些数字是单算子耗时、整机吞吐或首次出 token 的延迟。
>
> <details><summary>Ran 18 commands, searched the web</summary>
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[21942]['body'][:3950]); print(d[22432]['body'][1950:6110]); print(d[21540]['body'][-1800:]); print(d[20565]['body'][-1500:])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[23312]['body'][1700:5400]); print(d[23312]['body'][-1900:]); print(d[19268]['body'][1800:6300]); print(d[16375]['body'][-1800:]); print(d[16368]['body'][-700:])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[22898]['body'][1900:7600]); print(d[18593]['body'][:2600]); print(d[18533]['body'][:1900]); print('\n'.join(l for l in d[22345]['body'].splitlines() if l.lower().find('deepseek')>=0 or '4.1' in l or l[0:2]=='| ' )[:2800]); print('\n'.join(l for l in d[21840]['body'].splitlines() if 'model' in l.lower() or 'V4' in l)[:700]); print('\n'.join(l for l in d[21181]['body'].splitlines() if 'model' in l.lower() or 'V4' in l)[:700])"`
>
> Searched the web for `https://github.com/vllm-project/vllm-ascend/issues/23312`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_lookup.py search 'perf_title|4|performance in:title created:>=2026-09-08' 'mega|2|MegaMoE in:title created:>=2026-09-08' 'flash1017|4|"DeepSeek-V4.1-Flash-1017"' 'DSalt|3|"DS4.1" in:title,body'`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[16375]['body'][-3350:]); print(d[16368]['body'][-1600:]); print(d[24571]['created_at'],d[24571]['updated_at']); print(d[21461]['body'][1400:2750]); print(d[24713]['body'][-1500:]); print(d[24825]['created_at']); print(d[21540]['state_reason'])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[22308]['body']); print(d[16828]['body'][-3100:]); print(d[24825]['body'][-2850:]); print(d[21463]['body'][:2900]); print(d[22613]['body'].splitlines()[5:9])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; names=('mega','perf_title','flash1017','DSalt'); extra=lambda f:any(f.name.startswith('search_'+a+'_') for a in names); prior={i['number'] for f in CACHE.glob('search_*.json') if not extra(f) for i in json.loads(f.read_text(encoding='utf-8'))['items']}; print('\n'.join('{} {} {}'.format(n,i['state'],i['title']) for n,i in sorted(read_all().items(),reverse=True) if n not in prior)); print('total',len(read_all())); print([(i['number'],i['title']) for i in json.loads((CACHE/'search_mega_1.json').read_text(encoding='utf-8'))['items']])"`
>
> Searched the web for `https://github.com/vllm-project/vllm-ascend/issues/21463`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py comments 1300 16828 22308 22306 19970`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[23695]['body'][-2700:]); print(d[22692]['body'][:4250]); print(d[20565]['body'][:2650]); print(d[24476]['body'][:2150]); print(d[24825]['body'][-1500:])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); ids=[24571,16375,16368,24458,24242,24321,23312,19910,20198,21461,23666,22898,18593,23779,22864,19268,21471,24825,22432,21942,19463,20222,21540,20300,20620,21463,19970,22308,22306,16828,20547,24713,22613,22692,24476,23695]; print('\n'.join('{} {} {} {} {}'.format(n,d[n]['state'],d[n].get('state_reason'),d[n]['created_at'][:10],d[n].get('closed_at') or '') for n in ids)); print('\n'.join(l for l in d[24571]['body'].splitlines() if '471.87' in l or '27.707' in l)); print(d[16828]['body'][d[16828]['body'].find('## Performance'):][:2200]); print(d[21540]['body'][-1750:])"`
>
> Searched the web for `https://github.com/vllm-project/vllm-ascend/issues/22864`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 work/issue_digest.py match 1400 17452 20620 20565 19845 22107 16984 21020 18452 21324 24321 24476 22345 21118 21540`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[16375]['body'][:3550]); print(d[16368]['body'][2000:4500]); print('\n'.join(d[19463]['body'].splitlines()[4:15])); print(d[22864]['body'][-1900:]); print(d[24825]['body'].split('###')[2][:380]); print(d[21471]['body'])"`
>
> Searched the web for `https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); s=d[21324]['body']; print(s[:6700]); print(d[19845]['body'][:2000]); print(d[20547]['body'][-1700:]); print(d[21684]['body'][-1400:])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[16828]['body'][d[16828]['body'].find('## Test'):d[16828]['body'].find('## Test')+950]); print(d[19551]['body'][:1900]); print(d[18533]['body'][-690:]); print(d[22854]['body'][-600:]); print(d[20565]['body'][0:1860])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print('\n'.join(line for line in d[16375]['body'].splitlines() if line.startswith('#') or line.startswith('- [x]'))[:4100]); print(d[24571]['body'].split('##### #24599 scope and validation status')[1].split('#### Step 2')[0][:4300]); print(d[24825]['body'][-1250:]); print(d[22864]['body'][:350])"`
>
> Searched the web for `https://github.com/vllm-project/vllm-ascend/issues/21324`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print('\n'.join(l for l in d[22864]['body'].splitlines() if any(w in l for w in ['910','Atlas','950','560','A3','A2']) and len(l)<300)[:1300]); print('\n'.join(l for l in d[22864]['body'].splitlines() if '0.30' in l)[:650]); print(d[22306]['body'][-980:]); print(d[24476]['body'][1200:2900]); print(d[22613]['body'][-1100:]); print(d[16375]['state'],d[16375]['html_url']); print(d[16368]['state'],d[16368]['html_url'])"`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); s=d[21324]['body']; j=s.find('The table summarizes'); print(s[j:j+3400]); s=d[24825]['body']; print('\n'.join(l for l in s.splitlines() if any(k in l.lower() for k in ('measur','benchmark','ttft')) )[:1800]); print('percent',100*(1-112079.2/146804.3)); print('\n'.join(l for l in d[19845]['body'].splitlines() if 'V4.1' in l or 'A5' in l)[:1300]); print(d[19463]['body'].split('**Results')[0]); print(d[23261]['title'])"`
>
> Searched the web for `https://github.com/vllm-project/vllm-ascend/issues/20198`
>
> Searched the web for `https://github.com/user-attachments/assets/700841cc-9ee4-48e0-9d58-135a2a809ac7`
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> @'
> import sys, concurrent.futures, urllib.request
> sys.path.insert(0, 'work')
> from issue_lookup import CACHE, read_all, re, json
> d=read_all()
> post = d[21471]['body']
> review=[c for c in json.loads((CACHE/'comments_22864_1.json').read_text(encoding='utf-8')) if c['id']==7208224599][0]['body']
> def fetch(x):
>     name,url=x
>     path=CACHE/(name+'.png')
>     if not path.exists():
>         req=urllib.request.Request(url, headers={'User-Agent':'Codex-issue-research'})
>         with urllib.request.urlopen(req,timeout=14) as response:
>             data=response.read(4_000_000)
>             if data[:8]!=b'\x89PNG\r\n\x1a\n':
>                 return (name,'no PNG',len(data))
>             path.write_bytes(data)
>     return (name,path.stat().st_size)
> jobs=[(prefix+str(n+1),u) for prefix,s in [('memcache',post),('pcp',review)] for n,u in enumerate(re.findall(r'src="(https://github.com/user-attachments/assets/[^"]+)"',s))]
> with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
>     for f in [pool.submit(fetch,x) for x in jobs]:
>         try: print(f.result())
>         except Exception as e: print(type(e).__name__,str(e)[:120])
> '@ | python -X utf8 -`
>
> </details>
>
> Viewed 5 images
>
> <details><summary>Ran 4 commands</summary>
>
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print(d[20547]['state'],d[24713]['state'],d[21324]['state'],d[19845]['state'],d[21463]['state']); print(d[21463]['body'][:2200]); print('memcache_delta',100*(1-992.1147/1151.4582)); print('PCP_TTFT_delta',100*(80696.4354/66865.1-1)); print('MTPdecode',100*(1-11.159/12.201))"`
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> @'
> import urllib.request
> tag='v0.32.0rc1'
> path='vllm_ascend/models/deepseek_v41/decoder_replay_layers.py'
> url=f'https://raw.githubusercontent.com/vllm-project/vllm-ascend/{tag}/{path}'
> try:
>     req=urllib.request.Request(url, headers={'User-Agent':'Codex-issue-research'})
>     lines=urllib.request.urlopen(req,timeout=12).read().decode().splitlines()
>     print(len(lines))
>     for i in range(119,min(155,len(lines))):
>         print(i+1, lines[i])
> except Exception as e: print(type(e).__name__,str(e)[:200])
> '@ | python -X utf8 -`
> - Ran `$env:VLLM_ISSUE_LOOKUP_PROJECT='ascend'
> python -X utf8 -c "import sys; sys.path.insert(0,'work'); from issue_lookup import *; d=read_all(); print('\n'.join(l for l in d[24571]['body'].splitlines() if 'Step 1 remains' in l)); print('\n'.join(l for l in d[22613]['body'].splitlines() if 'no ' in l.lower() and ('check' in l.lower() or 'perform' in l.lower()))[:660]); print('\n'.join(l for l in d[22692]['body'].splitlines() if 'MRV2' in l and ('DeepSeek' in l or 'no ' in l.lower()))[:660])"`
> - Ran `@'
> import urllib.request
> url='https://raw.githubusercontent.com/vllm-project/vllm-ascend/v0.32.0rc1/vllm_ascend/models/deepseek_v41/model.py'
> lines=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Codex-issue-research'}),timeout=13).read().decode().splitlines()
> indices=[i for i,s in enumerate(lines) if '_mtp_hidden_buffer' in s or 'needs_mtp_hidden_states =' in s]
> print(len(lines))
> for j in sorted(set(k for i in indices for k in range(max(0,i-2),min(len(lines),i+4)))):
>     print(j+1, lines[j])
> '@ | python -X utf8 -`
>
> </details>
</details>

截至 **2026 年 12 月 7 日**，如果你想系统地追踪 **DeepSeek-V4.1-Flash 在昇腾上的性能优化**，最值得先看的是 **#24571**。这条 12 月 4 日新开的 RFC 把 Ascend 950（A5）上的 **MegaMHC、MegaMoE、MegaGate、跨 DP 的 Engram、FlashMLA、DeepSelect、输出投影和 DSpark** 串成了一条上游合入路线，每项都有对应 PR 和验证进度。[Ascend 950 性能路线图 #24571](https://github.com/vllm-project/vllm-ascend/issues/24571)

这条路线图里有两个尤其值得区分的读数。**128K 上下文、单卡 batch 64** 时，C2 Indexer 的准备、评分和选点从 QLI 的 **471.87 µs** 降到 **143.79 µs P50**，这是局部算子测量。另一个 **27.707 ms** 来自 fork 上八节点 DP64/EP64、合成 KV 测试中 rank 0 的平均设备图步耗时。整套改动在上游 `main` 的集成验证仍在跟踪。[测试条件与分项进度](https://github.com/vllm-project/vllm-ascend/issues/24571)

跨 **A2、A3、A5** 的早期总路线图是 **#16375**，涵盖 Attention 多流重叠、MegaMoE、EPLB、Engram、P/D 分离和图执行。它和更早的同名草案 #16368 都已关闭。要查长上下文相关改动哪些已经合入，可以看 **#24321** 的 V4.1 小节，其中列出了 PCP、按消费者构建元数据、本地压缩缓存行，以及 PCP 下的 SWA bounded replay。[总路线图 #16375](https://github.com/vllm-project/vllm-ascend/issues/16375) · [早期草案 #16368](https://github.com/vllm-project/vllm-ascend/issues/16368) · [长上下文路线图 #24321](https://github.com/vllm-project/vllm-ascend/issues/24321)

下面是直接涉及这个模型的专项 issue。**除明确标为「已关闭」外，均为开放状态**。性能数字来自各帖的测试，保留了影响解读的硬件、负载和版本条件。

## 1. 稀疏 Attention、Indexer 与长 Prefill

| 方向 | 具体问题与结果 | Issue |
|---|---|---|
| **A2 Decode 的候选 Top-K 排序** | 910B、W4A8、256K 上下文下，第 24、28、32、36 层已经有候选块，仍要对掩码后的 2,048 宽数据排序。作者先压紧候选再排序，消费层算子 P50 从 **1,471 降到 1,148 µs**。16 并发下，端到端平均 TPOT 从 **14.2 降到 13.3 ms**。这条同时给出了算子和整模结果。 | [#19910](https://github.com/vllm-project/vllm-ascend/issues/19910) |
| **A2 长 Prefill 的候选剪枝与跨层复用** | 8×910B3、TP8、W4A8，37 个并发请求各输入 32K。实验补丁裁短后部消费层处理的 token 数后，整批耗时从 **119.4 降到 89.7 s**。作者随后提出粗选再精选、跨层复用 Top-K。帖中的“约 90%”是耗时随长度变化的**拟合线性项**，尚未逐算子归因给 Indexer。 | [#23312](https://github.com/vllm-project/vllm-ascend/issues/23312) |
| **把第 20 层纳入滑动窗口重放** | 第 20 层是最后一个 KV 源层。提案让它为完整输入生成必需的 KV 和索引缓存，再让 Indexer、Attention、输出投影和 MoE 只处理保留的尾部行。适合追“长 prompt 到底能少算哪一层”。`v0.32.0rc1` 的原始重放起点可直接对照第 121–126 行。 | [#20198](https://github.com/vllm-project/vllm-ascend/issues/20198) · [重放边界源码 L121–126](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/vllm_ascend/models/deepseek_v41/decoder_replay_layers.py#L121-L126) |
| **950DT 的 Prefill 尾窗 ACL Graph** | 在 128K 输入、1K 输出、90% 共享前缀、200 并发的 P/D 测试中，尾窗变短后，原有的约 **0.9 ms 主机侧 Attention 准备时间**更容易暴露为设备空闲。该帖给出了 trace 和图模式验证方案，端到端收益待测。 | [#21461](https://github.com/vllm-project/vllm-ascend/issues/21461) |
| **950PR 的 PCP Prefill 临时显存** | 4×950PR、PCP4，在 32K 分块下处理一个约 36.1 万 token、34 张图的冷请求。峰值处每个 rank 有 **20.11–21.13 GiB** 已请求释放、仍待复用的内存，主要涉及 Q 投影和 MLA 输出。提案是限制同时提交的层数，或复用输出缓冲区。 | [#23666](https://github.com/vllm-project/vllm-ascend/issues/23666) |
| **A2 单算子优化** | **#18593** 调整 INT8 Indexer 的 query 量化分块，910B2C 上相关投影、RoPE、量化子链从 **564.24 降到 516.77 µs**。**#22898** 尝试用两组计算核并行完成稀疏 KV gather 与 Attention，910B3 整模初测输出吞吐 **+1.10%**，该帖已按“不计划继续”关闭。 | [#18593](https://github.com/vllm-project/vllm-ascend/issues/18593) · [#22898，已关闭](https://github.com/vllm-project/vllm-ascend/issues/22898) |

## 2. Decode、DSpark、MoE 与 mHC

| 方向 | 具体问题与结果 | Issue |
|---|---|---|
| **950PR 编译模式下的隐藏状态拷贝** | 每步实际只写 24 行，编译后却产生两次整缓冲区搬运，共 **2.5 GiB/步**。修复原型在 256K 输入、1K 输出、并发 16 的同配置 A/B 中，把 TPOT 从 **12.201 降到 11.159 ms**，输出吞吐从 **1,002.9 提到 1,142.4 tok/s**。相关缓冲区写入位于第 1612–1621 行。 | [#21942](https://github.com/vllm-project/vllm-ascend/issues/21942) · [缓冲区写入源码 L1612–1621](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/vllm_ascend/models/deepseek_v41/model.py#L1612-L1621) |
| **A3 上 DSpark 多分配、收集了一份 MTP 状态** | 在报告的 BF16 配置中，DSpark 消费辅助隐藏状态，传统 MTP 缓冲区仍占 **640 MiB/rank**，并触发额外收集。作者在适配过的 **MRV1** 上各跑一次，输出吞吐 **368→1,313 tok/s**，同时自动规划的 KV 预算也从约 **1.68 增到 3.09 GiB/rank**。这组差值包含计算和容量两种因素，当前 MRV2 需要单独复测。 | [#22432](https://github.com/vllm-project/vllm-ascend/issues/22432) |
| **DSpark 接受率与草拟长度** | W8A8、1P1D、256K 输入、并发 64、每轮草拟 5 个 token。实测接受率 **51.08%**，平均每轮生成 **3.55 个输出 token**，五个位置的无条件接受率从 **79.44% 降到 29.24%**。该帖适合研究要不要缩短草拟长度，3.55 衡量的是每轮产出，端到端加速还取决于草拟和验证耗时。 | [#19463](https://github.com/vllm-project/vllm-ascend/issues/19463) · [关于如何解读数据的回复](https://github.com/vllm-project/vllm-ascend/issues/19463#issuecomment-6406945377) |
| **Decode MegaKernel 与 A3 mHC 融合** | **#24458** 提议为 V4.1 增加可选的 Decode MegaKernel，降低细粒度算子启动、调度和中间访存开销。**#24242** 聚焦 A3 的 mHC，将残差流混合、Sinkhorn 和前后处理纳入融合设计。两条都是 RFC，已列出验证计划。 | [#24458](https://github.com/vllm-project/vllm-ascend/issues/24458) · [#24242](https://github.com/vllm-project/vllm-ascend/issues/24242) |
| **A5 MegaMoE 的启用与交付** | **#20300** 记录了特定开发分支的形状限制，V4.1 的专家中间维度 2304 对应双倍投影宽度 **4608**，当时被白名单挡住。**#20620** 跟踪 Ascend 950 上 DeepGEMM-Ascend 的构建、打包和加载。若关心 DeepInfer 的 MegaMoE 如何进入 vLLM-Ascend，这两条可以配合 #24571 阅读。 | [#20300](https://github.com/vllm-project/vllm-ascend/issues/20300) · [#20620](https://github.com/vllm-project/vllm-ascend/issues/20620) |
| **P/D 分离时减少草拟模型的权重和 KV** | **#22613** 提议让 P 节点只保留构建 DSpark context KV 所需的模块；**#22692** 提议只给滑窗草拟模型的尾部 KV 分配物理页，同时避免目标模型缓存因草拟模型而增加填充。两条都明确覆盖 V4.1 的 MRV2 路径。 | [#22613](https://github.com/vllm-project/vllm-ascend/issues/22613) · [#22692](https://github.com/vllm-project/vllm-ascend/issues/22692) |

## 3. 版本性能回退、P/D 吞吐与 KV Cache Pool

| 方向 | 具体问题与结果 | Issue |
|---|---|---|
| **0.30.0 → 0.32.0rc1 的 Prefill 吞吐回退** | W8A8、P/D 分离、32K 输入、1 token 输出、44 并发、80% 前缀复用设置。输入吞吐从 **146,804 降到 112,079 tok/s**，按原始数字计算下降 **23.7%**。作者补充了两版启动脚本、服务日志和 AISBench 日志，适合做版本对比。 | [#23779](https://github.com/vllm-project/vllm-ascend/issues/23779) |
| **旧 DSA-CP 与新 PCP 的长上下文差异** | 910B3 用户对比了配置 **1M 上下文上限**时的表现。后续贴出的实际负载是 **128K 输入、1K 输出、最大并发 20**，平均 TTFT 从 **66.9 增到 80.7 s**。两组分别有 80 和 100 个请求，帖内还给出了 MoE 和小消息集合通信的 profile。 | [#22864](https://github.com/vllm-project/vllm-ascend/issues/22864) · [原始对照表](https://github.com/vllm-project/vllm-ascend/issues/22864#issuecomment-7208224599) |
| **MemCache 与 Mooncake 的吞吐差距** | 0.30.0、CPU offload、128K 输入、1K 输出、最大并发 40，两边均成功完成 160 个请求。截图中 MemCache 的总输出吞吐是 **992.1 tok/s**，Mooncake 是 **1,151.5 tok/s**，前者低 **13.8%**。平均 TTFT 接近，分别为 **8.42 s、8.31 s**，平均 TPOT 则为 **28.3 ms、23.1 ms**。内存读写竞争是作者提出的原因，仍待验证。 | [#21471](https://github.com/vllm-project/vllm-ascend/issues/21471) |
| **800K 长前缀缓存命中率下降** | A3、W8A8、1P2D。512K 输入时，前缀命中率约 **90%**，平均 TTFT 约 **9 s**。到 800K 后，单并发命中率降到 **5.62%**，TTFT 约 **77–78 s**。更换三种 Decode 拓扑后命中率相同，排查重点落在 P 侧的前缀驻留和缓存容量。 | [#19268](https://github.com/vllm-project/vllm-ascend/issues/19268) |
| **把历史 KV 页与请求状态分池** | 历史 KV 随上下文增长，SWA 和压缩器状态主要随活跃请求数增长。按这两种需求分别规划后，同一预算下可规划的历史页数 **6,612→8,877，+34.26%**。V4.1-Flash-1017 W8A8 的 **MRV1** 原型在 100K 输入、4K 输出的 P/D 测试中整批吞吐 **+8.06%**，平均 TPOT **增加 1.82%**。 | [#21324](https://github.com/vllm-project/vllm-ascend/issues/21324) |
| **按层传输和 PCP 下的缓存池访问** | **#24476** 跟踪 V4.1 共享源层的 MemCache/Mooncake 按层传输。**#24825** 是 12 月 7 日新开的文档反馈，提出当 PCP 切分计算而 DCP 保持 1 时，各 rank 可能各持完整 KV 副本并重复访问缓存池，值得结合部署拓扑核对。 | [#24476](https://github.com/vllm-project/vllm-ascend/issues/24476) · [#24825](https://github.com/vllm-project/vllm-ascend/issues/24825) |

## 4. Engram 共享、卸载与冷启动

| 方向 | 具体问题与结果 | Issue |
|---|---|---|
| **多个 P/D 实例共享 Engram 表** | **#21463** 是跨实例共享与分片的设计总单，**#22308** 有 A5 直接对照。8×950DT 上两个独立 Prefill 服务共享主机表后，占用从 **377.67 降到 188.83 GiB**，32K 输入吞吐从 **45,652 变为 45,637 tok/s**。这组数据说明，在该配置下，主存减半的同时基本保住了吞吐。 | [#21463](https://github.com/vllm-project/vllm-ascend/issues/21463) · [#22308 实测对照](https://github.com/vllm-project/vllm-ascend/issues/22308#issuecomment-6998702810) |
| **Engram 大表注册导致冷启动长尾** | 4×950DT 的跟进实验固定镜像、权重缓存和 NUMA 绑定，只调整共享内存的页策略。第二张 **91.56 GiB** 表在最慢 rank 上的注册时间从 **59.79 降到 2.73 s**。这个数字对应主机内存注册阶段。 | [#22306 实测](https://github.com/vllm-project/vllm-ascend/issues/22306#issuecomment-7103688084) |
| **A3 Host Offload 的容量与 Decode 延迟取舍** | 早期双机 A3 实验里，卸载使每 rank 的权重少占 **12.87 GiB**，可用 KV 容量接近翻倍。同时在 64K 输入、1K 输出、并发 4 时，平均 TPOT 从 **17.77 增到 31.17 ms**。报告明确限定在当时的 PR 修订版，后续实现已更换主机内存访问路径。 | [#16828](https://github.com/vllm-project/vllm-ascend/issues/16828) |

如果你的重点是 **950DT 算子优化**，阅读顺序可以是 **#24571 → #21461 → #22308**，分别看整套算子、Prefill 尾窗的设备空闲、Engram 的访存代价。如果重点是 **A2/A3 服务吞吐**，可以从 **#23779、#19910、#21471** 入手，这三条都有明确的负载和可对照的性能读数。[按模型全名检索全部 issue](https://github.com/vllm-project/vllm-ascend/issues?q=is%3Aissue%20%22DeepSeek-V4.1-Flash%22) · [只看仍开放的 issue](https://github.com/vllm-project/vllm-ascend/issues?q=is%3Aissue%20is%3Aopen%20%22DeepSeek-V4.1-Flash%22)
