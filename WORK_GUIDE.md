# VoLLM 复现工作指南与交接记录

交接日期：2026-12-09，Asia/Shanghai。先读本文，再读论文与代码。项目仍在修正和小规模验证阶段，**没有达到论文收益，也没有完成整体方案对论文基线的性能复现**。以下 GPU5 结果审计是当前状态；它覆盖本指南后面较早的 pending 记录，审计文件位于 `artifacts/diagnostics/auto-seed{42,43,44}-gpu5-pair-audit.json`。

## 用户目标与要求

复现论文 *VoLLM: Smoothness-aware Serving of LLM-powered Voice Q&A via Adaptive Preemption*，IPDPS 2026，321–333 页，DOI `10.1109/IPDPS65963.2026.00037`。使用单张 A800 80GB，尽可能对齐论文后半部分的配置、消融和整体效果。所有环境、下载、数据处理、验证和实验都在 Docker 内完成。下载必须走本地反向代理，不得直接使用服务器出口；本机此前使用 `http://127.0.0.1:11117`，换机器先核实代理可用性，不在仓库保存认证信息。

模型内部是 Speech Encoder → projector → LLM Backbone → Speech Decoder。论文的三个系统组件则是 offline profiler、adaptive preemption scheduler、stateful batch executor。两组三组件不要混淆。

## 最新策略：当前周期准入（待验证）

用户要求删除 Future Generation Reserve 及默认 50 ms 防御余量。当前 `max_active=auto` 只检查当前周期预测总耗时 ≤333 ms、已有请求的逐组输出截止时间及物理驻留/KV 资源；不再预测整个生成生命周期。默认 `--margin-ms 0`，显式非零值仅供旧设置或敏感性实验（若要精确复现旧 reserve 策略，检出旧提交）。真实 ITL 仍按非空语音事件间隔计，预测低估单独报告，不因单次小幅低估判废整个 holdout；实际超过333 ms、无有效语音输出或无间隔样本仍不通过。取消 reserve 后，未来纯 decode 可能超时，必须记录，不宣称硬实时保证。旧 GPU5 配对、旧 profile 验收与 CPU 测试计数均属于下方历史版本，不能当作当前代码的验证。

下一步：在授权 Docker/GPU 环境中先执行 CPU 测试，再将旧实测 profile 曲面复制到新的 `artifacts/profile-current-cycle-m0` 目录（不复制旧 validated.json），运行 `tools/validate_profile.py --profile artifacts/profile-current-cycle-m0 --max-active auto --encoder-batch-limit 4 --decoder-split-threshold 4 --margin-ms 0 --holdout-size 64`（通过 `tools/queue_job.py`），保留失败记录。通过后使用同一 trace、样本和独立的新输出目录运行 FG/coarse；若未通过，仅报告诊断，不能绕过验收称正式结果。Speech Decoder 拆分策略暂不改。

## 历史调度器与 GPU 验证（reserve + 50 ms）

用户指出原 `max_active=4` 让满载请求几乎只能 decode。源码并无顶层 `available_slots<=0` 返回，但 `add_prefill()` 与其调用方存在等效门控：cap 已满且完整 prefill 单看时延可行时，跳过 prefill 并提前返回。这使平均首语音响应达到约 88 秒，而 FG 没触发。

已完成并经过真实 A800 验证的修改：

1. `vollm/scheduler.py` 默认 `max_active=None`，CLI 用 `--max-active auto` 表示动态准入；按预测耗时和逐请求输出截止时间判断，不再用固定 4 个生成请求阻止准入。整数 cap 保留用于复查历史运行。
2. `vollm/cost.py` 检查当前后端的真实资源边界：最多 32 个驻留请求、81,920 KV tokens。部分 prefill 也占请求槽；预留完整 prompt 加 `max_new_tokens` 的 KV 空间。
3. 去掉固定 cap 后，单看当前短 CTC history 会过量接纳，未来 history 增长时可能超时。新增 `generation_reserve_ms()`：完整 prefill 准入时检查未来纯 decode 成本，要求沿请求声明的生成上限、在 profile 查表边界估出的最坏周期不超过 `constraint - margin`（当前为 283 ms）。**这是工程保护，并非论文已公开的原始算法细节**；它可能形成动态并发门槛，实际拒绝次数尚未记录，需单独审计。
4. 只因未来准入保护而被挡住时，不制造 `prompt_length-1 + 1` 的伪切块；编码仍能组批推进。只有真实时延预算不足才进行分块。
5. benchmark、holdout、pipeline 和示例入口已适配 `auto`。旧 profile 的验证签名因源代码变化而失效，这是预期行为。

Docker CPU 回归 **34 项通过**，日志 `artifacts/diagnostics/handoff-tests.log`。这证明逻辑合同通过，不证明性能。CPU 回放仍保留在 `artifacts/diagnostics/admission-replay-seed{42,43,44}.json`，只作模拟证据。

| seed | 请求数 | auto FG 最大生成批量 | 部分编码操作 | 分块 prefill 操作 | 模型回放最大 ITL |
|---:|---:|---:|---:|---:|---:|
| 42 | 369 | 10 | 16 | 6 | 287.26 ms |
| 43 | 425 | 9 | 48 | 4 | 282.60 ms |
| 44 | 432 | 9 | 32 | 0 | 282.50 ms |

这些是 **CPU 模型回放**，假设生成长度和非空 CTC 步骤沿用已记录的输出，不计实际 GPU 抖动、预处理和计划执行时间，不能作为真实性能或 ITL 验收。回放中 FG 相对 coarse 的平均响应改善仍接近零；仅证明“满 4 个后所有 prefill 停住”的机制已解除。记录位于 `artifacts/diagnostics/admission-replay-seed{42,43,44}.json`。

真实 holdout 已在独占 A800 上通过：64 个请求、474 周期、最大真实语音间隔 206.56 ms、周期预测 MAE 4.77 ms、最大低估 35.58 ms。它循环使用10条官方示例音频，覆盖有限。凭证位于 `artifacts/profile-admission/validated.json`，profile 代码和设备签名不可手改。

## 真实 GPU 实验目前的结果

当前主要数据为 `ICTNLP/InstructS2S-200K` 固定 64 条语音。最新实验为 50 秒 Poisson λ=8，seed42/43/44 各跑 FG 与 coarse，全部排空；结果在 `artifacts/pilots/paper-window-lambda8-auto-e2e-m50-seeds42-44/results.json` 和 seed43 独立目录。

| seed | 请求数 | FG 平均首语音响应 | coarse 平均首语音响应 | FG 降幅 | FG / coarse 最大 ITL |
|---:|---:|---:|---:|---:|---:|
| 42 | 369 | 55,079.64 ms | 54,555.02 ms | −0.96% | 355.39 / 306.79 ms |
| 43 | 425 | 67,034.73 ms | 65,881.88 ms | −1.75% | 285.65 / 255.82 ms |
| 44 | 432 | 68,292.58 ms | 68,174.57 ms | −0.17% | 277.53 / 333.57 ms |

三组 FG 降幅均值 −0.962%，样本标准差 0.788 个百分点，n=3 的近似 95% t 区间 [−2.92%, +1.00%]；点估计均为负，样本量不足以确定总体效应。FG 在 seed42 有一次 355.39 ms 的 ITL 违例；coarse 在 seed44 有一次 333.57 ms 的违例。FG 已触发：部分 Encoder spans 为 32/16/24，partial Prefill chunks 为 0/2/0，最大生成批量为 9–10。每组均有超过4个 ongoing 时推进 Encoder/Prefill 的周期，固定 cap4 门控已解除。

每组配对内 trace、profile、代码签名、设置和 GPU UUID 相同，策略顺序交替；仍是顺序运行，且各配对有 8–9 个请求的生成长度略有变化。不能据此断言 FG 无效或宣称整套论文复现成功。

其他尝试保存在 `artifacts/pilots`：λ4 cap4 约 +0.61%、λ4 cap8 约 −0.53% 且有 ITL 违规；λ8 初次 prefill 修正约 +0.35%，但出现大量 361+1 的人工切块与旧 profile 问题。这些均为诊断记录，保留失败与异常，不合并当作最终结论。

**还没有运行完整 VoLLM 对 SGLang Direct Preemption、No Preemption、SS 固定 chunk 的正式配对对照。** `vollm/baselines.py` 仅是根据论文重建的策略；不要把它们称为作者原始 artifact 或已验证的 SGLang 原生服务基线。

## 论文公开配置与缺失项

论文公开：SGLang 0.3.4.post2、单 A800 80GB、ITL 333 ms、Poisson λ=4/5/6/7/8、到达窗口 50 秒。图13是“逐层 Speech Encoder + 动态 chunked prefill”联合开关消融；A800 的目标降幅为 11.0%、7.7%、10.1%、15.3%、3.3%。论文没有分别给 profiler、scheduler、executor 三个独立收益。

未完整公开：profile 采样网格/拟合、margin、encoder 饱和 batch、decoder splitting 阈值、生成上限、seed、样本与顺序、精确 token 计数。固定 cap4 和 50 ms margin 都不是论文参数。论文作者仓库此前核查不可用，项目为独立实现，不是官方 artifact。

## 模型、数据和打包内容

- 模型：`ICTNLP/Llama-3.1-8B-Omni`，revision `4844429b4f81bc9cd93dcf5b1f0c66b8925fbab8`。包含 Whisper encoder、projector、Llama 与 CTC，不要替换成纯 Llama-3.1-8B。
- 本机模型：`/home/share/lfj/vollm-repro/assets/Llama-3.1-8B-Omni`，项目 `assets` 是共享目录链接。数十 GB 权重未提交 GitHub；模型下载脚本、校验 receipt 与权重清单保留。新机器通过代理下载固定 revision 并校验。
- 论文原数据：`Allen172/GLM-4_dialogue_dataset`，当前未获 gated 文件授权。不要把聊天中的旧 token 写进代码、日志或指南。
- 当前替代数据：`ICTNLP/InstructS2S-200K`，revision `27c93b30be652905399d46abb232003dc78942d1`，CC BY-NC 4.0。固定取 tar 顺序前64个不同对话首轮用户音频，未根据收益筛选。只下载了必要压缩前缀约364 MiB，未下载全库。
- 包内包含实际运行用的64条规范化 WAV、对应标注/哈希，以及官方示例依赖；不包含原始大分片和压缩下载缓存。源 WAV 的哈希仍记录在 manifest 中。
- `handoff/manifest.json` 列出归档与各分片 SHA-256。运行 `tools/restore_handoff.py` 校验并还原 `artifacts/` 和 `upstream/`。分片是普通二进制文件，不是 Git LFS；下载整个仓库即可恢复。
- 现有分片包是 GPU5 配对续验前的静态证据快照；当前源码、指南和最新配对审计以仓库根目录及 `artifacts/diagnostics/auto-seed*-gpu5-pair-audit.json` 为准。后续重建打包时再统一刷新分片。
- 论文 PDF 和提取文本在仓库根目录。项目代码许可证与数据、模型、论文和上游许可证不同，参见 `THIRD_PARTY_NOTICES.md`。

## Docker 环境与恢复步骤

本机项目 `/home/lfj/sglang-vox` 挂载为 `/work`。CPU dev 容器 `lfj-vollm-dev` 存在；它并不等同于装好 SGLang 的 GPU 镜像。GPU 镜像是 `lfj-vollm:sglang-0.3.4.post2-ffmpeg`。固定环境为 Torch2.4、CUDA12.1、SGLang0.3.4.post2、FP16、FlashInfer、原生 decode CUDA graph；完整版本见 `requirements.txt` 和实测 `environment.json`。

在现有 Docker 内先恢复归档、检查 CPU 测试：

```bash
docker exec -w /work lfj-vollm-dev python tools/restore_handoff.py
docker exec -w /work lfj-vollm-dev env PYTHONPATH=/work python -m unittest discover -s tests -v
```

新机器构建方式见 Dockerfile/README：`docker build --network host`，将有效本地代理作为 HTTP_PROXY/HTTPS_PROXY build args。模型目录挂到 `/work/assets/Llama-3.1-8B-Omni`，共享目录可挂 `/share`。CPU dev 可不暴露 GPU；GPU runtime 必须只暴露 lease 中明确绑定的单个 GPU UUID，不能假设为 GPU0。运行时 lease 不进 Git，也不要复制、延长或复用已过期 lease。

`ops/gpu_queue.py` 是 runtime 队列模板，`tools/queue_job.py` 是提交入口。只打包模板，不打包 lease、PID、凭据和占用状态。启动 runtime 前核对目标 UUID 没有其他计算进程；不停止、不抢占他人任务。每个 job 成功或失败后队列应立即恢复显存预留。

## 历史下一步计划（reserve 审计已由用户新决策替代；当前执行顺序见顶部）

1. 审计并计数 `generation_reserve_ms()` 的候选检查、拒绝次数与 reserve 分布。它按最大生成上限要求未来纯 Decode ≤283 ms，是未在论文中公开的工程门槛；比较当前门槛和 paper-like 当前周期准入策略时保留失败运行，不按目标收益调参。
2. 在实际 Speech Decoder hidden-history 长度下测 `T_decoder(10)`、`2T_decoder(5)` 与 `2T_decoder(3)+2T_decoder(2)`。三种方案复用同一批10条真实 hidden histories，随机交错测量，分别报告 CUDA event 时间和包含 D2H/CTC collapse 的端到端时间。当前 profile 只实测 batch1–4，不能据此外推 batch10。
3. 如改动 scheduler、cost、profile 或工具代码，重新运行 `tools/validate_profile.py` 获得新签名；然后用固定 trace、同一配置、交替策略顺序重跑 holdout 和配对实验。当前三 seed 结果是诊断证据，不能当作论文效果。
4. 再扩展独立音频、时长/生成长度分层，使用固定最终配置覆盖 λ4–8、多 seed，并实现/验证完整方案与论文基线对照。现有64音频重复请求不代表真实多用户内容分布。

## 结果口径与易错点

平均响应时延是到达至首次**真实非空语音 unit 输出**的时间，不是完整回答结束时间。50秒是到达窗口，窗口后必须 drain。goodput 中 emission events 与 codec units 分开记录，不能把同一批 unit 内零间隔当成流畅输出。任何实际超过333 ms的间隔都保留，不因预测合格而删除。

此前的低负载 profile holdout 和 cap4 运行仅作历史记录。当前最新 holdout 是64请求/474周期；真实三 seed 的 ITL 违例及预测误差详见上述审计 JSON。不能因周期预测误差低于余量就将真实语音 ITL 违例判为合格。

保留独立数值正确性：逐层/完整 encoder、chunked/完整 prefill、mixed/独立 batch、CUDA graph padded hidden/logits、官方 CTC、HF backbone 等报告。模型输出内容变化与性能变化需要分开解释。
