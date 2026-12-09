# VoLLM 复现工作指南与交接记录

交接日期：2026-12-09，Asia/Shanghai。先读本文，再读论文与代码。项目仍在修正和小规模验证阶段，**没有达到论文收益，也没有完成整体方案对论文基线的性能复现**。

## 用户目标与要求

复现论文 *VoLLM: Smoothness-aware Serving of LLM-powered Voice Q&A via Adaptive Preemption*，IPDPS 2026，321–333 页，DOI `10.1109/IPDPS65963.2026.00037`。使用单张 A800 80GB，尽可能对齐论文后半部分的配置、消融和整体效果。所有环境、下载、数据处理、验证和实验都在 Docker 内完成。下载必须走本地反向代理，不得直接使用服务器出口；本机此前使用 `http://127.0.0.1:11117`，换机器先核实代理可用性，不在仓库保存认证信息。

模型内部是 Speech Encoder → projector → LLM Backbone → Speech Decoder。论文的三个系统组件则是 offline profiler、adaptive preemption scheduler、stateful batch executor。两组三组件不要混淆。

## 第一优先级：已改的准入门控需要 GPU 验证

用户指出原 `max_active=4` 让满载请求几乎只能 decode。源码并无顶层 `available_slots<=0` 返回，但 `add_prefill()` 与其调用方存在等效门控：cap 已满且完整 prefill 单看时延可行时，跳过 prefill 并提前返回。这使平均首语音响应达到约 88 秒，而 FG 没触发。

已完成的修改：

1. `vollm/scheduler.py` 默认 `max_active=None`，CLI 用 `--max-active auto` 表示动态准入；按预测耗时和逐请求输出截止时间判断，不再用固定 4 个生成请求阻止准入。整数 cap 保留用于复查历史运行。
2. `vollm/cost.py` 检查当前后端的真实资源边界：最多 32 个驻留请求、81,920 KV tokens。部分 prefill 也占请求槽；预留完整 prompt 加 `max_new_tokens` 的 KV 空间。
3. 去掉固定 cap 后，单看当前短 CTC history 会过量接纳，未来 history 增长时可能超时。新增 `generation_reserve_ms()`，在 profile 查表边界和请求生成上限处检查未来纯 decode 周期成本。**这是工程保护，并非论文已公开的原始算法细节**；两策略共用，后续应单独评估其保守程度与 CPU 开销。
4. 只因未来准入保护而被挡住时，不制造 `prompt_length-1 + 1` 的伪切块；编码仍能组批推进。只有真实时延预算不足才进行分块。
5. benchmark、holdout、pipeline 和示例入口已适配 `auto`。旧 profile 的验证签名因源代码变化而失效，这是预期行为。

Docker CPU 测试 **30 项通过**，日志 `artifacts/diagnostics/handoff-tests.log`。三个固定 λ=8 轨迹已使用实测 A800 profile 做 CPU 回放：

| seed | 请求数 | auto FG 最大生成批量 | 部分编码操作 | 分块 prefill 操作 | 模型回放最大 ITL |
|---:|---:|---:|---:|---:|---:|
| 42 | 369 | 10 | 16 | 6 | 287.26 ms |
| 43 | 425 | 9 | 48 | 4 | 282.60 ms |
| 44 | 432 | 9 | 32 | 0 | 282.50 ms |

这些是 **CPU 模型回放**，假设生成长度和非空 CTC 步骤沿用已记录的输出，不计实际 GPU 抖动、预处理和计划执行时间，不能作为真实性能或 ITL 验收。回放中 FG 相对 coarse 的平均响应改善仍接近零；仅证明“满 4 个后所有 prefill 停住”的机制已解除。记录位于 `artifacts/diagnostics/admission-replay-seed{42,43,44}.json`。

新 GPU 配对计划已准备在 `artifacts/pilots/paper-window-lambda8-auto-e2e-m50-seed43/validation-plan.json`。新 profile 目录为 `artifacts/profile-admission`，复制了旧实测曲面，**没有复制通过凭证**。seed43 trace 和 samples 与旧 cap4 实验逐字节相同，先 holdout、通过后才允许配对 benchmark。

## 真实 GPU 实验目前的结果

当前主要数据为 `ICTNLP/InstructS2S-200K` 的固定 64 条语音。最近完整实验是 `artifacts/pilots/paper-window-lambda8-cap4-e2e-m50`：50 秒 Poisson λ=8，seed42/43/44，各跑 FG 与 coarse，全部排空。

| seed | FG 平均首语音响应 | coarse 平均首语音响应 | FG 降幅 | FG / coarse 最大 ITL |
|---:|---:|---:|---:|---:|
| 42 | 73,795.63 ms | 72,942.38 ms | −1.17% | 199.45 / 199.45 ms |
| 43 | 88,959.97 ms | 88,446.14 ms | −0.58% | 207.78 / 176.46 ms |
| 44 | 89,208.76 ms | 90,511.43 ms | +1.44% | 227.53 / 740.31 ms |

配对降幅均值 −0.104%，三种子 t 区间约 [−3.503%, +3.295%]。seed44 coarse 有 ITL 违规，不能视为满足约束。旧 cap4 的两种策略都没有部分编码或分块 prefill。因此这些结果不能证明论文 FG 机制无效，也不能宣称整套论文复现成功。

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
- 论文 PDF 和提取文本在仓库根目录。项目代码许可证与数据、模型、论文和上游许可证不同，参见 `THIRD_PARTY_NOTICES.md`。

## Docker 环境与恢复步骤

本机项目 `/home/lfj/sglang-vox` 挂载为 `/work`。CPU dev 容器 `lfj-vollm-dev` 存在；它并不等同于装好 SGLang 的 GPU 镜像。GPU 镜像是 `lfj-vollm:sglang-0.3.4.post2-ffmpeg`。固定环境为 Torch2.4、CUDA12.1、SGLang0.3.4.post2、FP16、FlashInfer、原生 decode CUDA graph；完整版本见 `requirements.txt` 和实测 `environment.json`。

在现有 Docker 内先恢复归档、检查 CPU 测试：

```bash
docker exec -w /work lfj-vollm-dev python tools/restore_handoff.py
docker exec -w /work lfj-vollm-dev env PYTHONPATH=/work python -m unittest discover -s tests -v
```

新机器构建方式见 Dockerfile/README：`docker build --network host`，将有效本地代理作为 HTTP_PROXY/HTTPS_PROXY build args。模型目录挂到 `/work/assets/Llama-3.1-8B-Omni`，共享目录可挂 `/share`。CPU dev 可不暴露 GPU；GPU runtime 只能暴露目标 GPU0，`vollm/guard.py` 当前固定了本机 GPU0 UUID，换服务器需明确记录并更新该绑定。

`ops/gpu_queue.py` 是 runtime 队列模板，`tools/queue_job.py` 是提交入口。只打包模板，不打包旧 lease、PID、凭据和占用状态。启动 runtime 前先检查 GPU0 资源归属。本机旧 window 已结束且曾观察到 GPU0 上其他进程，不能停止或抢占它们；也不能直接重启旧 runtime 假装 lease 仍有效。

## 下一步执行顺序

1. 阅读 `vollm/scheduler.py`、`vollm/cost.py` 和本指南，复查动态准入及未来生成 reserve。CPU 测试通过只说明逻辑回归；需要独立 GPU 验证 CPU 开销、预测误差与非空 CTC 输出间隔。
2. 在确认独占 GPU0 并建立有效、最长10小时的新运行窗口后，先提交下面的 holdout。既有 GPU backend 数值验证报告可追溯，但新环境或 backend 变更需要重新执行 `tools/validate_backend.py`。
3. holdout 通过后，用同一份新 profile 跑 seed43 两策略。不要传 `--smoke` 绕过验证。旧 `validated.json` 和过期 code hash 不能手动改成通过。

```bash
docker exec -w /work lfj-vollm-dev env PYTHONPATH=/work python tools/queue_job.py --wait --timeout 3600 -- python tools/validate_profile.py --profile artifacts/profile-admission --max-active auto --encoder-batch-limit 4 --decoder-split-threshold 4 --margin-ms 50 --holdout-size 64

docker exec -w /work lfj-vollm-dev env PYTHONPATH=/work python tools/queue_job.py --wait --timeout 3600 -- python experiments/small_scale.py run --out artifacts/pilots/paper-window-lambda8-auto-e2e-m50-seed43 --profile artifacts/profile-admission
```

4. 检查 `cycles.jsonl` 中阶段耗时、scheduler CPU 时间、部分编码/prefill 次数、最大 batch、预测误差；检查所有真实非空 speech 事件之间的 ITL。一次 LLM step 可能没有非空 CTC 输出；单周期小于333 ms不等于真实 ITL 合格。
5. 若 FG 触发且两组 ITL 合格却仍无优势，分析编码组批与单请求预编码的开销、prefill token 长度分布、CTC 占比、未来 reserve 保守性；不要只把 cap 调到能出现目标百分比。
6. 再扩展独立音频、时长/生成长度分层，使用固定最终配置覆盖 λ4–8、多 seed，并实现/验证完整方案与论文基线对照。现有64音频重复请求不代表真实多用户内容分布。

## 结果口径与易错点

平均响应时延是到达至首次**真实非空语音 unit 输出**的时间，不是完整回答结束时间。50秒是到达窗口，窗口后必须 drain。goodput 中 emission events 与 codec units 分开记录，不能把同一批 unit 内零间隔当成流畅输出。任何实际超过333 ms的间隔都保留，不因预测合格而删除。

此前 profile holdout 是64请求循环10条官方音频，共860周期；最大预测偏差约2.35 ms、最大间隔138.9 ms。它仅是小规模闭环检查，不能支撑充分场景覆盖。真实 seed42 中曾有周期低估70.8 ms；seed44 coarse 曾有740 ms级停顿，说明 GPU 抖动和持久负载仍需验证。

保留独立数值正确性：逐层/完整 encoder、chunked/完整 prefill、mixed/独立 batch、CUDA graph padded hidden/logits、官方 CTC、HF backbone 等报告。模型输出内容变化与性能变化需要分开解释。
