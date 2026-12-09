> 历史诊断记录：部分数据集/参数/运行状态已被后续实验替代。当前交接状态以根目录 WORK_GUIDE.md 为准。

# VoLLM 复现分析与对齐依据

依据本项目中的论文 PDF（IPDPS 2026，321–333 页），以及 ICTNLP/LLaMA-Omni 官方模型、代码。这里记录的是已核实的论文要求与实现选择；尚未取得论文性能复现结果。

## 三个系统组件如何依赖

```mermaid
flowchart LR
  M[完整 LLaMA-Omni 权重与原生 GPU 算子] --> P[离线 latency-bounded profiler]
  P -->|逐模块延迟模型与可行域| S[在线 adaptive preemption scheduler]
  A[到达请求与逐请求输出截止时间] --> S
  E[有状态 batch executor] -->|编码进度、KV 进度、hidden history、实际输出时间| S
  S -->|模块批次、编码层区间、prefill 区间| E
  E --> M
  E --> O[增量语音 units 与逐次输出事件]
```

Profiler 依赖真实执行路径：必须使用与在线执行器相同的权重、精度、kernel、张量形状、设备和 KV 缓存方式。它不能独立用另一套 HF 后端的耗时代替 SGLang 运行时耗时。Profiler 的采样边界依赖 333 ms 约束及输入长度范围，但不是由在线调度器逐请求调用。

Scheduler 依赖 profiler 给出的延迟和 executor 保存的状态。它先预留 ongoing 请求的 LLM decode + speech decode 成本，再按 Algorithm 1 处理上轮暂停的编码、上轮暂停的 prefill、新到达请求。编码器以层为单位暂停，prefill 以动态 token chunk 为单位暂停，语音解码器对单个请求保持完整执行。

Executor 实现调度决策，并保存 encoder 中间激活、完整或部分 prompt embeddings、逐请求 KV slots、LLM hidden history、CTC 已发送长度。它先执行编码，再执行 packed prefill/decode，最后执行语音解码。它可以按阶段形成不同 batch，并在语音解码阶段按阈值拆分批次。没有这个状态保存接口，scheduler 的细粒度决策无法落地。

三者形成运行时反馈闭环，但构建顺序应为：模型与基础执行路径 → 数值正确性 → 实测 profiler → scheduler → 全量执行闭环 → 消融。提前依据目标收益“拟合”延迟或输出结果不构成复现。

## 与模型内部三个阶段的区别

模型内部阶段是 speech encoder → projector → LLM → speech decoder。前两项把原始语音映射为 LLM embeddings；LLM 消费编码输出并维护 KV；CTC speech decoder 消费持续增长的 LLM hidden history，并输出离散语音 units。它们有逐请求数据依赖，但不同请求在不同阶段可以分别组批。

完整 `ICTNLP/Llama-3.1-8B-Omni` checkpoint 已含 Whisper encoder、projector 和 CTC 权重。权重索引中已确认这些参数，不能只拿共享目录里的纯 Llama-3.1-8B 代替。复现当前的语音 units 不必额外下载一份 Whisper-large-v3；若需要最终声波，还需单独接入官方 HiFi-GAN vocoder。

## 实现语言与性能选择

使用 Python 组织调度、状态与实验，GPU 密集运算沿用 PyTorch、SGLang 的 CUDA/C++ kernels。论文自己的实现就是 SGLang 0.3.4.post2 上的 2K+ 行 Python。把整体改写为 Rust 或手写 C++ 不会自动提高 GPU 算子效率，反而会改变 KV、attention 与执行路径，削弱对照有效性。本实现的 chunk 搜索采用单调延迟上包络上的二分搜索，减少在线 Python 规划成本；仍需将实际 scheduler CPU 时间计入每个请求的截止时间。

## 已核实配置

| 项目 | 论文依据 / 配置 |
|---|---|
| 设备 | 单 GPU；A800 80 GB；论文平台 A CPU 为 Xeon Platinum 8358 |
| SGLang | 0.3.4.post2，正文 IV，328 页 |
| 模型 | LLaMA-Omni，基于 Llama-3.1-8B-Instruct |
| 约束 | 333 ms，3 token/s；必须检查实际输出间隔 |
| 到达过程 | 泊松到达，λ=4、5、6、7、8 请求/秒 |
| 到达窗口 | 50 秒；窗口后必须 drain，不丢弃未完成请求 |
| 数据集 | Allen172/GLM-4_dialogue_dataset，573303 条；原始样本顺序未公开 |
| 基线 | No Preemption、Direct Preemption、SS256/512/768/1024/1280/2048 |
| 明确的消融 | 编码器逐层 + 动态 chunked prefill 一起开/关 |

`configs/paper.json` 保存论文证据；`configs/reproduction.json` 单独标注工程默认值。FP16 来自官方模型配置，不是论文明确公开的运行精度。PyTorch 2.4.0、CUDA 12.1、FlashInfer 0.1.6、FlashAttention 2.6.3 和 Transformers 4.45.2 是兼容旧 SGLang 的复现环境选择，并非论文公开的完整环境。

## 图 13 的 A800 目标

| λ | FG 相比 w/o FG 的平均响应时延下降 |
|---:|---:|
| 4 | 11.0% |
| 5 | 7.7% |
| 6 | 10.1% |
| 7 | 15.3% |
| 8 | 3.3% |

这些数字直接读取图中标签。论文没有对 profiler、scheduler、executor 分别给出三项独立消融收益。不能把图 13 的百分比分摊到三个组件，也不能要求三个组件各自达到 15.3%。需要复现的首先是组合框架和 FG 开关的配对效果。

## 可用数据集替代项

论文原数据集 `Allen172/GLM-4_dialogue_dataset` 仍受人工授权门控，当前账号不能读取音频文件。本轮统计实验改用 `QCRI/SpokenNativQA` 的公开 English-ASR-Whisper test split：这是“口语问题音频 → 文本答案”的任务，与 LLaMA-Omni 的语音问答输入比环境声音问答更接近。数据集论文说明问题由参与者自然朗读录制；公开英文 test split 有 2,322 条，当前公开许可为 CC BY-NC-SA 4.0。

为控制下载量，从固定 revision `b2e9094344de59d7d2d67747a889c76a4bbeedf5` 的 2,322 条索引中，以 seed 42 无放回抽样 512 条，只下载这些 WAV。HF 索引中 `file_path` 字段重复指向同一音频，因此下载器按每条记录的唯一 `file_name` 映射，并对照同 revision 的仓库音频清单及 LFS SHA-256 校验。清单、来源索引哈希、音频哈希、抽样种子和实际时长均保存在 `artifacts/data/spokennativqa/samples.json`。

该替代数据集是短日常问题录音，不等同于论文原始对话数据；公开部分也是 test split。因此这组结果只能用于检验三个服务组件在相近语音问答负载下的配对调度效果，不能称为对论文原数据集的严格复现，也不把模型回答准确率作为论文图 13 的指标。两个策略仍使用相同音频样本和原论文的 λ、50 秒泊松到达窗口、seed 与排空规则。

图 13 使用 mean user response time，需理解为首次语音响应等待；不能用完整回答结束时间代替。模型一次推理会给出多个 codec units，论文未公开它在 goodput 中按 unit 还是按输出事件计数的具体代码。本项目同时保存输出事件和 unit 数，避免用同一批次内部的零间隔伪造语音流畅性。

## 公平消融与验收

FG 和 coarse 必须复用同一模型 revision、输入清单、音频、到达时间、生成设置、profile、executor、decoder splitting、active cap、GPU 和测量区间；只改变 encoder layer-wise 与动态 chunked prefill 的开关。五组 λ 分别做配对比较，多随机种子报告分布、均值和置信区间。不得只挑最接近论文的单次运行。

每次实验记录首次真实语音输出、所有后续输出时间、完成时间、全部 units 数、调度预测与实际耗时。必须同时报告 timeout fraction、平均超时量、最大输出间隔、mean/tail response、goodput、总请求数与 drain 状态。通过丢请求、截断 50 秒后的尾部、缩短回答或静默替换数据得到的漂亮数字无效。

未公开的细节包括：种子、样本与顺序、max_new_tokens、EOS 策略、语音 token 统计方法、profile grid/拟合函数、安全余量、编码器饱和 batch、decoder splitting 阈值、CUDA/driver/kernel 版本、warmup/repeats、图 13 原始数值与误差条。首先固定并记录这些选择，再通过独立校准数据选择阈值；不能把目标百分比写进调度成本。

## 当前外部条件

- 论文附录的 `https://github.com/wxthu/VoLLM` 在 2026-12-08 经 GitHub API 核查返回 404，当前无法直接执行作者 artifact。
- 原数据集元数据可读，但文件为 `gated=manual`。提供的凭据认证返回 200，读取文件返回 403 / GatedRepo，账号尚不在授权名单。当前消融使用上面的公开替代数据集。
- HF-Mirror 的公开说明要求 gated 仓库先获原站授权；其元数据亦显示同一 revision 与 manual gate。未找到可核验的 ModelScope 同源公开镜像。
- 只下载需要的子集。Range reader 只读取必要 parquet row groups 与 audio/text 列；拒绝服务器忽略 Range 后退化为全量下载。保留语音原始字节与处理后的 SHA-256。由于 parquet 行组压缩，网络读取可能包括相邻未使用行，但不会下载全库。
- 官方仓库已有 10 条真实语音样例，可用于正确性验证；这些样例不是论文数据集，不能用于宣称图 13 已复现。

## 来源

- 本地论文：`VoLLM_Smoothness-aware_Serving_of_LLM-powered_Voice_QampA_via_Adaptive_Preemption.pdf`。
- 论文 DOI：https://doi.org/10.1109/IPDPS65963.2026.00037
- 官方模型：https://huggingface.co/ICTNLP/Llama-3.1-8B-Omni
- 官方模型代码：https://github.com/ictnlp/LLaMA-Omni
- 原始数据：https://huggingface.co/datasets/Allen172/GLM-4_dialogue_dataset
- 替代语音问答数据：https://huggingface.co/datasets/QCRI/SpokenNativQA
- 替代数据集论文：https://arxiv.org/abs/2505.19163
- 原 SGLang 安装说明：https://pypi.org/project/sglang/0.3.4.post2/
- 镜像说明：https://hf-mirror.com/
