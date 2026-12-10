> 新策略说明：已删除 Future Generation Reserve，默认 margin=0。以下 GPU5 数据为旧策略历史记录，不代表新策略已通过验证。

> 历史诊断记录：部分数据集/参数/运行状态已被后续实验替代。当前交接状态以根目录 WORK_GUIDE.md 为准。

# VoLLM 性能偏差诊断

## 已确认并修正的问题

| 问题 | 证据与影响 | 修正 |
|---|---|---|
| 生成容量限制阻止阶段解耦 | 第一轮两种策略对 7,576 个请求都只执行一次完整 encoder 和 prefill，FG 实际没触发 | 容量只限制进入生成状态，等待请求可提前编码；禁止仅为绕过容量而分成 n−1 个 token |
| 满载时 FG 只编码一个请求 | coarse 能组批，FG 却先进入单请求编码分支，违背论文优先较大 encoder batch 的取舍 | 满载时进入共同组批分支，FG 选择较大 batch、较少层数；回归检查覆盖 4 请求×3 层与 3 请求×4 层的差异 |
| decoder 分组的截止时间计算错误 | 各组输出时间不同，旧版却要求最后一组赶上最早一组的 deadline，误判可行计划 | 按 earliest deadline 排列 ongoing，计算逐组累计输出时间，分别检查 deadline；同时保留整轮上限 |
| 纯 decode 走 MIXED 路径 | 没有使用 SGLang 的 decode attention 和 graph replay | 切回 DECODE；保存 capture 的 hidden-state buffer 供 CTC 使用；数值验证覆盖 batch 5 padding 到 8 后的 logits、hidden 和 greedy token |
| CTC profile 网格太稀疏 | batch 9 可能按 16 个估算，叠加历史长度上取整；曾出现预测约 217 ms、实测约 120 ms 的差异 | 对实际使用的 batch 1–4 和更密的长度点实测，5 次 warmup、20 次测量；增加独立 DECODE 延迟面 |
| prefill 搜索漏掉完整完成 | decoder 拆批会改变成本，不能假定完整 prefill 一定比所有 partial 候选更难放入预算 | 先检查完整 prefill，不可行时再二分找 partial |
| CPU 路径与重复成本查询 | 每请求启动 FFmpeg，反复扫描相同 profile 坐标 | 对标准 WAV 直接读取，profile 查询缓存；记录 scheduler CPU 时间 |

标准 16 kHz 单声道 PCM16 WAV 在 16 个独立文件上与官方 FFmpeg 解码数组逐位一致，读取均值从 8.94 ms 降至 0.45 ms。其他输入格式仍沿用 FFmpeg。作者语料先经同一 FFmpeg 路径一次性归一化，两策略复用相同音频。

预测可能超时时，运行时优先推进已接纳请求、不插入新工作，并记录恢复周期和实际输出间隔。不会因预测不足丢请求或丢弃尾部；真实超过 333 ms 的间隔仍完整计入指标，存在这种间隔的运行不能宣称 QoE 验收通过。

## 工程选择与论文要求

论文明确给出 333 ms、单 A800、SGLang 0.3.4.post2、泊松 λ=4–8、50 秒窗口、FG encoder layerwise + adaptive prefill 的组合消融。具体并发上限、decoder 拆分阈值、margin、种子和生成上限未公开。

本实现对 decoder 递归应用二分，直到组内请求数不超过阈值；cost 和 executor 共用分组函数。论文仅描述超过阈值后二分，递归和阈值 4 是工程选择，不能声称是作者原始参数。

余量依据独立 holdout 的预测误差选择。一次冷启动测得 7.55 ms 低估后，采用 16 ms，未按目标收益选择。并发候选在独立官方样例的 burst64 和 Poisson λ=8 上校准，选择两项实际间隔均不超过 333 ms 的最大候选。校准不使用评测子集收益。

## 数据与对照实验

SpokenNativQA 在第一轮平均只产生约 28 个生成步骤，官方样例约 51 步。回答长度会改变 CTC 压力和细粒度机制触发率，不能用该替代集单独否定论文效果。

当前使用作者公开的 [ICTNLP/InstructS2S-200K](https://huggingface.co/datasets/ICTNLP/InstructS2S-200K)，revision `27c93b30be652905399d46abb232003dc78942d1`，CC BY-NC 4.0。固定取 tar 顺序中前 64 个不同对话的首轮用户音频，不根据输出或收益筛选，并使用归档内匹配的标注。

64 条原始 WAV 约 27.3 MB。tar 首成员是约 1 GB 的标注，因此获取音频必须读取约 364 MiB 压缩前缀；全部经本地反向代理和严格 HTTP Range 下载。未读取完整 10 GiB 分片或 345 GB 数据集。保留压缩块、原始音频、归一化音频的 SHA-256，未宣称验证完整分片哈希。

小实验固定同一模型、FP16、greedy/EOS、最多 256 个生成步骤、相同音频、到达 trace、profile、deadline 和 executor，交替策略运行顺序。只切换 encoder 分层和 prefill 分块；所有请求排空，报告首个真实语音输出和实际非空输出间隔。

当前初步实验使用 64 条音频、10 秒到达窗口。它仍区别于论文原数据和 50 秒窗口。是否接近论文，需要同时检查数值正确、真实分支触发、QoE 和配对收益；不能把其中一项通过当成全部通过。

论文图 13 A800 目标：λ=4、5、6、7、8 的 FG 时延降幅为 11.0%、7.7%、10.1%、15.3%、3.3%。原始作者 artifact 不可用，种子和 profile 细节未公开，仍限制逐点对齐。

结果、日志和后续验证索引见 `artifacts/performance-diagnosis.json`。

## 2026-12-09 GPU5 配对续验

后续测试使用 auto admission、50 秒 Poisson λ=8、同一份64条 InstructS2S 样本、margin 50 ms、encoder batch limit 4、decoder split threshold 4。三个 FG/coarse 配对全部排空，且每组内代码/profile/settings/GPU UUID 相同：

| Seed | Requests | FG 首响应均值 | Coarse 首响应均值 | FG 降幅 | FG/Coarse 最大 ITL |
|---:|---:|---:|---:|---:|---:|
| 42 | 369 | 55,079.64 ms | 54,555.02 ms | −0.96% | 355.39/306.79 ms |
| 43 | 425 | 67,034.73 ms | 65,881.88 ms | −1.75% | 285.65/255.82 ms |
| 44 | 432 | 68,292.58 ms | 68,174.57 ms | −0.17% | 277.53/333.57 ms |

三组平均降幅−0.962%，近似95% t区间[−2.92%, +1.00%]。FG在seed42有一次实际ITL违例，coarse在seed44有一次；因此当前数据既不证明FG稳定满足QoE，也不证明其普遍无效。FG部分encoder spans为32/16/24，partial-prefill chunks为0/2/0，最大生成批量9–10；这确认固定cap4导致阶段停滞的问题已解除。每组有8–9个请求的生成长度略有不同，解释时保留该输出差异。

当前代码还有两项未由论文参数支持的吞吐约束需要实测：`generation_reserve_ms()`要求声明生成上限下的最坏纯decode预测≤283 ms，但拒绝次数未记录；`decoder_split_threshold=4`将batch10拆成3+2+3+2，现有CTC曲面也只实测batch1–4。下一轮需用同一批真实hidden histories比较batch10、5+5、3+2+3+2，并记录CUDA event和端到端时延。
