> 历史记录：下文描述上一版 reserve + margin50。当前版本已取消 Future Generation Reserve，默认 margin=0；保留当前周期、逐请求 deadline 与物理资源检查。GPU5 历史结果不是新版本验收结果。最新执行顺序见 WORK_GUIDE.md。

# 固定 cap 门控修正

当前状态及可执行交接步骤见根目录 `WORK_GUIDE.md`。默认 adaptive scheduler 已改为 `max_active=None` / `--max-active auto`，固定4请求门控仅保留在显式 legacy integer cap 模式中。

新请求完整 prefill 的准入依次检查物理驻留/KV容量、当前时延预算、已有请求的逐组输出截止时间、后续生成长度增长带来的纯decode成本。Encoder 和真正由当前预算限制的 partial prefill 不再由固定4请求门控。若仅是后续准入保护不允许完成，则按组推进 Encoder，不制造361+1的小块。

未来生成 reserve 是复现工程补充保护，不是论文公布的原参数。它使用已测 lookup 边界和各请求声明的最大生成长度，不预测实际EOS，也不保证CTC每一步输出非空。64请求 GPU holdout 已完成（最大真实间隔206.56 ms，周期预测MAE4.77 ms），但它循环使用10条官方音频，不能代表充分场景覆盖。

Docker CPU回归34项通过。λ=8三 seed 的真实 FG/coarse 配对已完成；FG部分encoder确实触发，最大生成批量9–10，但首响应降幅点估计为−0.96%（n=3），FG和coarse分别有一次ITL违例。未来 reserve 的拒绝次数尚未埋点。最新逐组审计在 `artifacts/diagnostics/auto-seed{42,43,44}-gpu5-pair-audit.json`；不要把结果描述为论文性能收益。

下一轮重点审计 `generation_reserve_ms()` 的拒绝次数和预测分布。它要求新请求通过完整prefill后，声明的剩余生成上限内所有查表边界的纯decode最坏耗时仍不超过283 ms；这可能限制有效并发，且论文算法没有公开此项约束。另需测量 decoder batch 10、5+5、3+2+3+2 的同输入耗时，目前 profile 只含batch 1–4。
