# 固定 cap 门控修正

当前状态及可执行交接步骤见根目录 `WORK_GUIDE.md`。默认 adaptive scheduler 已改为 `max_active=None` / `--max-active auto`，固定4请求门控仅保留在显式 legacy integer cap 模式中。

新请求完整 prefill 的准入依次检查物理驻留/KV容量、当前时延预算、已有请求的逐组输出截止时间、后续生成长度增长带来的纯decode成本。Encoder 和真正由当前预算限制的 partial prefill 不再由固定4请求门控。若仅是后续准入保护不允许完成，则按组推进 Encoder，不制造361+1的小块。

未来生成 reserve 是复现工程补充保护，不是论文公布的原参数。它使用已测 lookup 边界和各请求声明的最大生成长度，不预测实际EOS，也不保证CTC每一步输出非空。GPU上的真实ITL与调度CPU开销尚需独立holdout。

本次30项Docker CPU测试通过。三个原始λ8轨迹回放中FG恢复了分层/分块，最大生成批量为9–10；这些记录是模型回放，不是GPU性能实验。原cap4真实实验仍保留在旧目录，新profile目录不含验证通过凭证。
