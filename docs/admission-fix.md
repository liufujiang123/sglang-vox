# 当前准入策略与历史问题记录

## 当前实现（2026-12-10）

当前默认准入不再使用 Future Generation Reserve，也不再使用 50 ms 防御性余量。

- `max_active=auto` 不设置人为的生成请求并发上限。
- 每轮只检查当前周期的 profile 预测成本，默认完整预算为 333 ms。
- 对已有生成请求，按各自 Speech Decoder 分组输出时间检查 ITL deadline。
- 物理资源限制继续保留：最多 32 个驻留请求、81,920 KV tokens。这是显存/驻留容量边界，不是未来 Decode 延迟 reserve。
- 当前调度、Holdout、benchmark 和校准入口默认 margin 均为 0。
- `tools/calibrate_profile.py` 默认且由 `tools/experiment_pipeline.py` 显式指定 `--target-ms 333`。旧版默认 290 ms 等价于额外保留 43 ms，本次一并取消。
- `tools/calibrate_cycle_cap.py`、`experiments/calibrate_runtime.py` 也统一使用 0 margin；配对结果分析对缺失 margin 字段的兼容默认值也改为 0。

当前预算的含义是：

```
T_current_cycle <= 333 ms
```

不再要求请求未来整个生成生命周期的最坏纯 Decode 成本低于某个额外阈值。取消 reserve 后，后续 Decode 可能出现实际 ITL 违规；必须保留并如实报告，不得通过预测值将其过滤。

## Holdout 验收

预测残差作为诊断量报告，不要求每一个实际周期都严格小于预测值（否则零 margin 会把任意微小低估判成失败）。真正的服务质量验收仍使用实际非空语音输出间隔：必须有有效输出和间隔样本，且最大实际 ITL 不超过 333 ms。Holdout 通过后，benchmark 还必须使用匹配的 profile 与代码签名。

## 历史版本（仅用于解释旧实验）

早期实现曾同时采用 Future Generation Reserve 和 50 ms margin，预算为 283 ms；旧 GPU5 运行目录包含 `m50`，其 `settings.json` 和 `results.json` 中的 `margin_ms=50` 是历史事实，不能改写为新策略结果。旧版 `WORK_GUIDE.md` 和早期实验报告中的 283 ms、reserve 拒绝逻辑也只描述该历史版本。

上一轮代码修改已删除 scheduler/cost 主路径中的 reserve，但没有同步清理所有入口：profile calibrator 仍默认 target=290 ms（隐含 43 ms headroom），另两个校准工具仍使用 16 ms，文档也保留了互相矛盾的旧正文。本次修正将这些活动入口统一到完整 333 ms，并改写本文件以明确区分当前实现与历史实验。

## 下一步验证

1. 在项目 Docker 环境运行 `python -m unittest discover -s tests -v`。
2. 使用新目录保存 Holdout 产物，不能复用旧 `validated.json`；通过 GPU 队列执行真实 Holdout。
3. Holdout 通过后，以相同 trace、样本、profile、资源配置和零 margin 运行 FG/coarse 配对实验。
4. 报告实际 ITL 违规、预测低估、生成 batch、首响应时延和吞吐；不因取消 reserve 而预设性能一定提升。
