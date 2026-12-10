# VoLLM / A800 Docker reproduction

下一位协作者请先读 [工作指南与交接状态](WORK_GUIDE.md)。仓库包含论文、源码、可恢复的64条音频、历史实验原始记录与上游依赖；先在 Docker 内运行 `python tools/restore_handoff.py`，分片会校验 SHA-256 后还原。模型权重保存在外部共享目录。

依赖关系、论文配置、图 13 的目标与未公开参数见 [复现分析](docs/reproduction-analysis.md)。已完成真实 A800 的小规模 FG/coarse 消融，当前使用作者公开的 InstructS2S-200K 固定 64 条音频。旧 cap4 实验存在容量门控导致 FG 不触发的问题；默认准入现已改为按时延预算判断，修正与验证边界见 [准入诊断](docs/admission-fix.md)。修正后的真实 GPU 性能尚待重跑。

所有依赖安装、模型下载、预处理、验证和实验均在 Docker 中执行。共享模型目录只读挂载。本项目下载的权重保存在宿主机 `/home/share/lfj/vollm-repro/assets`，通过项目 `assets` 链接访问，避免填满 `/home`。GPU 实验必须先提交队列，由已有运行时释放预留、执行任务、结束后立即恢复预留；不要直接对 GPU0 启动额外进程。

构建匹配旧 SGLang 的镜像（代理来自当前 Codex 环境）：

```bash
docker build --network host \
  --build-arg HTTP_PROXY=http://127.0.0.1:11117 \
  --build-arg HTTPS_PROXY=http://127.0.0.1:11117 \
  -t lfj-vollm:sglang-0.3.4.post2 .
```

运行 CPU 合约测试：

```bash
docker exec lfj-vollm-dev python -m unittest discover -s tests -v
```

论文原数据集受人工授权门控。当前使用 `ICTNLP/InstructS2S-200K` 的固定64条语音及标注，运行所需规范化WAV已经打包。`data_prep/download_instruct_subset.py` 保留了按需获取流程；无需重新下载整个数据集。原数据下载器仍保留供获得授权后使用，认证信息只通过环境或标准输入注入。

匹配环境就绪后，先执行 `tools/install_port.py` 注册自定义模型。之后依次通过 GPU 队列提交真实权重的 backend 数值检查、offline profiling、独立 holdout 检查和 benchmark。`tools/queue_job.py --wait --timeout 3600 -- python tools/validate_backend.py` 是队列提交接口；运行时只有一份固定的 10 小时租期，不自动续期。

`tools/validate_backend.py` 比较整段/逐层 encoder、整段/chunked prefill、混合/独立 batch、官方 CTC 实现及 HF Llama backbone。`tools/profile_model.py` 产生真实 GPU profile，不含合成性能结果。`tools/make_traces.py` 固化到达轨迹；`tools/run_benchmark.py` 重放轨迹并保存逐事件日志。正式 benchmark 在存在通过的 backend 与 profile 校验之前不会启用。

`--max-active auto`（默认）仅按当前周期时延预算、逐请求输出截止时间和物理资源准入，已删除 Future Generation Reserve，默认 `--margin-ms 0` 使用完整 333 ms 预算，32 个驻留请求和 81,920 KV tokens 是当前后端的资源边界。整数 `--max-active 4` 只用于复查旧实验，不能作为论文动态准入的默认值。`encoder-batch-limit` 和 `decoder-split-threshold` 仍需独立校准，FG/coarse 共用设置。修改代码后必须重新通过 GPU holdout，旧 `validated.json` 不再授权新 benchmark。`--smoke` 只供工程验证。
