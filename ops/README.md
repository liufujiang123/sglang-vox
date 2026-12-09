# GPU runtime 模板

GPU 队列控制代码位于本目录；它创建最长10小时的固定运行窗口，在任务间预留显存，任务退出后恢复预留。启动前必须确认目标 GPU0 独占可用。

旧 `.runtime/` 状态不随交接包发布。新机器需要创建新的运行窗口；本机旧窗口已过期，不能直接复用旧 lease。不要自动续期，也不要停止其他用户的任务。

下列命令说明新环境的挂载关系；GPU UUID 必须与 `vollm/guard.py` 的显式绑定一致，代理端口按新环境核实。镜像需先按根目录 Dockerfile 构建。

```bash
docker run -d --name vollm-gpu-runtime --network host --ipc host \
  --gpus device=GPU-48bfce1e-ea20-abcf-5b31-6c1444d06380 \
  -v "$PWD:/work" -v /home/share:/share:ro \
  -e HTTP_PROXY=http://127.0.0.1:11117 \
  -e HTTPS_PROXY=http://127.0.0.1:11117 \
  lfj-vollm:sglang-0.3.4.post2 \
  python ops/gpu_queue.py --hours 10 --queue-dir /work/.runtime/queue
```

模型目录需同时以 `assets/Llama-3.1-8B-Omni` 可见。提交任务使用 `tools/queue_job.py`，具体待验证命令在 `WORK_GUIDE.md`。
