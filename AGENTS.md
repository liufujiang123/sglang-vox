# Instructions for the next agent

Read `WORK_GUIDE.md` before changing code or interpreting results. It is the current handoff; older notes contain superseded dataset and concurrency settings.

- Run dependency installation, downloads, preprocessing, tests and experiments inside Docker. Use the existing local reverse proxy for all downloads; do not silently fall back to direct server traffic.
- Real GPU work must go through `tools/queue_job.py` and an active, exclusive GPU0 runtime window. The previous window expired. Do not revive it or touch other users' GPU processes. Any new window must be bounded to at most 10 hours, including memory reservation.
- The default adaptive admission mode is `--max-active auto`. Integer caps remain solely for historical reproduction. The new admission code has CPU regression/replay evidence but no fresh GPU holdout.
- Never reuse an old `validated.json` after source/profile changes or bypass `check_ready()` for a result described as a validated benchmark.
- Keep FG/coarse input traces, generation settings, measured profiles, resource limits and executor identical. Preserve failed attempts and ITL violations. Do not tune against the target paper percentage or select favorable seeds.
- CPU replay results are simulations. They are not measured GPU latency, throughput, ITL validation or reproduction gains.
- No Hugging Face/GitHub credentials, private keys, `.env` files or runtime authentication material belong in this repository. Model weights are external assets.
- Finish the pending seed43 GPU holdout and paired experiment before scaling to all paper workloads. The complete VoLLM-versus-paper-baseline comparison has not been run.
