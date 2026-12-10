# Instructions for the next agent

Read `WORK_GUIDE.md` before changing code or interpreting results. It is the current handoff; older notes contain superseded dataset and concurrency settings.

- Run dependency installation, downloads, preprocessing, tests and experiments inside Docker. Use the existing local reverse proxy for all downloads; do not silently fall back to direct server traffic.
- Real GPU work must go through `tools/queue_job.py` and an active, exclusive runtime explicitly bound to one GPU UUID. Do not assume GPU0 or change an existing lease's device/deadline. Never touch other users' GPU processes; any window is bounded to at most 10 hours, including memory reservation.
- The default adaptive admission mode is `--max-active auto`. Integer caps remain solely for historical reproduction. A real holdout and three real FG/coarse pairs have run on the same A800, but the measured FG gains are negative and each policy has one isolated ITL violation across the three seeds. See the latest table in `WORK_GUIDE.md`.
- The current policy uses only current-cycle profiled latency, per-request emission deadlines and physical resources. Future Generation Reserve is removed. All active scheduler/calibration defaults use zero margin, and `tools/calibrate_profile.py` must target the full 333 ms budget (no hidden 290 ms target / 43 ms headroom). Nonzero margins or lower calibration targets are explicit sensitivity/legacy runs only. Previous GPU5 results using reserve/margin 50 are historical, not validation of this policy. Record prediction errors and all actual ITL violations; run a fresh holdout before benchmarking.
- Speech Decoder splitting threshold 4 is also an unpublished engineering setting. The current profile only covers batch sizes 1–4. Measure batch 10 against sequential 5+5 and the current recursive 3+2+3+2 using the same real hidden histories before choosing a threshold.
- Never reuse an old `validated.json` after source/profile changes or bypass `check_ready()` for a result described as a validated benchmark.
- Keep FG/coarse input traces, generation settings, measured profiles, resource limits and executor identical. Preserve failed attempts and ITL violations. Do not tune against the target paper percentage or select favorable seeds.
- CPU replay results are simulations. They are not measured GPU latency, throughput, ITL validation or reproduction gains.
- No Hugging Face/GitHub credentials, private keys, `.env` files or runtime authentication material belong in this repository. Model weights are external assets.
- The completed checkpoint package predates the latest GPU5 runs; newer source, guide and audit summaries are in the repository root/`artifacts/diagnostics`. Do not overwrite them with an older copy.
- The complete VoLLM-versus-paper-baseline comparison has not been run. Do not claim full paper reproduction or a measured paper-level gain.
