# Third-party materials

- Paper: *VoLLM: Smoothness-aware Serving of LLM-powered Voice Q&A via Adaptive Preemption*, IPDPS 2026, DOI https://doi.org/10.1109/IPDPS65963.2026.00037. The supplied PDF/text are reference materials and are not covered by this repository's Apache-2.0 code license.
- LLaMA-Omni source/examples: https://github.com/ictnlp/LLaMA-Omni, source snapshot commit `c63fd7221d1e6c2d22c85e781bc61e842835ed53`. The upstream LICENSE remains in the dependency archive.
- Model weights: https://huggingface.co/ICTNLP/Llama-3.1-8B-Omni, revision `4844429b4f81bc9cd93dcf5b1f0c66b8925fbab8`; weights are external and retain their original model/base-model license terms.
- Audio subset: https://huggingface.co/datasets/ICTNLP/InstructS2S-200K, revision `27c93b30be652905399d46abb232003dc78942d1`, attributed to ICTNLP, CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Sixty-four first-user-turn samples are included, converted to mono 16 kHz PCM16 using the official FFmpeg input path. Original source IDs, questions/answers, archive members and source/converted SHA-256 are in the dataset manifest. No full dataset shard is redistributed.
- Historical SpokenNativQA experiments: https://huggingface.co/datasets/QCRI/SpokenNativQA, revision `b2e9094344de59d7d2d67747a889c76a4bbeedf5`, CC BY-NC-SA 4.0. Only provenance and experiment records are included; its audio is not in the handoff bundle.
- SGLang: https://github.com/sgl-project/sglang, pinned `0.3.4.post2`; dependency source snapshot and upstream license are retained in the dependency archive. PyTorch, Whisper, CUDA-related dependencies retain their own licenses.

This is an independent reproduction. It is not the authors' released VoLLM implementation and does not claim to reproduce the published performance numbers.
