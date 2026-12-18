# Agent Notes

- Native Tessera (`tesserax`) CUDA binary recipe for 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121a`), requiring official `kindlingai/tessera` `>=0.8.10` (`94e64725d`, installed via `curl -LsSf https://tessera.kindlingai.dev/install | TESSERA_VERSION=0.8.10 sh`).
- Pairs pinned base weights `mistralai/NemoChonk-Nano-95B-A7B-Preview@734979ee6f2e51b194a223139ce58b00f7a6dde2` (`63.33 GB`) with the pinned EXLR8 dense overlay `kindlingai/mistral-5-nano-95b-dense-exlr8@dc27400bdb22c24484fe6bb0a39b113f4e76c88b` (`1.49 GB`) via `[weights.extra].dense_overlay`.
- Zero environment variables required. Launch with `tesserax --recipe . serve --host 0.0.0.0 --port 8100 --served-model-name mistral-5-nano` and verify readiness with `curl -sf http://127.0.0.1:8100/v1/models`.
- Exact `tesserax size` is `85,993,281,120 B` (`80.09 GiB`, `+37.22 GiB` sizing headroom) for `4,194,304` pooled FP8 KV tokens (`5,760 B/tok` linear KV slope across 16 slots up to 1M context); CUDA graph capture and MTP-3 runtime allocations leave `12.45 GiB` observed minimum live `MemAvailable` with `0` OOMs.
- Offline `tesserax check-kernels --arch sm_121a --max-spills 0` passed `195/195` with `0` spills; Tekken v15 gate passed `7/7` (`97.34%` prefix cache hit); 20-prompt GOLD KL gate passed `TARGET_PASS` (`mean_kl = 0.00663`, `97.82%` top-1).
- Keep `sampling_defaults = "model"` with `[config."generation_config.json"]` (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`) and `guided = true`.
