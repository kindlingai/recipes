# Agent Notes
- Native Tessera CUDA binary recipe for one NVIDIA RTX 2080 (Turing, `sm_75`, 8 GB); no Docker image required.
- The release `tesserax` for Linux x86_64 holds the CUDA backend; the host needs the NVIDIA driver and CUDA NVRTC (the `ghcr.io/kindlingai/tessera` image ships NVRTC).
- `kv_store = "off"`: Tessera's default host-RAM prefix tier is sized from free host RAM and never hits for unique audio.
- `tessera.bytes` is `need` from `tesserax --recipe . size`; the process peaks near 3.6 GiB because `size` does not count the audio encoder's working memory. Keep `recipe.toml` and `kindling.json` synchronized.
