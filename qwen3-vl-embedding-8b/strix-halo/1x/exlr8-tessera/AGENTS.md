# Agent Notes
- Native Tessera ROCm binary recipe for AMD Strix Halo (gfx1151); no Docker image required.
- The release `tesserax` for Linux x86_64 holds the ROCm backend; the host needs `/dev/kfd` and `/dev/dri` access (the `video` and `render` groups).
- Keep `recipe.toml` and `kindling.json` (`tessera.bytes` from `tesserax --recipe . size`) synchronized.
