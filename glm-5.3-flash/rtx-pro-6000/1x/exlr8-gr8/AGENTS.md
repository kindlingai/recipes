# For agents: boot GLM-5.3-Flash on 1× RTX PRO 6000 Blackwell

You are booting this recipe for someone. Follow the steps in order and run each check. If a check fails, stop and tell
the person what failed. If this file and `knobs.sh`, `compose.yaml` or `.env.example` disagree, follow those files and
tell the person.

This recipe runs our pinned public `gr8` `linux/amd64` image
(`ghcr.io/bertholomus/gr8@sha256:e6e1727b686bbf5543bdc7718c3e79cf2a7a07e02e4ca1d73d1fbda79a530eef`, built from
[bertholomus/gr8](https://github.com/bertholomus/gr8) tag `beta-glm53f-pro6000-63eb8e7a`, offered upstream in
[kindlingai/gr8#691](https://github.com/kindlingai/gr8/pull/691)) with read-only mounts for `entrypoint.sh`, `knobs.sh`,
`bin/gr8`, `hot_experts_glm53f.txt`, `manifests/`, and `kv-store.yaml`. Nothing is built locally.

## 1. Check the box

- One NVIDIA RTX PRO 6000 Blackwell GPU (96 GB GDDR7, `sm_120a`); PCIe Gen5 x16 recommended.
- Host RAM:
  - `TUNE=speed` (`bit201-k4sh`, default): at least **32 GB** system RAM (~6.3 GiB pinned host slabs).
  - `TUNE=balanced` (`bit248-opt`): at least **64 GB** system RAM (~23.3 GiB pinned host slabs).
  - `TUNE=quality` (`k3-k4sh`): at least **96 GB** system RAM (~43.6 GiB pinned host slabs).
  - `TUNE=max-quality` (`k4`): at least **128 GB** system RAM (~83.5 GiB pinned host slabs).
- Docker and the NVIDIA Container Toolkit are installed: `docker info | grep -i nvidia` shows the `nvidia` runtime.
- Free disk on fast local NVMe: ~88 GB for `bit201-k4sh` (~105 GB for `bit248-opt`, ~126 GB for `k3-k4sh`) plus up
  to 64 GB for the prompt cache (`kv-store.yaml`).
- Hugging Face is reachable: `curl -sI https://huggingface.co` answers (unless booting from a local `MODEL_DIR`).
  `gr8`'s byte-range fetcher automatically fetches the exact K2/K3/K4 expert halves named by the bundled manifest.
- On multi-GPU hosts, pin a single GPU by replacing `count: all` in `compose.yaml` with `device_ids: ["<idx>"]` (or
  add a local `compose.override.yaml`).

## 2. Write .env and pick settings

Copy `.env.example` to `.env`. It is ready to boot `TUNE=speed` (`bit201-k4sh`, 1M context, 4 sessions) as-is.

| `TUNE` | what `knobs.sh` sets | VRAM + pinned RAM | tradeoff |
|---|---|---|---|
| `speed` (default) | `manifests/exlr8-manifest-bit201-k4sh.json` | ~67.5 GiB VRAM + ~6.3 GiB RAM (~91.5% VRAM) | Same speed as `bit201` (96–193 tok/s, 2.7–2.8K prefill) + shared K4: HumanEval 93.3%, 42K toolcall 0/40, RealMark `C+` |
| `balanced` | `manifests/exlr8-manifest-bit248-opt.json` | ~67.5 GiB VRAM + ~23.3 GiB RAM (~74% VRAM) | Shared K4 + top-5,700 KL-sensitivity × hot-rank K3 (`L15–22` peaked): KL 0.0597 (−52.1%), HumanEval 96.3%, GSM8K 96.8%, 42K toolcall 0/40, agent_tools 10/10 |
| `quality` | `manifests/exlr8-manifest-k3-k4sh.json` | ~67.5 GiB VRAM + ~43.6 GiB RAM (~60.7% VRAM) | Full 3-bit K3 routed + shared K4: KL 0.0391 vs `k4` (95.3% top-1), 45–56 tok/s single stream |
| `max-quality` | `VARIANT=k4` | ~64.5–67.5 GiB VRAM + ~80–84 GiB RAM | Full 4-bit K4 reference (requires ≥ 128 GB RAM) |

An explicit `VARIANT=` in `.env` always overrides `TUNE` (both bundled names like `bit201-k4sh` and stock Hugging Face
manifests like `bit201` or `k3` work directly).

## 3. Boot

```bash
cp .env.example .env
docker compose up -d
docker compose logs -f
```

If the very first boot after weight download and drafter conversion logs `[0.0% VRAM]` on the `direct slab load` line
and exits with `g6: KDA: cudaMalloc mx decode record`, run `docker compose stop && docker compose up -d` once.

## 4. Check that it serves

- `docker compose exec gr8 /opt/glm53f-pro6000/bin/gr8 glm53f health` exits 0 (`docker compose ps` shows `healthy`).
- `curl -s localhost:8100/v1/models` lists `glm-5.3-flash` with `max_model_len: 1048576`.
- `docker compose exec gr8 /opt/glm53f-pro6000/bin/gr8 glm53f smoke` passes **14/14** checks.

## 5. Mandatory RealMark quality & tool-calling gate

Before updating the engine pin, manifest, or serving defaults, run the latest **Kindling AI RealMark**
(`https://github.com/kindlingai/realmark`, `main`) against the live endpoint:

```bash
python3 -I ripal.py \
  --base-url http://127.0.0.1:8100/v1 \
  --model glm-5.3-flash \
  --lanes 1 2 4 \
  --probe \
  --extra-body '{"chat_template_kwargs": {"reasoning_effort": "low"}}' \
  --ui plain --color never \
  --output docs/results/<tier>-realmark.json
```

Verify `48/48` tasks complete across `C=1, 2, 4`, `0` transient/API errors, `0` buffered streams, `0` garbled tool
outputs, and update `kindling.json`, `docs/card.png`, and `docs/results/<tier>-realmark.{card.txt,png}`.

## 6. Stop

```bash
docker compose down
```

## Rules for changes to this recipe

- Run `bash tests/test_recipe.sh` and `cp .env.example .env && docker compose -f compose.yaml config >/dev/null` before committing.
- Never add a `Dockerfile`, local engine build, or private host paths/IPs.
- Keep `README.md`, `kindling.json`, `docs/card.png`, `manifests/`, and `compose.yaml` in agreement on the exact image digest and measured numbers.
