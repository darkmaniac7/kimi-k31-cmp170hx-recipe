# Kimi K3.1 Pro on 80 GB CMP 170HX / GA100 + 2x RTX PRO 6000 Blackwell (`vLLM TP2 x PP5` / `PP4`)

Serve Moonshot AI's 2.8T-parameter **Kimi K3.1 Pro** (multimodal text + vision) across two hosts over 100 GbE RoCE in either of two verified production topologies:

- **8+2 (`TP2 x PP5`, `k31q` v2, 384K context):** 2x RTX PRO 6000 Blackwell 96 GB + 8x 80 GB PCIe Gen4 x16 GA100 GPUs (6x unlocked 80 GB CMP 170HX + 2x A100-converted 80 GB PCIe) serving the higher-bit **`k31q` v2** checkpoint (`691.26 GiB`, `3 b5 + 71 b4 + 18 b3`, **2.043 routed / 2.170 all-in bpw**) at **97.5 / 73.4 / 50.2 tok/s** single-stream decode (structured / code / prose medians, temperature 0), **2,244 to 2,362 tok/s** cold prefill across a full **393,216-token (384K)** window, a **2.81M-token hybrid HBM + host-RAM KV pool** (`406.7K` HBM + `2.40M` synchronized RAM offload, `2.11 s` / `163K tok/s` warm reload on a `344.7K` needle prompt), multimodal vision, and **10-GPU co-resident headroom** (`2.7 to 4.6 GiB` free/GPU).
- **6+2 (`TP2 x PP4`, `k31q` v1, 128K-256K context):** 2x RTX PRO 6000 Blackwell 96 GB + 6x unlocked 80 GB CMP 170HX serving **`k31q` v1** (`558.6 GiB`, `1.625 bpw` routed experts) at **105.0 / 77.9 / 55.8 tok/s** single-stream decode and a **1.09M to 1.35M-token** hybrid HBM + host-RAM KV pool.

This repository holds the engine patch (`sm_80` + `sm_120`), five standalone CUDA extension builders (`_k31_vq_C`, `_k31_dense_C`, `_k31_glue_C`, `_k31_p2p_C`, `_exl3_C`), per-stage checkpoint view, mixed-rate manifest, and VRAM planning tools, multi-node Docker launchers, and the 18-prompt benchmark runner behind the [cmp.wiki 8+2 recipe](https://cmp.wiki/wiki/Kimi_K3.1_Pro_on_8x_8_GB_plus_2x_RTX_PRO_6000_(vLLM_TP2_x_PP5)) and [cmp.wiki 6+2 recipe](https://cmp.wiki/wiki/Kimi_K3.1_Pro_on_6x_8_GB_plus_2x_RTX_PRO_6000_(vLLM_TP2_x_PP4)).

## Checkpoints and Hardware Prerequisites

| Resource | Location |
| --- | --- |
| Target checkpoint v2 (`691.26 GiB`, `k31q` v2 for `8+2`: `3 b5 + 71 b4 + 18 b3`, `2.043` routed / `2.170` all-in bpw + 6-bit EXL3 dense + BF16 vision) | [darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q-v2](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q-v2) |
| Target checkpoint v1 (`558.6 GiB`, `k31q` v1 for `6+2`: 1.625-bit `vq_d2_b3` VQ MoE + 6-bit EXL3 dense + BF16 vision) | [darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q) |
| Speculative drafter (`1.83 GiB`, 6-bit EXL3 conversion of `Inferact/Kimi-K3.1-Pro-DSpark`) | [darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6) |
| 80 GB unlock kit (`fb-geometry-80g.patch`, PCIe Gen4 boot tools, A100 conversion guide) | [darkmaniac7/cmp170hx-8gb-vfi-tools](https://github.com/darkmaniac7/cmp170hx-8gb-vfi-tools) |
| Detailed 8+2 hardware & serving notes | [Kimi K3.1 Pro on 8x 8 GB plus 2x RTX PRO 6000 (vLLM TP2 x PP5)](https://cmp.wiki/wiki/Kimi_K3.1_Pro_on_8x_8_GB_plus_2x_RTX_PRO_6000_(vLLM_TP2_x_PP5)) |
| Detailed 6+2 hardware & serving notes | [Kimi K3.1 Pro on 6x 8 GB plus 2x RTX PRO 6000 (vLLM TP2 x PP4)](https://cmp.wiki/wiki/Kimi_K3.1_Pro_on_6x_8_GB_plus_2x_RTX_PRO_6000_(vLLM_TP2_x_PP4)) |

Every GA100 tail card must be unlocked to 80 GB (10 active FBPs) and trained to PCIe Gen4 x16 (`16 GT/s`), paired on the same CPU socket and root complex (`PHB` or `NODE`, zero cross-socket `SYS` hops).

## Measured Speeds

### `8+2` (`TP2 x PP5`, `22,19,17,17,18`, `k31q` v2 `Q2.17`, `384K` Context, Co-Resident)

| Workload / Metric | Result |
| --- | --- |
| 1 stream, `T=0`, median: structured / code / prose | **97.5 / 73.4 / 50.2 tok/s** (overall median **72.0**, mean **72.7**) |
| 1 stream, `T=0`, pooled: structured / code / prose | **93.2 / 71.9 / 50.7 tok/s** (overall pooled **67.6**) |
| Step time & accepted tokens per step | **43.7 / 44.4 / 45.7 ms**; **4.25 / 3.27 / 2.33 tok/step** (**3.16** overall median, **3.24** mean) |
| Cold prefill (`VLLM_K31Q_DENSE_PREFILL=k31`, unique prompts): 61.4K / 191.9K / 383.8K | **2,333 / 2,362 / 2,244 tok/s** (`383.8K` full-window cold prefill in `171.0 s`) |
| 344.7K needle + host-RAM KV eviction and reload | Cold `344.7K` in `152.7 s` (`2,257 tok/s`, needle hit) -> evicted by `219.8K` unique prompt -> warm RAM-tier reload in **`2.11 s` (`163,335 tok/s` effective)**, needle hit, `0` NaN collapses |
| Hybrid KV pool (`KVGIB_LIST=3.88,3.62,3.10,3.10,5.80` + `KV_OFFLOAD_GIB_LIST=160,160,160,160,260`) | **`406,697`** HBM tokens (`1.03x` at `393,216`) + **`2,399,232`** synchronized RAM tokens (`781` aligned chunks across all 5 stages) = **`2.81M` total KV pool** |
| Co-resident VRAM headroom (`MF0=0.968`, `MFC=0.945`) | **`2.74 GiB` free** on stage 0 and **`3.61 to 4.61 GiB` free** on stages 1 to 4 after full `383.8K` prefill; all 10 GPUs co-mine on idle and yield cleanly on inference |
| Multimodal vision (`VISION=1`, `--limit-mm-per-prompt '{"image":8}'`) | 168 BF16 tensors (`+0.85 GiB` on stage 0 only, zero extra VRAM on stages 1 to 4) |

### `6+2` (`TP2 x PP4`, `28,22,22,21`, `k31q` v1 `1.625 bpw`, `128K-256K` Context)

| Workload / Metric | Result |
| --- | --- |
| 1 stream, `T=0`, median: structured / code / prose | **105.0 / 77.9 / 55.8 tok/s** (overall median 75.0, mean 78.1) |
| 1 stream, `T=0`, pooled: structured / code / prose | **96.9 / 78.2 / 54.7 tok/s** (overall pool 72.4) |
| Step time & accepted tokens per step | **39.4 / 40.8 / 42.8 ms**; **3.88 / 3.22 / 2.35 tok/step** (3.02 overall) |
| 1 stream without speculative decoding | 28.4 to 29.3 tok/s (34.2 to 35.2 ms/token); 2 streams: 55.7 tok/s; 4 streams: 87.6 tok/s |
| KV cache capacity | Dedicated: `399,384` HBM + `~952K` RAM (`~1.35M` total). Co-resident: `~135.5K` HBM + `~952K` RAM (`~1.09M` total) |

Full measurement notes, component gains, and KV/allocator/P2P traps: [docs/outcomes.md](docs/outcomes.md).

## Quickstart (`8+2` `k31q` v2 `384K`)

### 1. Build the engine tree and CUDA extensions

Both hosts run the pinned upstream image `vllm/vllm-openai:nightly-647a76866b4559a74e27d1c6b55fbffe85c07ce4` with a read-only mounted engine tree built from `vllm-project/vllm` at `ef687f6179b752c028767e610addbda67ed36d03` plus `engine/vllm-k31-sm80.patch`:

```bash
# Builds ./runtime/vllm-k31 and ./runtime/env (sm_80 + sm_120 fatbins by default;
# set ARCH_LIST="8.0" on a GA100-only deployment). No visible GPU is required at build time.
bash engine/build-engine.sh
```

Copy or rsync `./runtime/` to the second host so both hosts mount the identical engine tree and virtual environment.

### 2. Verify checkpoints and build per-stage symlink views

Download [darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q-v2](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q-v2) and [darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6) onto local NVMe on each host (at minimum, layers 0 to 21 + `embed.safetensors` + `vision.safetensors` on stage 0, and layers 22 to 92 + `embed.safetensors`, `head.safetensors`, and DSpark on the 8-GPU host), verify SHA-256 digests, and build stage views:

```bash
python3 tools/verify_weights.py /srv/models/Kimi-K3.1-Pro-abliterated-k31q-v2
python3 tools/verify_weights.py --dspark /srv/models/Kimi-K3.1-Pro-DSpark-EXL3-K6

# Stage 0 host (layers 0..21 + embed + vision):
python3 tools/k31q_views.py /srv/models/Kimi-K3.1-Pro-abliterated-k31q-v2 /srv/views 22,19,17,17,18 --tag k31v2-q225-c384k --stages 0

# 8-GPU host (stages 1..4 = layers 22..40, 41..57, 58..74, 75..92 + head + embed for DSpark):
python3 tools/k31q_views.py /srv/models/Kimi-K3.1-Pro-abliterated-k31q-v2 /srv/views 22,19,17,17,18 --tag k31v2-q225-c384k --stages 1,2,3,4
```

(For `6+2` `k31q` v1, use `28,22,22,21 --tag k31p28` and `multinode/layouts/tp2_pp4_2bw_6cmp.env` or `tp2_pp4_2bw_6cmp_coresident.env`.)

### 3. Configure hosts and launch

Copy `multinode/host.env.example` to `multinode/host.env` on both hosts, set your 100 GbE link IPs, network interfaces, paths, and socket-local / `PHB` GPU index pairs, test with `DRYRUN=1`, and launch:

```bash
cp multinode/host.env.example multinode/host.env
# edit multinode/host.env on both hosts
DRYRUN=1 bash multinode/up.sh multinode/layouts/tp2_pp5_2bw_8gpu_coresident.env
bash multinode/up.sh multinode/layouts/tp2_pp5_2bw_8gpu_coresident.env
```

### 4. Benchmark

```bash
KURL=http://127.0.0.1:8041 python3 tools/bench_multi.py
```

## Repository Layout

- [engine/](engine/): `vllm-k31-sm80.patch` against `vllm-project/vllm@ef687f6179`, `UPSTREAM_COMMIT`, `build-engine.sh`, and extension notes.
- [multinode/](multinode/): `host.env.example`, `node.sh`, `up.sh`, `down.sh`, `layouts/tp2_pp5_2bw_8gpu_coresident.env` (`8+2` `k31q` v2 `384K` production layout), `layouts/tp2_pp4_2bw_6cmp.env` (`6+2` dedicated layout), `layouts/tp2_pp4_2bw_6cmp_coresident.env` (`6+2` co-resident layout), and `layouts/tp4_pp2_8cmp.env` (8-card CMP template), plus two-host setup and operational traps.
- [tools/](tools/): `k31q_views.py` (per-stage view builder), `build_k31q_mix_manifest.py` (mixed `b5/b4/b3` manifest assembler), `k31_stage_plan.py` (VRAM capacity planner), `verify_weights.py` (manifest SHA-256 verifier), `bench_multi.py`, and `prompts_decode_multi.jsonl`.
- [docs/outcomes.md](docs/outcomes.md): measured speeds, per-component breakdown, 384K prefill + RAM KV offload numbers, and allocator/KV/P2P traps.

## Credits and Licenses

- Base model: [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) by Moonshot AI (Kimi K3.1-Pro License).
- Abliteration edit: [moeadham/Kimi-K3.1-Pro-abliterated](https://huggingface.co/moeadham/Kimi-K3.1-Pro-abliterated).
- Speculative drafter: [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) by Inferact and the Red Hat AI Speculators team.
- Engine foundations: [vllm-project/vllm](https://github.com/vllm-project/vllm) (Apache-2.0), [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) (`sm_80` platform, EXL3 integration, custom PCIe all-reduce), [cebeuq/glm53-cmp170hx-recipe](https://github.com/cebeuq/glm53-cmp170hx-recipe) (multi-stage PipeSpec pattern), and [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) (EXL3 lattice codebook format, MIT).
- Hardware unlock driver and boot tools: [amoghmunikote/cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) and [darkmaniac7/cmp170hx-8gb-vfi-tools](https://github.com/darkmaniac7/cmp170hx-8gb-vfi-tools).

Recipe launchers, tools, and documentation in this repository are licensed under the [MIT License](LICENSE). `engine/vllm-k31-sm80.patch` modifies Apache-2.0 vLLM code and is distributed under the [Apache License 2.0](LICENSE-APACHE) (preserving third-party notices under `plugins/sm80/licenses/`).
