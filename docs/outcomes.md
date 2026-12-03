# Measured Outcomes and Design Notes

All single-stream decode figures below were measured against the OpenAI-compatible HTTP endpoint on stage 0 using `tools/bench_multi.py` with `tools/prompts_decode_multi.jsonl` (18 deterministic prompts, `temperature=0`, `max_tokens=512`: 6 structured JSON/YAML/SQL, 6 code generation, and 6 analytical prose).

## `8+2` Production Configuration (`tp2_pp5_2bw_8gpu_coresident.env`, `k31q` v2, 384K Context)

Measured on 2026-12-03 across two RTX PRO 6000 Blackwell 96 GB GPUs at 400 W on stage 0 (over 100 GbE RoCE) and eight 80 GB GA100 PCIe Gen4 x16 GPUs (6x unlocked 80 GB CMP 170HX + 2x converted 80 GB A100 PCIe) at 300 W across stages 1 to 4 (`TP2 x PP5`, partition `22, 19, 17, 17, 18`), serving [darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q-v2](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q-v2) (`691.26 GiB`: `3 b5 + 71 b4 + 18 b3`, `2.043` routed / `2.170` all-in bpw) with 10-GPU co-resident headroom enabled.

| Bucket | Median tok/s | Pooled tok/s | Mean tok/s | Median step (ms) | Accepted tok/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured (`n=6`) | 97.46 | 93.16 | 94.71 | 43.66 | 4.25 |
| Code (`n=6`) | 73.35 | 71.90 | 72.68 | 44.43 | 3.27 |
| Prose (`n=6`) | 50.17 | 50.69 | 50.84 | 45.73 | 2.33 |
| **All (`n=18`)** | **72.02** | **67.61** | **72.74** | **44.51** | **3.16** (mean **3.24**) |

Key `8+2` (`k31q` v2) outcomes:
- **Higher-bit `k31q` v2 alignment with DSpark:** Upgrading 74 of 92 MoE layers from `vq_d2_b3` (1.625 bpw) to `vq_d2_b4` (2.125 bpw, ~9.70 dB VQ SQNR) and `vq_d2_b5` (2.625 bpw, ~12.92 dB VQ SQNR) raises single-stream accepted tokens per step from `3.88` -> **`4.25`** on structured outputs, `3.22` -> **`3.27`** on code, and `3.02` -> **`3.16`** overall median (`3.24` mean).
- **3.2x faster cold prefill across full 384K (`VLLM_K31Q_DENSE_PREFILL=k31`):** Replacing scalar dense EXL3 prefill with row-scaled FP16 input + lossless FP16 trellis dequant + cuBLAS FP16->FP32 Tensor Core GEMM (`n_chunk=4096`, `max_rel=1.93e-4`, `cos>=0.9999999`) lifts unique-prompt cold prefill from `~740 tok/s` to **`2,333 tok/s`** at `61.4K` tokens (`26.33 s`), **`2,362 tok/s`** at `191.9K` tokens (`81.24 s`), and **`2,244 tok/s`** across the full **`383,814`-token** context window (`171.02 s`).
- **344.7K needle + host-RAM KV eviction and reload (2.81M total KV pool):**
  - Per-stage HBM budgets (`KVGIB_LIST=3.88,3.62,3.10,3.10,5.80`) allocate **`406,697` HBM KV tokens** (`1.03x` at `393,216`).
  - Per-stage host-RAM budgets (`KV_OFFLOAD_GIB_LIST=160,160,160,160,260`) align every worker stage to `>= 781` CPU chunks (`781, 870, 937, 937, 886`), giving **`2,399,232` synchronized host-RAM KV tokens** (`2.81M` combined pool) with zero slot mismatch.
  - A `344,663`-token needle prompt prefilled cold in `152.71 s` (`2,257 tok/s`, needle retrieved), was evicted out of the `406.7K` HBM cache by a unique `219,829`-token prompt (`95.20 s`, `2,309 tok/s`), and then reloaded from the host-RAM tier (`344,064` cached tokens, `99.8%` hit) in **`2.11 s` (`163,335 tok/s` effective)** with exact needle retrieval and zero NaN collapses.
- **10-GPU co-resident headroom:** Post-capture PyTorch allocator caps (`VLLM_CUDA_MEMORY_FRACTION_STAGE0=0.968`, `VLLM_CUDA_MEMORY_FRACTION_CMP=0.945`) hold **`2.74 GiB` free** on both Blackwells and **`3.61 to 4.61 GiB` free** on all eight 80 GB GPUs even after a full `383.8K` cold prefill. Pause-based (`SIGSTOP`/`SIGCONT`) co-resident GPU workloads stay resident on all 10 GPUs, yield on inference, and resume cleanly on idle with zero GPU Xids.
- **Multimodal vision (`VISION=1`):** Loads all 168 BF16 tensors (`vision.safetensors`, `+0.85 GiB` on stage 0 only, zero extra VRAM on stages 1 to 4) and verified end to end on streaming image + text prompts.

## `6+2` Production Configuration (`tp2_pp4_2bw_6cmp.env`, `k31q` v1, 128K-256K Context)

Measured on 2026-11-25 to 2026-11-27 (`TP2 x PP4`, partition `28, 22, 22, 21`: two RTX PRO 6000 Blackwell 96 GB GPUs at 400 W on stage 0 and six 80 GB CMP 170HX cards at PCIe Gen4 x16 and 250 to 300 W across stages 1 to 3), serving [darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-abliterated-k31q) (`558.6 GiB`, `1.625 bpw` routed experts).

| Bucket | Median tok/s | Pooled tok/s | Mean tok/s | Median step (ms) | Accepted tok/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured (`n=6`) | 105.03 | 96.87 | 100.28 | 39.42 | 3.88 |
| Code (`n=6`) | 77.93 | 78.18 | 79.17 | 40.82 | 3.22 |
| Prose (`n=6`) | 55.75 | 54.65 | 54.69 | 42.75 | 2.35 |
| **All (`n=18`)** | **75.02** | **72.44** | **78.05** | **40.95** | **3.02** |

Additional `6+2` baselines on the same hardware:
- **Without speculative decoding (`SPEC=none`, `T=0`):** 28.4 to 29.3 tok/s single stream (34.2 to 35.2 ms/token); 55.7 tok/s aggregate at 2 concurrent streams; 87.6 tok/s aggregate at 4 concurrent streams (21.9 to 22.9 tok/s per stream).
- **KV pool (dedicated vs co-resident + 64 GiB host-RAM offload):**
  - **Dedicated (`tp2_pp4_2bw_6cmp.env`):** 399,384 GPU HBM tokens (`KVGIB_LIST=7.90,7.20,7.20,7.60`, 3.05x at 128K; up to 262,144 single-stream) plus ~952K warm prefix tokens in host RAM (`~1.35M` total KV pool).
  - **Co-resident (`tp2_pp4_2bw_6cmp_coresident.env`):** ~135.5K GPU HBM tokens (`KVGIB_LIST=2.60,2.70,2.60,2.75`) plus ~952K warm prefix tokens in host RAM (`~1.09M` total KV pool), holding 3.9 to 5.5 GiB free per GPU across 90K+ prefills (`0.955` / `0.925` post-capture caps).
- **Host-RAM KV offload DMA (`DDR4-3200` RDIMMs):** Async `GPU_to_CPU` DMA measured **18.1 GB/s** (`1.68 GB` in `92.7 ms`, `<1 s` paging overhead).
- **Non-speculative `fp8_ds_mla` KV support:** `engine/vllm-k31-sm80.patch` includes a 528-byte NoPE / 656-byte RoPE `fp8_ds_mla` reader in `TritonMLASparseBackend` for `SPEC=none` deployments. Keep `KV_DTYPE=bfloat16` (`block_size=3072`) whenever `SPEC=dspark` is active.

## What Each Component Contributes

1. **Mixed-rate `k31q` VQ MoE + 6-bit EXL3 dense quantization (`_k31_vq_C`, `_k31_dense_C`, `_exl3_C`):**
   - Compresses the 896 routed experts (`top_k=16`, `I=3072`) in all 92 MoE layers with per-layer 2D vector quantization (`vq_d2_b3` at `1.625 bpw`, `vq_d2_b4` at `2.125 bpw` / ~9.70 dB SQNR, `vq_d2_b5` at `2.625 bpw` / ~12.92 dB SQNR) while keeping every dense projection (69 KDA + 24 gated MLA attention projections, shared experts, routed-expert shared up/down projections, layer 0's dense MLP, and the LM head) in 6-bit EXL3 (`mul1` lattice, ~35.2 dB SQNR).
   - `_k31_vq_C` includes reduced-load `vq_d2_b5` prefill (`-28.6%` index loads) and a `SPLIT_K=2` 64-register `b5` M=1 decode path.
   - `_k31_dense_C` adds row-scaled FP16 + lossless FP16 trellis dequant + cuBLAS FP16->FP32 Tensor Core prefill (`VLLM_K31Q_DENSE_PREFILL=k31`), accelerating dense prefill 8.3 to 9.1x and tripling end-to-end cold prefill throughput across 61K to 384K prompts.
2. **6-bit EXL3 DSpark drafter with cross-stage taps, 32+64 Markov shortlist, suffix hybrid, and adaptive `k`:**
   - Quantizing `Inferact/Kimi-K3.1-Pro-DSpark` (2.5B, 5 sliding-window GQA layers) to 6-bit EXL3 cuts its last-stage footprint from 2.71 GiB to 1.11 GiB per TP2 rank (`VLLM_DSPARK_EXL3_K6=1`).
   - All five DSpark tap layers (`[76, 80, 84, 88, 92]`) stay local to the last pipeline stage (layer 75+ on `PP=5`, layer 72+ on `PP=4`), avoiding extra cross-stage tap traffic.
   - Restricting DSpark's rank-512 Markov head inside CUDA graphs to a 32-base + 64-successor shortlist (`VLLM_DSPARK_MARKOV_SHORTLIST=32`), paired with online suffix matching (`VLLM_DSPARK_SUFFIX_HYBRID=1`, `min_match_len=5`) and adaptive depth (`tiers: [1,2,3,4,5,7,9]`), lifts decode from ~29 tok/s to 97.5 / 73.4 / 50.2 tok/s on `8+2` `k31q` v2 (and 105.0 / 77.9 / 55.8 tok/s on `6+2` `k31q` v1).
3. **Dynamic confidence-gated PipeSpec with KDA bank-flip commit:**
   - Starts stage 0's next speculative chunk before the tail finishes verifying the active chunk whenever DSpark confidence across positions 3 to 5 clears `0.28` (`VLLM_K31_PIPESPEC=1`, `VLLM_K31_PIPESPEC_DYNAMIC=1`, `VLLM_K31_PIPESPEC_CKS=3,4,5`, `VLLM_K31_PIPESPEC_MIN_CONF=0.28`).
   - Commits verified KDA recurrent states via in-place slot permutation (`VLLM_K31_PIPESPEC_BANK_FLIP=1`) instead of copying 3 MiB state blocks per KDA layer.
4. **FP32 target LM head with BF16 drafter isolation and direct shard argmax:**
   - Decoding the target's 6-bit EXL3 `7168 -> 163840` LM head in FP32 (`VLLM_K31_FP32_HEAD=1`) while keeping DSpark's shared LM head in BF16 eliminates greedy BF16 tie-flipping during verification and pairs with `VLLM_SM80_TARGET_SHARD_ARGMAX_DIRECT=1` for zero-sync per-shard argmax.
5. **Cross-stage host-RAM KV offload alignment + KDA prefix retention + post-capture allocator caps:**
   - `OffloadingConnector` chunk counts are aligned across all pipeline stages with slot bounds checks and clean preemption/PipeSpec connector ordering, preventing out-of-range block reloads when asymmetric final stages hold DSpark GQA layers (`KV_OFFLOAD_GIB_LIST=160,160,160,160,260`).
   - `--prefix-cache-retention-interval 6144` caps KDA recurrent state retention overhead on long contexts while preserving full 384K prefix cache hits.
   - Post-capture `set_per_process_memory_fraction` bounds PyTorch's caching allocator across 384K prefills without interfering with CUDA graph stream capture.

## Configuration Safeguards (Keep Set)

- **Keep `VLLM_DSPARK_PER_K_WIDTH=0`** with `VLLM_K31_PIPESPEC_DYNAMIC=1` so draft positions 5 to 10 retain confidence for PipeSpec lookahead.
- **Keep `VLLM_K31_GLUE_KDA_SPEC=1` and `VLLM_K31_GLUE_KDA_RECORDS=0`** under full CUDA graphs and `BANK_FLIP=1`.
- **Keep `VLLM_K31Q_MOE_MAX_TOPK=0`** (full top-16 routed experts active).
- **Keep `MAX_BATCHED_TOKENS <= 3072`** whenever `--prefix-cache-retention-interval` is enabled.
