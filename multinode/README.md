# Multi-Node Setup and Operational Traps

`multinode/` starts and stops the multi-node vLLM multiprocess layout across one or two hosts using plain `docker run` invocations (one container per pipeline stage).

## Files

- `host.env.example`: copy to `multinode/host.env` on every host and fill in your runtime/weights/views paths, 100 GbE link IPs and NIC interface names, NVMe read-cap block device, and per-stage GPU indices.
- `layouts/tp2_pp5_2bw_8gpu_coresident.env`: `8+2` `k31q` v2 (`Q2.17`, `3 b5 + 71 b4 + 18 b3`) production layout (`TP2 x PP5`, `PART=22,19,17,17,18`, `MAX_LEN=393216`, `MAX_BATCHED_TOKENS=1536`, `KVGIB_LIST=3.88,3.62,3.10,3.10,5.80` -> `406,697` HBM KV tokens, `KV_OFFLOAD_GIB_LIST=160,160,160,160,260` -> `2,399,232` synchronized host-RAM KV tokens = `2.81M` total pool, `PREFIX_RETENTION_INTERVAL=6144`, `VLLM_K31Q_DENSE_PREFILL=k31`, `MF0=0.968` / `MFC=0.945`, keeping `2.74 to 4.61 GiB` free/GPU across `383.8K` prefills).
- `layouts/tp2_pp4_2bw_6cmp.env`: `6+2` `k31q` v1 dedicated layout (`TP2 x PP4`, `PART=28,22,22,21`, `KVGIB_LIST=7.90,7.20,7.20,7.60`, `399,384` GPU HBM KV tokens + 64 GiB host-RAM offload).
- `layouts/tp2_pp4_2bw_6cmp_coresident.env`: `6+2` `k31q` v1 co-resident layout (`PART=28,22,22,21`, `KVGIB_LIST=2.60,2.70,2.60,2.75`, `~135.5K` HBM + 64 GiB RAM offload = `~1.09M` total KV pool).
- `layouts/tp4_pp2_8cmp.env`: template for an eight-card 80 GB CMP 170HX chassis (`TP4 x PP2`, `PART=47,46`).
- `node.sh`: launches a single pipeline rank (`DRYRUN=1` prints the exact `docker run` command and verifies mounts, view manifest, image, and GPU count without starting a container). Supports per-rank `KV_OFFLOAD_GIB_LIST`, `PREFIX_RETENTION_INTERVAL`, `VISION=1`, and optional per-rank `EXTRA_DOCKER_ENV_R<r>`.
- `up.sh` / `down.sh`: launches or stops all ranks from the leader host and waits for `/health` HTTP 200.

## Critical Operational Traps

1. **Per-stage host-RAM KV offload sizing (`KV_OFFLOAD_GIB_LIST`) prevents long-context slot mismatch:**
   The final pipeline stage holds DSpark's 5 BF16 GQA layers alongside its target KDA/MLA layers, giving it a much larger per-chunk host-RAM footprint (`31.48 MB` vs `18.33 to 21.98 MB` on stages 0 to 3 in `22,19,17,17,18`). Giving every stage the same scalar `--kv-offloading-size` leaves the last stage with fewer CPU offload slots than the scheduler expects, which can corrupt reloaded KV blocks past 128K. Use `KV_OFFLOAD_GIB_LIST=160,160,160,160,260` (and keep the engine's cross-worker chunk alignment patch) so `scheduler_chunks <= min_worker_slots` (`781 <= 781`) across all five stages.
2. **Keep `MAX_BATCHED_TOKENS <= 3072` when `PREFIX_RETENTION_INTERVAL` is enabled:**
   `--prefix-cache-retention-interval 6144` requires chunked prefill batches of `3072` tokens or fewer (`1536` in `tp2_pp5_2bw_8gpu_coresident.env`). `node.sh` refuses to start if `MAX_BATCHED_TOKENS > 3072` with prefix retention enabled.
3. **Cap consumer NVMe reads (`NVME_READ_CAP` in `host.env`, e.g. `/dev/nvme0n1:450mb`):**
   Uncapped multi-process weight loads across 558 to 691 GiB of `.safetensors` files can overheat a consumer NVMe drive past 80 C and drop it off the PCIe bus. Always keep local verified copies rather than serving shards over NFS.
4. **Socket-local / PHB TP2 pairing, PCIe Gen4 x16, and mixed CMP (`0x20c2`) + converted A100 (`0x20b5`) P2P:**
   Before launching, confirm every 80 GB card reports `81920 MiB` in `nvidia-smi` and `Speed 16GT/s, Width x16` in `lspci -vv`, and pair cards on the same CPU socket (`PHB` or `NODE`, zero cross-socket `SYS` hops). On mixed hosts where `cmpunlocker` enables BAR1 `TRAP31_PLM` P2P on CMP `0x20c2` cards but not on converted A100 `0x20b5` cards, test real byte movement (not just `can_device_access_peer`). If the `0x20b5` pair returns zeros on P2P writes, pair the two `0x20b5` cards together in one stage, set `NCCL_P2P_DISABLE=1` on the 8-GPU host stages (keeps 100 GbE RoCE between hosts and `CustomAllreduce` on CMP stages), and use a dedicated `VLLM_CACHE_ROOT` on the `0x20b5` stage with `gpu_p2p_access_cache_for_0,1.json` set to `false` so all ranks pass the startup barrier cleanly while that stage uses fast host SHM.
5. **Host-RAM KV offload and `PYTORCH_CUDA_ALLOC_CONF`:**
   vLLM's `OffloadingConnector` rejects `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Use `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8` and verify host RAM + `/dev/shm` headroom under `--ipc host`.
6. **Post-capture PyTorch allocator caps (`VLLM_CUDA_MEMORY_FRACTION_STAGE0` / `VLLM_CUDA_MEMORY_FRACTION_CMP`):**
   Under `--kv-cache-memory-bytes`, upstream vLLM skips `torch.cuda.set_per_process_memory_fraction`, leaving `garbage_collection_threshold:0.8` inactive so PyTorch's caching allocator expands during long prefills. `engine/vllm-k31-sm80.patch` applies `torch.cuda.empty_cache()` + `set_per_process_memory_fraction` right after CUDA graph capture completes (`0.968` / `0.945` on `8+2`, `0.955` / `0.925` on `6+2` co-resident), holding 2.7 to 5.5 GiB free per GPU across full-context prefills with zero stream-capture errors.
7. **Keep `KV_DTYPE=bfloat16` when `SPEC=dspark` is active:**
   `engine/vllm-k31-sm80.patch` supports 528-byte NoPE `fp8_ds_mla` KV for `SPEC=none`, but when DSpark is enabled its 5 BF16 GQA layers share vLLM's unified `BLHNC` block pool on the final stage, where `fp8_ds_mla` raises `block_size` from `3,072` to `4,608` tokens and shrinks net final-stage block count.
8. **Keep `VLLM_DSPARK_PER_K_WIDTH=0` when `VLLM_K31_PIPESPEC_DYNAMIC=1` is enabled**, and keep `VLLM_K31_GLUE_KDA_SPEC=1` with `VLLM_K31_GLUE_KDA_RECORDS=0` under full CUDA graphs and `BANK_FLIP=1`.
9. **Vision weights live on stage 0 (`VISION=1`)**, and keep `--reasoning-parser kimi_k3 --enable-auto-tool-choice --tool-call-parser kimi_k3` enabled.
