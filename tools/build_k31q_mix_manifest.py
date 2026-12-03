#!/usr/bin/env python3
"""Assemble a mixed-rate (b5/b4/b3) k31q manifest, index, and layer symlink dir from the modular pool.

Usage:
  build_k31q_mix_manifest.py --profile q225_512k_intel --out-dir /srv/models/k31q-v2-q225-512k
  build_k31q_mix_manifest.py --profile q231_256k       --out-dir /srv/models/k31q-v2-q231-256k
"""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

MLA = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63,67,71,75,79,83,87,91,92}
PRIO = [39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,
        1,2,3,4,5,6,7,8,9,10,11,38,91,92]

# All profiles keep Stage 4 starting at layer 75 (<= 75) so all 5 DSpark tap layers stay local to Stage 4!
PROFILES = {
    # All co-mine profiles calibrated to co-resident pause ceilings (Load+KV <= 90.3 / 73.2 / 73.2 / 73.2 / 72.5 GiB,
    # keeping >= 2.55 GiB free with co-resident GPU workloads active).
    "q225_comine_384k":     {"part": [22,19,17,17,18], "kvtok": 406697, "comine": True,  "ceils": [88.4, 70.6, 69.8, 70.7, 69.6], "max_len": 393216},
    "q229_comine_256k":     {"part": [22,19,17,17,18], "kvtok": 288000, "comine": True,  "ceils": [90.3,73.2,73.2,73.2,72.5], "max_len": 262144},
    "q228_comine_256k_core":{"part": [23,19,16,17,18], "kvtok": 288000, "comine": True,  "ceils": [90.3,73.2,73.2,73.2,72.5], "max_len": 262144},
    "q231_comine_160k":     {"part": [23,19,16,17,18], "kvtok": 180000, "comine": True,  "ceils": [90.3,73.2,73.2,73.2,72.5], "max_len": 163840},
    "q222_comine_512k":     {"part": [22,19,17,17,18], "kvtok": 540000, "comine": True,  "ceils": [90.3,73.2,73.2,73.2,72.5], "max_len": 524288},
    # Dedicated (no co-mine) profiles if ever needed:
    "q231_ded_256k":        {"part": [22,19,17,17,18], "kvtok": 295000, "comine": False, "ceils": [91.5,75.0,75.0,75.0,74.2], "max_len": 262144},
    "q225_ded_512k":        {"part": [22,19,17,17,18], "kvtok": 550000, "comine": False, "ceils": [91.5,75.0,75.0,75.0,74.2], "max_len": 524288},
}

RATE_META = {
    3: {"codebook": "vq_d2_b3", "dim": 2, "index_bits": 3, "record_bytes": 86016,  "bpw_all_in": 1.625},
    4: {"codebook": "vq_d2_b4", "dim": 2, "index_bits": 4, "record_bytes": 114688, "bpw_all_in": 2.125},
    5: {"codebook": "vq_d2_b5", "dim": 2, "index_bits": 5, "record_bytes": 143360, "bpw_all_in": 2.625},
}

def row_mb(Ls, is_last):
    m_cnt = sum(1 for L in Ls if L in MLA); k_cnt = len(Ls) - m_cnt
    return 2.0753 * m_cnt + 0.3755 * k_cnt + (8.1783 if is_last else 0.0)

def kv_gib_stage(Ls, is_last, target_tok):
    return round(max(row_mb(Ls, is_last) / 27.63 * 4.45 * (target_tok / 300000.0), 0.5), 2)

def plan_bits(base_manifest, prof):
    G = 2**30
    d_step = 1849688136  # exact binary bytes per +1 bit across 896x3 experts (1.722656 GiB)
    base_bytes = {}
    for L in range(93):
        b = base_manifest["layers"][str(L)]["bytes"]
        if L == 0:
            base_bytes[0] = b
        else:
            cb = base_manifest["layers"][str(L)]["experts"]["w1"]["index_bits"]
            base_bytes[L] = b - (cb - 3) * d_step
    def lbytes(L, bits):
        return base_bytes[0] if L == 0 else base_bytes[L] + (bits - 3) * d_step

    part = prof["part"]
    ceils = prof["ceils"]
    bits = {L: 4 for L in range(1, 93)}
    a = 0
    for k, n in enumerate(part):
        Ls = list(range(a, a + n)); a += n
        kv = kv_gib_stage(Ls, k == len(part) - 1, prof["kvtok"])
        extra_load = 2.44 if k == 0 else (3.10 if k == len(part) - 1 else 0.0)
        budget = ceils[k] - kv - extra_load
        stage_low = [L for L in Ls if L >= 1 and L not in PRIO] + [L for L in reversed(PRIO) if L in Ls]
        while sum(lbytes(L, bits.get(L, 0)) for L in Ls) / 2 / G > budget:
            for L in stage_low:
                if bits[L] > 3:
                    bits[L] = 3
                    break
            else:
                raise RuntimeError(f"Stage {k} cannot fit within {budget:.2f} GiB")
        for L in PRIO:
            if L in Ls and bits[L] == 4:
                if (sum(lbytes(x, bits.get(x, 0)) for x in Ls) + d_step) / 2 / G <= budget:
                    bits[L] = 5
    return bits

def find_layer_file(L, bits, pool_dir, base_dir, mid_b3_dir, nas_base_dir):
    fname = f"layer-{L:03d}.safetensors"
    cands = []
    if L == 0:
        cands = [base_dir / fname, nas_base_dir / fname]
    elif bits == 5:
        cands = [pool_dir / "b5" / fname, pool_dir / "b5-tier2" / fname]
    elif bits == 4:
        if 39 <= L <= 70:
            cands = [base_dir / fname, nas_base_dir / fname, pool_dir / "b4" / fname]
        else:
            cands = [pool_dir / "b4" / fname]
    elif bits == 3:
        if 39 <= L <= 70:
            cands = [mid_b3_dir / fname, base_dir / fname, nas_base_dir / fname]
        else:
            cands = [base_dir / fname, nas_base_dir / fname]
    for c in cands:
        if c.is_file():
            return c
    return None

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=sorted(PROFILES))
    ap.add_argument("--pool-dir", default="/srv/models/k31q-v2-pool")
    ap.add_argument("--base-dir", default="/srv/models/k31q-v1-base")
    ap.add_argument("--mid-b3-dir", default="/srv/models/k31q-v1-mid-b3")
    ap.add_argument("--nas-base-dir", default="/srv/models/k31q-v1-base-alt")
    ap.add_argument("--out-dir", default=None, help="Write manifest, index, and symlinks here (omit for dry plan)")
    ap.add_argument("--skip-sha256", action="store_true", help="Reuse cached sha256 or omit recomputing on network storage")
    ap.add_argument("--manifest-only", action="store_true", help="Write only k31q_manifest.json and model.safetensors.index.json without creating layer symlinks")
    args = ap.parse_args()

    prof = PROFILES[args.profile]
    base_dir = Path(args.base_dir)
    pool_dir = Path(args.pool_dir)
    mid_b3_dir = Path(args.mid_b3_dir)
    nas_base_dir = Path(args.nas_base_dir)
    man = json.load(open(base_dir / "k31q_manifest.json"))
    idx = json.load(open(base_dir / "model.safetensors.index.json"))
    bits = plan_bits(man, prof)

    n5 = sum(1 for v in bits.values() if v == 5)
    n4 = sum(1 for v in bits.values() if v == 4)
    n3 = sum(1 for v in bits.values() if v == 3)
    bpw_r = sum({3:1.625, 4:2.125, 5:2.625}[v] for v in bits.values()) / 92.0
    bpw_all = bpw_r * 0.968 + 6.0 * 0.032
    print(f"PROFILE={args.profile} PART={prof['part']} MAX_LEN={prof['max_len']} routed={bpw_r:.3f} all_in={bpw_all:.3f} (b5={n5}, b4={n4}, b3={n3})")

    missing = []
    sources = {}
    for L in range(93):
        b = 0 if L == 0 else bits[L]
        src = find_layer_file(L, b, pool_dir, base_dir, mid_b3_dir, nas_base_dir)
        orig_b = 0 if L == 0 else man["layers"][str(L)]["experts"]["w1"]["index_bits"]
        if src is None:
            if args.manifest_only and b == orig_b:
                sources[L] = (b, None)  # keep base manifest bytes/sha256 unchanged (hosted on the tail node)
            else:
                missing.append((L, b))
        else:
            sources[L] = (b, src)
    print(f"Resolved {len(sources)}/93 layers; missing={len(missing)} {missing[:8]}")
    if not args.out_dir:
        return
    if missing:
        raise SystemExit(f"ABORT: {len(missing)} layers missing from pool/base: {missing[:10]}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    new_man = json.loads(json.dumps(man))
    new_man["profile"] = args.profile
    total_size = sum(v["bytes"] for v in new_man["other"].values())
    for L in range(93):
        b, src = sources[L]
        fname = f"layer-{L:03d}.safetensors"
        dst = out / fname
        rec = new_man["layers"][str(L)]
        if src is None:
            sz = rec["bytes"]
            total_size += sz
        else:
            if not args.manifest_only:
                if dst.is_symlink() or dst.exists(): dst.unlink()
                dst.symlink_to(src)
            sz = src.stat().st_size
            total_size += sz
            old_sz = rec["bytes"]
            rec["bytes"] = sz
            if sz != old_sz or not rec.get("sha256"):
                rec["sha256"] = [sha256_file(src)] if not args.skip_sha256 else ["unverified"]
        if L >= 1:
            rm = RATE_META[b]
            for proj in ("w1", "w3", "w2"):
                rec["experts"][proj].update(rm)

    for e in ([] if args.manifest_only else os.listdir(base_dir)):
        if e.startswith("layer-") or e in ("k31q_manifest.json", "model.safetensors.index.json", "DONE"):
            continue
        p = base_dir / e
        if p.is_file() or p.is_symlink():
            dst = out / e
            if dst.is_symlink() or dst.exists(): dst.unlink()
            dst.symlink_to(p)

    idx["metadata"] = dict(idx.get("metadata", {}))
    idx["metadata"]["total_size"] = total_size
    json.dump(new_man, open(out / "k31q_manifest.json", "w"), indent=2)
    json.dump(idx, open(out / "model.safetensors.index.json", "w"), indent=2)
    (out / "DONE").write_text(f"verified profile={args.profile} layers=93 total_bytes={total_size}\n")
    print(f"WROTE {out} (total_size={total_size / 2**30:.2f} GiB)")

if __name__ == "__main__":
    main()
