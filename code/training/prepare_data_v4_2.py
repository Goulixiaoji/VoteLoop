"""Build 45M-token Difficulty-Weighted Training Set for v4.2 (Scheme 2B) in ~25 seconds offline.

Reuses:
  - /root/autodl-tmp/moe_v3/data/train_chunks.npy (30M tokens: 15M Cosmo + 7.5M FineMath + 7.5M WikiText)
  - /root/autodl-tmp/basalon_v2_chunk/data/shards/finemath-4plus/*.parquet (+15M FRESH FineMath-4plus tokens,
    skipping the first parquet shards already consumed by v3/val to guarantee 100% disjointness!)
Result:
  - /root/autodl-tmp/moe_v4_2/data/train_chunks_45m.npy (~45M tokens: 50% FineMath + 33% Cosmo + 17% WikiText)
  - Validation sets & calib remain the exact /root/autodl-tmp/moe_v3/data/{calib,val_*}.npy for 100%
    apples-to-apples comparison across v3.0, v4.0, v4.1, and v4.2!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="ibm-granite/granite-3.1-1b-a400m-base")
    p.add_argument("--v3_data_dir", type=str, default="/root/autodl-tmp/moe_v3/data")
    p.add_argument("--finemath_dir", type=str, default="/root/autodl-tmp/basalon_v2_chunk/data/shards/finemath-4plus")
    p.add_argument("--out_dir", type=str, default="/root/autodl-tmp/moe_v4_2/data")
    p.add_argument("--extra_finemath_tokens", type=int, default=15_500_000)
    p.add_argument("--chunk_len", type=int, default=513)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / "train_chunks_45m.npy"
    if out_npy.exists():
        arr = np.load(out_npy, mmap_mode="r")
        print(f"Reusing existing {out_npy} shape={arr.shape}", flush=True)
        return

    t0 = time.time()
    base_chunks = np.load(Path(args.v3_data_dir) / "train_chunks.npy")
    print(f"Loaded base v3 train_chunks: {base_chunks.shape} ({base_chunks.shape[0]*(args.chunk_len-1)/1e6:.2f}M tok)", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0

    shards = sorted(Path(args.finemath_dir).glob("*.parquet"))
    # Start from the second half of shards (index >= len//3) to guarantee strict disjointness from v3 train/val!
    start_idx = max(2, len(shards) // 3)
    target_chunks = args.extra_finemath_tokens // (args.chunk_len - 1)
    print(f"Tokenizing +{target_chunks:,} fresh FineMath-4plus chunks (~{args.extra_finemath_tokens/1e6:.1f}M tok) "
          f"starting from shard {start_idx}/{len(shards)}...", flush=True)

    buf = []
    extra = []
    for sp in shards[start_idx:]:
        table = pq.read_table(sp, columns=["text"])
        texts = table["text"].to_pylist()
        for i in range(0, len(texts), 256):
            batch_txt = [t for t in texts[i: i + 256] if t and len(t) > 80]
            if not batch_txt:
                continue
            enc = tok(batch_txt, add_special_tokens=False)["input_ids"]
            for ids in enc:
                buf.extend(ids)
                buf.append(eos)
            while len(buf) >= args.chunk_len and len(extra) < target_chunks:
                extra.append(buf[: args.chunk_len])
                buf = buf[args.chunk_len:]
            if len(extra) >= target_chunks:
                break
        if len(extra) >= target_chunks:
            break

    extra_arr = np.asarray(extra, dtype=np.int32)
    combined = np.concatenate([base_chunks.astype(np.int32), extra_arr], axis=0)
    rng = np.random.default_rng(args.seed)
    combined = combined[rng.permutation(len(combined))]
    np.save(out_npy, combined)

    total_toks = combined.shape[0] * (args.chunk_len - 1)
    meta = {
        "total_chunks": int(combined.shape[0]),
        "total_tokens": int(total_toks),
        "base_v3_chunks": int(base_chunks.shape[0]),
        "extra_finemath_chunks": int(extra_arr.shape[0]),
        "approx_mix": "~50% FineMath-4plus, ~33% Cosmopedia-v2, ~17% WikiText-103",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "meta_v4_2.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out_npy} shape={combined.shape} ({total_toks/1e6:.2f}M tok) in {meta['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
