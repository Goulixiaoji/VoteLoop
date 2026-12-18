"""Prepare strictly disjoint multi-domain calibration, training, and 3-domain validation
sets tokenized with Granite-3.1-1B-A400M tokenizer.

Train mix (default 30M tokens):
  50% Cosmopedia-v2  (train-00000-of-00104.parquet)
  25% FineMath-4plus (train-00000-of-00064.parquet)
  25% WikiText-103   (train split, cleaned of raw '= =' heading-only lines)

Calibration (256 x 512 = 131,072 tokens):
  Balanced 1/3 each from disjoint chunks of Cosmopedia, FineMath, WikiText-train.

Validation (3 strictly disjoint held-out sets, 64 x 512 = 32,768 tokens each):
  val_cosmo.npy    -> Cosmopedia train-00002-of-00104.parquet (separate shard!)
  val_finemath.npy -> FineMath   train-00003-of-00064.parquet (separate shard!)
  val_wikitext.npy -> Official WikiText-103 validation split (raw unmodified!)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from datasets import load_dataset
from transformers import AutoTokenizer


HEADING_RE = re.compile(r"^\s*=+.*=+\s*$")


def clean_wikitext_line(s: str) -> str:
    s = s.strip()
    if not s or HEADING_RE.match(s):
        return ""
    # Replace wikitext spaced punctuation artifacts slightly while keeping natural text
    s = s.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
    return s


def iter_parquet_texts(parquet_path: str, text_col: str = "text", start_rg: int = 0):
    pf = pq.ParquetFile(parquet_path)
    for rg in range(start_rg, pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=[text_col])
        for val in tbl[text_col].to_pylist():
            if val and len(val) > 80:
                yield val


def collect_tokens(tokenizer, text_iter, target_tokens: int, eos_id: int, label: str) -> np.ndarray:
    buf = []
    total = 0
    batch = []
    t0 = time.time()
    for txt in text_iter:
        batch.append(txt)
        if len(batch) >= 256:
            enc = tokenizer(batch, add_special_tokens=False)["input_ids"]
            for ids in enc:
                if not ids:
                    continue
                buf.extend(ids)
                buf.append(eos_id)
                total += len(ids) + 1
                if total >= target_tokens:
                    arr = np.asarray(buf[:target_tokens], dtype=np.int32)
                    print(f"  [{label}] collected {len(arr):,} tokens in {time.time()-t0:.1f}s", flush=True)
                    return arr
            batch.clear()
    if batch:
        enc = tokenizer(batch, add_special_tokens=False)["input_ids"]
        for ids in enc:
            if not ids:
                continue
            buf.extend(ids)
            buf.append(eos_id)
            total += len(ids) + 1
            if total >= target_tokens:
                break
    arr = np.asarray(buf[:target_tokens], dtype=np.int32)
    print(f"  [{label}] collected {len(arr):,} tokens in {time.time()-t0:.1f}s (target {target_tokens:,})", flush=True)
    return arr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="ibm-granite/granite-3.1-1b-a400m-base")
    p.add_argument("--out_dir", type=str, default="/root/autodl-tmp/moe_v3/data")
    p.add_argument("--cosmo_train", type=str,
                   default="/root/autodl-tmp/basalon_v2_chunk/data/shards/cosmopedia-v2/train-00000-of-00104.parquet")
    p.add_argument("--cosmo_val", type=str,
                   default="/root/autodl-tmp/basalon_v2_chunk/data/shards/cosmopedia-v2/train-00002-of-00104.parquet")
    p.add_argument("--finemath_train", type=str,
                   default="/root/autodl-tmp/basalon_v2_chunk/data/shards/finemath-4plus/train-00000-of-00064.parquet")
    p.add_argument("--finemath_val", type=str,
                   default="/root/autodl-tmp/basalon_v2_chunk/data/shards/finemath-4plus/train-00003-of-00064.parquet")
    p.add_argument("--train_tokens", type=int, default=30_000_000)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--calib_seqs", type=int, default=256)
    p.add_argument("--val_seqs", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    chunk_len = args.seq_len + 1

    print("Loading Salesforce/wikitext (wikitext-103-v1)...", flush=True)
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="train")
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="validation")

    def wt_train_iter():
        para = []
        for row in wt_train:
            line = clean_wikitext_line(row["text"])
            if line:
                para.append(line)
                if len(para) >= 6:
                    yield "\n".join(para)
                    para.clear()
        if para:
            yield "\n".join(para)

    def wt_val_raw_iter():
        # Raw unmodified WikiText-103 validation text (standard benchmark comparability)
        buf = []
        for row in wt_val:
            t = row["text"]
            if t and t.strip():
                buf.append(t)
                if len(buf) >= 20:
                    yield "".join(buf)
                    buf.clear()
        if buf:
            yield "".join(buf)

    val_tokens = args.val_seqs * chunk_len
    calib_per_dom = ((args.calib_seqs // 3) + 2) * args.seq_len

    # Target train tokens per domain (50% cosmo, 25% finemath, 25% wikitext) + calib reserve
    n_cosmo_need = int(args.train_tokens * 0.50) + calib_per_dom + chunk_len * 4
    n_math_need = int(args.train_tokens * 0.25) + calib_per_dom + chunk_len * 4
    n_wt_need = int(args.train_tokens * 0.25) + calib_per_dom + chunk_len * 4

    print("Tokenizing training & calibration domains...", flush=True)
    cosmo_all = collect_tokens(tok, iter_parquet_texts(args.cosmo_train), n_cosmo_need, eos_id, "cosmo_train")
    math_all = collect_tokens(tok, iter_parquet_texts(args.finemath_train), n_math_need, eos_id, "finemath_train")
    wt_all = collect_tokens(tok, wt_train_iter(), n_wt_need, eos_id, "wikitext_train")

    # Split head into calibration (strictly disjoint from train!)
    c_per = args.calib_seqs // 3
    c_rem = args.calib_seqs - 3 * c_per
    c1 = cosmo_all[: (c_per + c_rem) * args.seq_len].reshape(-1, args.seq_len)
    c2 = math_all[: c_per * args.seq_len].reshape(-1, args.seq_len)
    c3 = wt_all[: c_per * args.seq_len].reshape(-1, args.seq_len)
    calib = np.concatenate([c1, c2, c3], axis=0)
    rng = np.random.default_rng(args.seed)
    calib = calib[rng.permutation(len(calib))]
    np.save(out_dir / "calib.npy", calib)

    # Remaining tokens -> pack into exact chunk_len (=513) sequences & shuffle across domains
    t1 = cosmo_all[(c_per + c_rem) * args.seq_len:]
    t2 = math_all[c_per * args.seq_len:]
    t3 = wt_all[c_per * args.seq_len:]

    def to_chunks(arr, max_chunks):
        n = min(len(arr) // chunk_len, max_chunks)
        return arr[: n * chunk_len].reshape(n, chunk_len)

    total_chunks = args.train_tokens // args.seq_len
    ch1 = to_chunks(t1, int(total_chunks * 0.50))
    ch2 = to_chunks(t2, int(total_chunks * 0.25))
    ch3 = to_chunks(t3, total_chunks - len(ch1) - len(ch2))
    train_chunks = np.concatenate([ch1, ch2, ch3], axis=0)
    train_chunks = train_chunks[rng.permutation(len(train_chunks))]
    np.save(out_dir / "train_chunks.npy", train_chunks)

    print("Tokenizing strictly disjoint held-out validation sets...", flush=True)
    v_cosmo = collect_tokens(tok, iter_parquet_texts(args.cosmo_val), val_tokens, eos_id, "val_cosmo")
    v_math = collect_tokens(tok, iter_parquet_texts(args.finemath_val), val_tokens, eos_id, "val_finemath")
    v_wt = collect_tokens(tok, wt_val_raw_iter(), val_tokens, eos_id, "val_wikitext")

    np.save(out_dir / "val_cosmo.npy", v_cosmo[: args.val_seqs * chunk_len].reshape(args.val_seqs, chunk_len))
    np.save(out_dir / "val_finemath.npy", v_math[: args.val_seqs * chunk_len].reshape(args.val_seqs, chunk_len))
    np.save(out_dir / "val_wikitext.npy", v_wt[: args.val_seqs * chunk_len].reshape(args.val_seqs, chunk_len))

    meta = {
        "model_id": args.model_id,
        "seq_len": args.seq_len,
        "chunk_len": chunk_len,
        "calib_shape": list(calib.shape),
        "train_chunks_shape": list(train_chunks.shape),
        "train_tokens": int(train_chunks.shape[0] * args.seq_len),
        "train_mix_chunks": {"cosmo": len(ch1), "finemath": len(ch2), "wikitext": len(ch3)},
        "val_seqs": args.val_seqs,
        "val_tokens_each": int(args.val_seqs * args.seq_len),
        "seed": args.seed,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("DONE prepare_data_v3:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
