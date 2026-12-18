#!/usr/bin/env python3
"""Paired dynamic-vs-fixed-K CE comparison for v4.2 mechanism study.

For each seed/domain, evaluate the same validation sequences with:
  - dynamic softmin stopping
  - fixed K=8
  - fixed K=9
and report per-sequence CE differences with a sequence-cluster bootstrap CI.
No training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from model_v4_2_dualpool import build_v4_2_dualpool_student

MODEL_DEFAULT = (
    "/root/autodl-tmp/hf_cache/hub/models--ibm-granite--granite-3.1-1b-a400m-base/"
    "snapshots/408b6e90baab8cf24f4aa9f8e19703ffa0a53b29"
)
SURGERY_DEFAULT = "/root/autodl-tmp/moe_v4_2/surgeries/surgery_dualpool_raw.pt"
VAL_DIR_DEFAULT = "/root/autodl-tmp/moe_v3/data"
CKPT_TEMPLATE_DEFAULT = (
    "/root/autodl-tmp/moe_v4_2_closure/revision_v3_2/runs/"
    "v42_logitonly_seed{seed}/student_v4_2_phase2.pt"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default=MODEL_DEFAULT)
    p.add_argument("--surgery", default=SURGERY_DEFAULT)
    p.add_argument("--val_dir", default=VAL_DIR_DEFAULT)
    p.add_argument("--checkpoint_template", default=CKPT_TEMPLATE_DEFAULT)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--domains", nargs="+", default=["cosmo", "finemath", "wikitext"])
    p.add_argument("--max_chunks", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out_dir", default="/root/autodl-tmp/moe_v4_2_closure/revision_v3_2/mechanism")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_student(args, seed):
    path = Path(args.checkpoint_template.format(seed=seed))
    if not path.exists():
        raise FileNotFoundError(path)
    st = build_v4_2_dualpool_student(
        args.model_id, args.surgery, k_max=12, adapter_rank=32,
        veto_tau=2.0, device=args.device,
    )
    st.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=True)
    st.eval()
    st.config.use_cache = False
    return st, path


def eval_mode(st, chunks, mode, fixed_k, bs, disable_voting=False):
    s2 = st._stage2
    s2.halting_mode = "softmin" if mode == "dynamic" else "fixed_k"
    s2.fixed_k = int(fixed_k)
    s2.return_all_steps = False
    s2.disable_voting = bool(disable_voting)
    s2.force_single_station = -1
    s2.early_exit_thresh = 0.5
    seq_ce = []
    seq_k = []
    with torch.no_grad():
        for i in range(0, len(chunks), bs):
            arr = torch.from_numpy(chunks[i:i + bs].astype(np.int64)).to(args.device)
            inp, lab = arr[:, :-1], arr[:, 1:]
            out = st(input_ids=inp, use_cache=False)
            ce = F.cross_entropy(
                out.logits.float().reshape(-1, out.logits.shape[-1]),
                lab.reshape(-1),
                reduction="none",
            ).reshape(lab.shape)
            seq_ce.extend(ce.mean(dim=1).cpu().numpy().tolist())
            if s2.last_token_k is not None:
                k = s2.last_token_k.detach().float()
                seq_k.extend(k.mean(dim=1).cpu().numpy().tolist())
    return np.array(seq_ce, dtype=np.float64), np.array(seq_k, dtype=np.float64)


def bootstrap_diff(d, n_boot):
    if not len(d):
        return {"mean": None, "ci95": [None, None]}
    mean = float(d.mean())
    n = len(d)
    rng = np.random.default_rng(12345)
    runs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        runs.append(float(d[idx].mean()))
    lo, hi = np.percentile(runs, [2.5, 97.5])
    return {"mean": mean, "ci95": [float(lo), float(hi)]}


def main():
    global args
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vals = {d: np.load(Path(args.val_dir) / f"val_{d}.npy") for d in args.domains}
    for seed in args.seeds:
        st, path = load_student(args, seed)
        print(f"=== seed {seed} ===", flush=True)
        result = {"seed": seed, "checkpoint": str(path), "domains": {}}
        for dname in args.domains:
            chunks = vals[dname][:args.max_chunks]
            dyn_ce, dyn_k = eval_mode(st, chunks, "dynamic", 12, args.batch_size)
            k8_ce, k8_k = eval_mode(st, chunks, "fixed", 8, args.batch_size)
            k9_ce, k9_k = eval_mode(st, chunks, "fixed", 9, args.batch_size)
            n9_ce, _ = eval_mode(st, chunks, "fixed", 9, args.batch_size, disable_voting=True)
            d8 = dyn_ce - k8_ce
            d9 = dyn_ce - k9_ce
            row = {
                "n_seq": int(len(dyn_ce)),
                "dynamic_mean_k": float(dyn_k.mean()),
                "fixed8_mean_k": float(k8_k.mean()),
                "fixed9_mean_k": float(k9_k.mean()),
                "dynamic_ce": float(dyn_ce.mean()),
                "fixed8_ce": float(k8_ce.mean()),
                "fixed9_ce": float(k9_ce.mean()),
                "dynamic_ppl": float(np.exp(dyn_ce.mean())),
                "fixed8_ppl": float(np.exp(k8_ce.mean())),
                "fixed9_ppl": float(np.exp(k9_ce.mean())),
                "paired_ce_diff_dynamic_minus_fixed8": bootstrap_diff(d8, args.bootstrap),
                "paired_ce_diff_dynamic_minus_fixed9": bootstrap_diff(d9, args.bootstrap),
                "no_vote_fixed9_ce": float(n9_ce.mean()),
                "no_vote_fixed9_ppl": float(np.exp(n9_ce.mean())),
                "paired_ce_diff_novote_fixed9_minus_vote_fixed9": bootstrap_diff(n9_ce - k9_ce, args.bootstrap),
            }
            result["domains"][dname] = row
            print(dname, json.dumps(row, ensure_ascii=False), flush=True)
        out_path = out_dir / f"v42_paired_fixedK_seed{seed}.json"
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", out_path, flush=True)
        del st
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
