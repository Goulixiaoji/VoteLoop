#!/usr/bin/env python3
"""Control for no-voting at fixed K=9 in v4.2.

This separates "no-voting changes stopping path/K" from "no-voting changes
quality even when the stopping path is fixed at K=9".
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

MODEL = (
    "/root/autodl-tmp/hf_cache/hub/models--ibm-granite--granite-3.1-1b-a400m-base/"
    "snapshots/408b6e90baab8cf24f4aa9f8e19703ffa0a53b29"
)
SURG = "/root/autodl-tmp/moe_v4_2/surgeries/surgery_dualpool_raw.pt"
VAL = "/root/autodl-tmp/moe_v3/data"
CKPT = "/root/autodl-tmp/moe_v4_2_closure/revision_v3_2/runs/v42_logitonly_seed{seed}/student_v4_2_phase2.pt"


def eval_fixed(st, chunks, bs, device, no_vote):
    s2 = st._stage2
    s2.halting_mode = "fixed_k"
    s2.fixed_k = 9
    s2.return_all_steps = False
    s2.disable_voting = bool(no_vote)
    s2.force_single_station = -1
    seq_ce = []
    with torch.no_grad():
        for i in range(0, len(chunks), bs):
            arr = torch.from_numpy(chunks[i:i + bs].astype(np.int64)).to(device)
            inp, lab = arr[:, :-1], arr[:, 1:]
            out = st(input_ids=inp, use_cache=False)
            ce = F.cross_entropy(
                out.logits.float().reshape(-1, out.logits.shape[-1]),
                lab.reshape(-1), reduction="none",
            ).reshape(lab.shape)
            seq_ce.extend(ce.mean(dim=1).cpu().numpy().tolist())
    return np.array(seq_ce, dtype=np.float64)


def boot(d, n=1000):
    mean = float(d.mean())
    rng = np.random.default_rng(12345)
    vals = [float(d[rng.integers(0, len(d), size=len(d))].mean()) for _ in range(n)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"mean": mean, "ci95": [float(lo), float(hi)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--domains", nargs="+", default=["cosmo", "finemath", "wikitext"])
    ap.add_argument("--max_chunks", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out_dir", default="/root/autodl-tmp/moe_v4_2_closure/revision_v3_2/mechanism")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    vals = {d: np.load(Path(VAL) / f"val_{d}.npy") for d in args.domains}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = Path(CKPT.format(seed=seed))
        st = build_v4_2_dualpool_student(MODEL, SURG, k_max=12, adapter_rank=32,
                                         veto_tau=2.0, device=args.device)
        st.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=True)
        st.eval()
        st.config.use_cache = False
        out = {"seed": seed, "checkpoint": str(path), "fixed_k": 9, "domains": {}}
        for dname in args.domains:
            chunks = vals[dname][:args.max_chunks]
            vote = eval_fixed(st, chunks, args.batch_size, args.device, False)
            novote = eval_fixed(st, chunks, args.batch_size, args.device, True)
            d = novote - vote
            out["domains"][dname] = {
                "n_seq": int(len(d)),
                "vote_ce": float(vote.mean()),
                "no_vote_ce": float(novote.mean()),
                "vote_ppl": float(np.exp(vote.mean())),
                "no_vote_ppl": float(np.exp(novote.mean())),
                "paired_ce_diff_novote_minus_vote": boot(d, args.bootstrap),
            }
        op = out_dir / f"v42_no_vote_fixedK_seed{seed}.json"
        op.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", op, flush=True)
        del st
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
