#!/usr/bin/env python3
"""Extract v4.2 stop-step distributions, actual chosen K, stop probabilities,
and corrected K-vs-teacher-entropy correlations for the v4.2 mechanism study.

This intentionally uses the *full* 12-step stop distribution (return_all_steps=True)
and reconstructs the discrete chosen K by cumulative halt probability >= 0.5.
It does not retrain anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GraniteMoeForCausalLM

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
    p.add_argument("--bootstrap", type=int, default=300)
    p.add_argument("--out_dir", default="/root/autodl-tmp/moe_v4_2_closure/revision_v3_2/mechanism")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_student(args, seed: int):
    path = Path(args.checkpoint_template.format(seed=seed))
    if not path.exists():
        raise FileNotFoundError(path)
    st = build_v4_2_dualpool_student(
        args.model_id, args.surgery,
        k_max=12, adapter_rank=32, veto_tau=2.0, device=args.device,
    )
    sd = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = st.load_state_dict(sd, strict=True)
    st.eval()
    st.config.use_cache = False
    return st, path


def load_teacher(args):
    t = GraniteMoeForCausalLM.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa", device_map={"": args.device},
    )
    t.eval()
    t.config.use_cache = False
    return t


def corr_bootstrap(seq_k, seq_ent, n_boot: int = 300):
    """Token-level correlation, with sequence-cluster bootstrap CI."""
    if not seq_k:
        return {"corr": None, "ci95": [None, None], "n_seq": 0, "n_tokens": 0}
    k = np.concatenate(seq_k).astype(np.float64)
    e = np.concatenate(seq_ent).astype(np.float64)
    if len(k) < 3 or k.std() < 1e-8 or e.std() < 1e-8:
        return {"corr": None, "ci95": [None, None], "n_seq": len(seq_k), "n_tokens": len(k)}
    corr = float(np.corrcoef(k, e)[0, 1])
    n_seq = len(seq_k)
    boots = []
    for _ in range(n_boot):
        idx = np.random.default_rng(12345 + len(boots)).integers(0, n_seq, size=n_seq)
        kk = np.concatenate([seq_k[i] for i in idx])
        ee = np.concatenate([seq_ent[i] for i in idx])
        c = np.corrcoef(kk, ee)[0, 1]
        if np.isfinite(c):
            boots.append(float(c))
    if boots:
        lo, hi = np.percentile(boots, [2.5, 97.5])
    else:
        lo = hi = None
    return {"corr": corr, "ci95": [float(lo) if lo is not None else None,
                                   float(hi) if hi is not None else None],
            "n_seq": n_seq, "n_tokens": len(k)}


def evaluate_seed(args, st, teacher, vals, seed: int):
    s2 = st._stage2
    s2.return_all_steps = True
    s2.halting_mode = "softmin"
    s2.disable_voting = False
    s2.force_single_station = -1
    s2.early_exit_thresh = 0.5

    result = {
        "seed": seed,
        "checkpoint": str(args.checkpoint_template.format(seed=seed)),
        "step_stop_bias": [float(x) for x in s2.step_stop_bias.detach().cpu()],
        "domains": {},
    }
    bias = s2.step_stop_bias.detach().cpu().numpy()
    k_hist_all = np.zeros(12, dtype=np.int64)

    for dname in args.domains:
        chunks = vals[dname][:args.max_chunks]
        k_counts = np.zeros(12, dtype=np.int64)
        seq_k, seq_ent = [], []
        seq_teacher_ce = []
        p_accum = []
        q_accum = []

        with torch.no_grad():
            for i in range(0, len(chunks), args.batch_size):
                arr = torch.from_numpy(chunks[i:i + args.batch_size].astype(np.int64)).to(args.device)
                inp = arr[:, :-1]
                lab = arr[:, 1:]
                B, L = inp.shape

                t_logits = teacher(input_ids=inp, use_cache=False).logits.float()
                t_logp = F.log_softmax(t_logits, dim=-1)
                t_ent = -(t_logp.exp() * t_logp).sum(dim=-1)
                t_ce = F.cross_entropy(
                    t_logits.reshape(-1, t_logits.shape[-1]),
                    lab.reshape(-1),
                    reduction="none",
                ).reshape(B, L)

                out = st(input_ids=inp, use_cache=False)
                p = s2.last_stop_probs.detach().float()   # (B,L,K_run)
                q = s2.last_halt_probs.detach().float()   # (B,L,K_run)
                cum_halt = q.cumsum(dim=-1)
                chosen = (cum_halt >= 0.5).long().argmax(dim=-1) + 1
                chosen = chosen.to(torch.long)

                k_counts += np.bincount(chosen.reshape(-1).cpu().numpy(), minlength=13)[1:13]
                p_accum.append(p.reshape(-1, p.shape[-1]).cpu().numpy())
                q_accum.append(q.reshape(-1, q.shape[-1]).cpu().numpy())

                # store sequence-cluster arrays
                chosen_np = chosen.cpu().numpy()
                ent_np = t_ent.cpu().numpy()
                tce_np = t_ce.cpu().numpy()
                for b in range(B):
                    seq_k.append(chosen_np[b].copy())
                    seq_ent.append(ent_np[b].copy())
                    seq_teacher_ce.append(tce_np[b].copy())
                _ = out

        p_all = np.concatenate(p_accum, axis=0)
        q_all = np.concatenate(q_accum, axis=0)
        p_means = p_all.mean(axis=0).tolist()
        q_means = q_all.mean(axis=0).tolist()
        p_p10 = np.percentile(p_all, 10, axis=0).tolist()
        p_p50 = np.percentile(p_all, 50, axis=0).tolist()
        p_p90 = np.percentile(p_all, 90, axis=0).tolist()

        k_hist_all += k_counts
        mean_k = float((k_counts * np.arange(1, 13)).sum() / max(1, k_counts.sum()))
        std_k = float(np.sqrt((k_counts * (np.arange(1, 13) - mean_k) ** 2).sum() / max(1, k_counts.sum())))
        cb = corr_bootstrap(seq_k, seq_ent, args.bootstrap)
        # Teacher CE vs K via same clustered bootstrap.
        ce_corr = corr_bootstrap(seq_k, seq_teacher_ce, args.bootstrap)
        result["domains"][dname] = {
            "ntokens": int(k_counts.sum()),
            "k_hist": k_counts.tolist(),
            "mean_k": mean_k,
            "std_k": std_k,
            "high_k_ratio_ge10": float(k_counts[9:].sum() / max(1, k_counts.sum())),
            "early_k_ratio_le6": float(k_counts[:6].sum() / max(1, k_counts.sum())),
            "p_stop_mean_by_step": p_means,
            "q_halt_mean_by_step": q_means,
            "p_stop_p10_by_step": p_p10,
            "p_stop_p50_by_step": p_p50,
            "p_stop_p90_by_step": p_p90,
            "corr_k_teacher_entropy": cb,
            "corr_k_teacher_ce": ce_corr,
        }
    result["all_domains_k_hist"] = k_hist_all.tolist()
    return result


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vals = {d: np.load(Path(args.val_dir) / f"val_{d}.npy") for d in args.domains}
    teacher = load_teacher(args)
    for seed in args.seeds:
        print(f"=== seed {seed} ===", flush=True)
        st, path = load_student(args, seed)
        print(f"loaded {path}", flush=True)
        res = evaluate_seed(args, st, teacher, vals, seed)
        out_path = out_dir / f"v42_mechanism_seed{seed}.json"
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out_path}", flush=True)
        del st
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
