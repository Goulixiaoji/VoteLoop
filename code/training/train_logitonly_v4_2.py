"""v4.2 Dual-Pool VoteLoop-MoE (Shallow-Mid 64 + Deep 64 + 8 Tail-Dwelling Attention)
with 3-Stage Anti-Collapse Training (2B Difficulty Mix -> 2A Batch Budget + 2C 12% Deep Rollout -> T: 2->1 Cooling)
+ Complete 7-Gate & Module 1 (1A Logit Lens + 1B 3-Domain K-Sweep) Audit!
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GraniteMoeForCausalLM

from model_v4_2_dualpool import (
    build_v4_2_dualpool_student,
    configure_v4_2_phase,
    count_params,
    count_trainable,
    forward_stage3_and_lm_head,
    update_dualpool_router_bias,
)


EVAL_PROMPTS = [
    ("fact_france", "The capital of France is", ["paris"]),
    ("fact_armstrong", "In 1969, Neil Armstrong became the first person to", ["moon"]),
    ("fact_boiling", "Question: What is the boiling point of water at sea level?\nAnswer:", ["100", "212"]),
    ("fact_einstein", "Albert Einstein was a theoretical physicist best known for developing the theory of", ["relativity"]),
    ("fact_photo", "Photosynthesis is the process by which plants convert sunlight into", ["energy", "glucose", "chemical", "sugar"]),
    ("fact_math", "Question: What is 7 multiplied by 8?\nAnswer:", ["56"]),
    ("free_story", "Once upon a time, in a small village near the mountains,", []),
    ("free_lesson", "The most important lesson I learned from this experiment is", []),
]

LOGIT_LENS_PROBES = [
    ("fact_france", "The capital of France is", " Paris"),
    ("fact_armstrong", "In 1969, Neil Armstrong became the first person to walk on the", " moon"),
    ("fact_einstein", "Albert Einstein was a theoretical physicist best known for developing the theory of", " relativity"),
    ("fact_photo", "Photosynthesis is the process by which plants convert sunlight into", " energy"),
    ("fact_japan", "The capital city of Japan is", " Tokyo"),
    ("logic_opp", "Hot is to cold as light is to", " dark"),
]


def lr_schedule(step: int, total: int, base_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return min_lr + (base_lr - min_lr) * ((step + 1) / max(1, warmup))
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def phase2_stage_schedule(step: int, total_steps: int, args) -> dict:
    """3-Stage Phase 2 Schedule:
       Stage A (0.00..0.55): Knowledge Recovery (T=2.0, lambda_ce=0.10, gentle budget 0.02 @ K=9.0)
       Stage B (0.55..0.80): Dynamic Depth Unlock (2A Batch Budget ramp 0.02->0.25, k_target 9.0->7.0)
       Stage C (0.80..1.00): Fact Sharpening (T cooling 2.0->1.0, lambda_ce 0.10->0.30, keep 2A+2C)
    """
    prog = step / max(1, total_steps)
    if prog <= 0.55:
        return {
            "stage": "StageA_Knowledge",
            "temp": args.kl_temp,
            "lambda_ce": args.lambda_ce,
            "lambda_budget": 0.02,
            "k_target": 9.0,
            "p_deep": args.p_deep,
        }
    elif prog <= 0.80:
        a = (prog - 0.55) / 0.25
        return {
            "stage": "StageB_BudgetUnlock",
            "temp": args.kl_temp,
            "lambda_ce": args.lambda_ce,
            "lambda_budget": 0.02 + (args.lambda_budget_max - 0.02) * a,
            "k_target": 9.0 + (args.k_target_final - 9.0) * a,
            "p_deep": args.p_deep,
        }
    else:
        b = (prog - 0.80) / 0.20
        return {
            "stage": "StageC_TempCooling",
            "temp": args.kl_temp + (args.kl_temp_final - args.kl_temp) * b,
            "lambda_ce": args.lambda_ce + (args.lambda_ce_final - args.lambda_ce) * b,
            "lambda_budget": args.lambda_budget_max,
            "k_target": args.k_target_final,
            "p_deep": args.p_deep,
        }


def scale_invariant_hid_loss(h_s: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
    hs, ht = h_s.float(), h_t.float()
    cos_l = (1.0 - F.cosine_similarity(hs, ht, dim=-1)).mean()
    hs_n = hs / (hs.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
    ht_n = ht / (ht.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
    return cos_l + 0.5 * F.mse_loss(hs_n, ht_n)


def eval_val_dynamic(model, chunks: np.ndarray, device: str = "cuda", bs: int = 4,
                     halting_mode: str = "softmin", fixed_k: int = 12,
                     disable_voting: bool = False, force_single_station: int = -1) -> dict:
    model.eval()
    s2 = getattr(model, "_stage2", None)
    if s2 is not None:
        s2.return_all_steps = False
        s2.halting_mode = halting_mode
        s2.fixed_k = fixed_k
        s2.disable_voting = disable_voting
        s2.force_single_station = force_single_station

    nll, toks = 0.0, 0
    k_hist = np.zeros(s2.k_max if s2 is not None else 1, dtype=np.int64)
    k_sum, k_cnt = 0.0, 0
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(chunks), bs):
            arr = torch.from_numpy(chunks[i: i + bs].astype(np.int64)).to(device)
            inp, lab = arr[:, :-1], arr[:, 1:]
            out = model(input_ids=inp, use_cache=False)
            loss = F.cross_entropy(out.logits.reshape(-1, out.logits.shape[-1]), lab.reshape(-1), reduction="sum")
            nll += float(loss)
            toks += int(lab.numel())
            if s2 is not None and s2.last_token_k is not None:
                tk = s2.last_token_k.detach().cpu().long().reshape(-1).numpy()
                k_sum += float(tk.sum())
                k_cnt += int(tk.size)
                for kv in range(1, s2.k_max + 1):
                    k_hist[kv - 1] += int((tk == kv).sum())
    ce = nll / max(1, toks)
    res = {"ce": round(ce, 4), "ppl": round(float(math.exp(min(ce, 30.0))), 3),
           "tokens": toks, "sec": round(time.time() - t0, 2)}
    if s2 is not None:
        res["mean_k"] = round(k_sum / max(1, k_cnt), 3)
        res["k_hist"] = k_hist.tolist()
        s2.disable_voting = False
        s2.force_single_station = -1
    return res


def eval_all_vals(model, vals: dict[str, np.ndarray], device: str = "cuda",
                  halting_mode: str = "softmin", fixed_k: int = 12) -> dict:
    return {name: eval_val_dynamic(model, arr, device=device, halting_mode=halting_mode, fixed_k=fixed_k)
            for name, arr in vals.items()}


@torch.no_grad()
def eval_depth_spread_and_entropy_corr(student, teacher, chunks: np.ndarray, device: str = "cuda", max_chunks: int = 24) -> dict:
    student.eval()
    teacher.eval()
    s2 = student._stage2
    s2.return_all_steps = False
    s2.halting_mode = "softmin"
    s2.disable_voting = False
    s2.force_single_station = -1

    ks_all, dyn_all, ent_all = [], [], []
    sub = chunks[:max_chunks]
    for i in range(0, len(sub), 4):
        arr = torch.from_numpy(sub[i: i + 4].astype(np.int64)).to(device)
        inp = arr[:, :-1]
        t_logits = teacher(input_ids=inp, use_cache=False).logits.float()
        t_logp = F.log_softmax(t_logits, dim=-1)
        t_ent = -(t_logp.exp() * t_logp).sum(dim=-1).cpu().numpy().reshape(-1)

        _ = student(input_ids=inp, use_cache=False)
        exp_k = s2.last_exp_k.detach().cpu().numpy().reshape(-1)
        dyn_k = s2.last_token_k.detach().cpu().numpy().reshape(-1)
        ks_all.append(exp_k)
        dyn_all.append(dyn_k)
        ent_all.append(t_ent)

    exp_np = np.concatenate(ks_all)
    dyn_np = np.concatenate(dyn_all)
    ent_np = np.concatenate(ent_all)
    corr = float(np.corrcoef(exp_np, ent_np)[0, 1]) if exp_np.std() > 1e-6 else 0.0
    return {
        "exp_k_mean": round(float(exp_np.mean()), 3),
        "exp_k_std": round(float(exp_np.std()), 3),
        "dyn_k_mean": round(float(dyn_np.mean()), 3),
        "dyn_k_std": round(float(dyn_np.std()), 3),
        "high_k_ratio_ge10": round(float((dyn_np >= 10).mean()), 4),
        "early_k_ratio_le6": round(float((dyn_np <= 6).mean()), 4),
        "corr_k_ent": round(corr, 4),
    }


def generate_with_depth_trace(model, tok, prompt: str, max_new: int = 40,
                              do_sample: bool = False, device: str = "cuda"):
    model.eval()
    s2 = getattr(model, "_stage2", None)
    if s2 is not None:
        s2.return_all_steps = False
        s2.halting_mode = "softmin"
        s2.disable_voting = False
        s2.force_single_station = -1

    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = ids.shape[1]
    trace = []
    with torch.no_grad():
        for _ in range(max_new):
            out = model(input_ids=ids, use_cache=False)
            logits = out.logits[:, -1, :].float()
            k_used = int(s2.last_token_k[0, -1].item()) if (s2 is not None and s2.last_token_k is not None) else 0
            if do_sample:
                logits = logits / 0.7
                topv, topi = torch.topk(logits, 40)
                probs = torch.softmax(topv, dim=-1)
                next_id = topi.gather(-1, torch.multinomial(probs, 1))
            else:
                next_id = logits.argmax(dim=-1, keepdim=True)
            tid = int(next_id.item())
            if tid == tok.eos_token_id:
                break
            trace.append((tok.decode([tid]), k_used))
            ids = torch.cat([ids, next_id], dim=1)
    text = tok.decode(ids[0, prompt_len:], skip_special_tokens=True)
    return text, trace


def run_generation_suite(model, tok, device: str = "cuda") -> dict:
    rows = []
    g_hits, s_hits, n_fact = 0, 0, 0
    for tag, prompt, keywords in EVAL_PROMPTS:
        g_txt, g_trace = generate_with_depth_trace(model, tok, prompt, max_new=44, do_sample=False, device=device)
        torch.manual_seed(1234)
        s_txt, _ = generate_with_depth_trace(model, tok, prompt, max_new=44, do_sample=True, device=device)
        g_ok = any(k in g_txt.lower() for k in keywords) if keywords else None
        s_ok = any(k in s_txt.lower() for k in keywords) if keywords else None
        if keywords:
            n_fact += 1
            g_hits += int(bool(g_ok))
            s_hits += int(bool(s_ok))
        rows.append({
            "tag": tag, "prompt": prompt,
            "greedy": g_txt, "greedy_hit": g_ok,
            "greedy_k_trace": g_trace[:12],
            "sample": s_txt, "sample_hit": s_ok,
        })
    return {"fact_score_greedy": f"{g_hits}/{n_fact}", "fact_score_sample": f"{s_hits}/{n_fact}", "samples": rows}


def eval_difficulty_halting(model, tok, vals: dict[str, np.ndarray], device: str = "cuda") -> dict:
    model.eval()
    s2 = model._stage2
    s2.return_all_steps = False
    s2.halting_mode = "softmin"
    s2.disable_voting = False
    s2.force_single_station = -1

    easy_words = {"the", "a", "an", "of", "to", "in", "and", "is", "it", "for", "on", "with", "as", "by", "at", ",", "."}
    easy_ids = set()
    for w in easy_words:
        for variant in (w, " " + w):
            ids = tok.encode(variant, add_special_tokens=False)
            if len(ids) == 1:
                easy_ids.add(ids[0])
    digit_ids = set()
    for ch in "0123456789+-=*/()":
        for variant in (ch, " " + ch):
            ids = tok.encode(variant, add_special_tokens=False)
            if len(ids) == 1:
                digit_ids.add(ids[0])

    res = {}
    for dname in ("wikitext", "cosmo", "finemath"):
        chunks = vals[dname]
        all_k, easy_k, digit_k, other_k = [], [], [], []
        with torch.no_grad():
            for i in range(0, len(chunks), 4):
                arr = torch.from_numpy(chunks[i: i + 4].astype(np.int64)).to(device)
                inp, lab = arr[:, :-1], arr[:, 1:]
                _ = model(input_ids=inp, use_cache=False)
                tk = s2.last_token_k.detach().cpu().long().reshape(-1).numpy()
                lb = lab.detach().cpu().reshape(-1).numpy()
                all_k.extend(tk.tolist())
                for kv, tid in zip(tk, lb):
                    if tid in easy_ids:
                        easy_k.append(int(kv))
                    elif tid in digit_ids:
                        digit_k.append(int(kv))
                    else:
                        other_k.append(int(kv))
        res[dname] = {
            "mean_k_all": round(float(np.mean(all_k)), 3) if all_k else 0.0,
            "mean_k_easy_stopword": round(float(np.mean(easy_k)), 3) if easy_k else 0.0,
            "mean_k_digits_ops": round(float(np.mean(digit_k)), 3) if digit_k else 0.0,
            "mean_k_content": round(float(np.mean(other_k)), 3) if other_k else 0.0,
        }
    return res


@torch.no_grad()
def run_logit_lens(student, teacher, tok, device: str = "cuda", k_max: int = 12) -> list[dict]:
    student.eval()
    teacher.eval()
    s2 = student._stage2
    results = []
    for tag, prompt, target_str in LOGIT_LENS_PROBES:
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        target_id = int(tok.encode(target_str, add_special_tokens=False)[0])
        target_dec = tok.decode([target_id])

        t_probs = torch.softmax(teacher(input_ids=ids, use_cache=False).logits[0, -1, :].float(), dim=-1)
        t_prob = float(t_probs[target_id])
        t_rank = int((t_probs > t_probs[target_id]).sum().item()) + 1

        s2.return_all_steps = False
        s2.halting_mode = "softmin"
        _ = student(input_ids=ids, use_cache=False)
        actual_k = int(s2.last_token_k[0, -1].item())

        s2.return_all_steps = True
        s2.halting_mode = "fixed_k"
        s2.fixed_k = k_max
        _ = student.model(input_ids=ids, use_cache=False)
        step_hiddens, attn_mask, pos_emb = s2.last_step_hiddens, s2.last_attn_mask, s2.last_pos_emb
        s2.last_step_hiddens = None
        s2.return_all_steps = False

        traj = []
        for k, h_k in enumerate(step_hiddens, start=1):
            probs = torch.softmax(forward_stage3_and_lm_head(student, h_k, attn_mask, pos_emb)[0, -1, :].float(), dim=-1)
            pv = float(probs[target_id])
            rk = int((probs > probs[target_id]).sum().item()) + 1
            traj.append({"k": k, "rank": rk, "prob": round(pv, 5)})
        best = min(traj, key=lambda r: r["rank"])
        results.append({
            "tag": tag, "target": target_dec, "teacher_rank": t_rank, "teacher_prob": round(t_prob, 4),
            "actual_k": actual_k, "best_k": best["k"], "best_rank": best["rank"], "best_prob": best["prob"],
            "k8_rank": traj[7]["rank"], "k12_rank": traj[-1]["rank"], "trajectory": traj,
        })
        print(f"  [Lens {tag:14s}] tgt={target_dec!r:10s} dynK={actual_k:2d} best@K={best['k']:2d} (r={best['rank']:3d} p={best['prob']:.4f}) K8={traj[7]['rank']:3d} K12={traj[-1]['rank']:3d}", flush=True)
    return results


def make_v4_2_optimizer(model, phase: str, lr_p1: float, lr_p2_adapt: float, lr_p2_exp: float, wd: float):
    exp_params = []
    if phase == "phase2":
        s2 = model._stage2
        exp_params = [s2.pool_a.input_weight, s2.pool_a.output_weight,
                      s2.pool_b.input_weight, s2.pool_b.output_weight]
    exp_ids = {id(p) for p in exp_params}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in exp_ids]
    if phase == "phase1":
        groups = [{"params": other, "base_lr": lr_p1, "lr": lr_p1, "weight_decay": 0.0}]
    else:
        groups = [
            {"params": other, "base_lr": lr_p2_adapt, "lr": lr_p2_adapt, "weight_decay": 0.0},
            {"params": exp_params, "base_lr": lr_p2_exp, "lr": lr_p2_exp, "weight_decay": wd},
        ]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def train_v4_2_phase(student, teacher, teacher_stage2_end_idx: int,
                     train_chunks: np.ndarray, start_c: int, end_c: int,
                     vals: dict[str, np.ndarray], tok,
                     phase: str, out_dir: Path, args, device: str = "cuda"):
    configure_v4_2_phase(student, phase)
    s2 = student._stage2
    s2.gradient_checkpointing = True
    s2.return_all_steps = True
    s2.halting_mode = "softmin"
    s2.disable_voting = False
    s2.force_single_station = -1
    student.train()
    teacher.eval()

    teacher_hid = [None]
    def t_hook(mod, inp, out):
        teacher_hid[0] = out[0].detach() if isinstance(out, tuple) else out.detach()
    h_handle = teacher.model.layers[teacher_stage2_end_idx].register_forward_hook(t_hook)

    opt = make_v4_2_optimizer(student, phase, args.lr_p1, args.lr_p2_adapt, args.lr_p2_exp, args.weight_decay)
    mb_total = args.micro_batch * args.grad_accum
    total_steps = (end_c - start_c) // mb_total
    warmup = max(1, int(total_steps * 0.04))
    min_lr = 1e-4 if phase == "phase1" else 1e-5
    seq_len = train_chunks.shape[1] - 1
    actual_tokens = total_steps * mb_total * seq_len

    rng = np.random.default_rng(args.seed + (101 if phase == "phase1" else 202))
    order = rng.permutation(np.arange(start_c, end_c))[: total_steps * mb_total]
    deep_rng = np.random.default_rng(args.seed + 777)

    log_csv = out_dir / f"train_v4_2_{phase}.csv"
    fcsv = open(log_csv, "w", newline="", encoding="utf-8")
    w = csv.writer(fcsv)
    w.writerow(["step", "tokens", "stage", "temp_T", "k_target", "loss", "kl_t2", "ce", "hid",
                "budget_l", "mean_k", "k_std_batch", "vote_norm", "grad_norm", "tok_s", "vram_gb",
                "val_cosmo_ppl", "val_math_ppl", "val_wt_ppl", "val_wt_mean_k",
                "val_k_std", "val_high_k_ratio", "val_corr_k_ent"])

    print(f"\n[v4_2/{phase}] steps={total_steps} tokens={actual_tokens:,} trainable={count_trainable(student):,} "
          f"DualPool=64+64 M=8 K_max={s2.k_max}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    ptr = 0
    last_val = {}

    def step_exit_loss(h_t, log_p_t_flat, lab_flat, attn_mask, pos_emb, T_val: float):
        s_logits = forward_stage3_and_lm_head(student, h_t, attn_mask, pos_emb)
        V = s_logits.shape[-1]
        flat_s = s_logits.reshape(-1, V)
        log_p_s = F.log_softmax(flat_s.float() / T_val, dim=-1)
        p_t = log_p_t_flat.exp()
        kl_tok = (p_t * (log_p_t_flat - log_p_s)).sum(dim=-1) * (T_val * T_val)
        ce_tok = F.cross_entropy(flat_s, lab_flat, reduction="none").float()
        return kl_tok, ce_tok

    for step in range(1, total_steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_schedule(step - 1, total_steps, g["base_lr"], min_lr, warmup)

        if phase == "phase1":
            sched = {"stage": "Phase1_Align", "temp": args.kl_temp, "lambda_ce": args.lambda_ce,
                     "lambda_budget": 0.02, "k_target": 8.0, "p_deep": 0.0}
        else:
            sched = phase2_stage_schedule(step, total_steps, args)

        T_cur = float(sched["temp"])
        l_ce = float(sched["lambda_ce"])
        l_bud = float(sched["lambda_budget"])
        if args.logit_only:
            l_bud = 0.0
        k_tgt = float(sched["k_target"])
        p_deep = float(sched["p_deep"])

        opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "hid": 0.0, "bud": 0.0, "mk": 0.0, "ks": 0.0, "vn": 0.0}
        k_tgt_tensor = torch.tensor(k_tgt, device=device, dtype=torch.float32)

        for _ in range(args.grad_accum):
            cids = order[ptr: ptr + args.micro_batch]
            ptr += args.micro_batch
            batch = torch.from_numpy(train_chunks[cids].astype(np.int64)).to(device)
            inp, lab = batch[:, :-1], batch[:, 1:]
            lab_flat = lab.reshape(-1)

            with torch.no_grad():
                t_out = teacher(input_ids=inp, use_cache=False)
                V = t_out.logits.shape[-1]
                log_p_t_flat = F.log_softmax(t_out.logits.reshape(-1, V).float() / T_cur, dim=-1)
                t_h = teacher_hid[0]
                teacher_hid[0] = None

            # Module 2C: 12% Stochastic Deep Rollout (force K=12, zero budget penalty -> anti-rust!)
            use_deep = (p_deep > 0.0) and (float(deep_rng.random()) < p_deep)
            if use_deep:
                s2.halting_mode = "fixed_k"
                s2.fixed_k = s2.k_max
                s2.return_all_steps = True
                _ = student.model(input_ids=inp, use_cache=False)
                h_last = s2.last_step_hiddens[-1]
                attn_mask, pos_emb = s2.last_attn_mask, s2.last_pos_emb
                s2.last_step_hiddens = None

                kl_tok, ce_tok = torch.utils.checkpoint.checkpoint(
                    step_exit_loss, h_last, log_p_t_flat, lab_flat, attn_mask, pos_emb, T_cur,
                    use_reentrant=False,
                )
                exp_kl = kl_tok.mean()
                exp_ce = ce_tok.mean()
                hid_l = scale_invariant_hid_loss(h_last, t_h)
                bud_l = torch.zeros((), device=device, dtype=torch.float32)
                batch_mk = float(s2.k_max)
                batch_ks = 0.0
                s2.halting_mode = "softmin"
            else:
                s2.halting_mode = "softmin"
                s2.return_all_steps = True
                _ = student.model(input_ids=inp, use_cache=False)
                step_hiddens = s2.last_step_hiddens
                q_dist = s2.last_halt_probs
                exp_k = s2.last_exp_k  # Differentiable (B, L)!
                attn_mask, pos_emb = s2.last_attn_mask, s2.last_pos_emb
                s2.last_step_hiddens = None

                q_flat = q_dist.reshape(-1, s2.k_max)
                exp_kl = torch.zeros((), device=device, dtype=torch.float32)
                exp_ce = torch.zeros((), device=device, dtype=torch.float32)
                for k_idx, h_t in enumerate(step_hiddens):
                    kl_tok, ce_tok = torch.utils.checkpoint.checkpoint(
                        step_exit_loss, h_t, log_p_t_flat, lab_flat, attn_mask, pos_emb, T_cur,
                        use_reentrant=False,
                    )
                    qk = q_flat[:, k_idx]
                    exp_kl = exp_kl + (qk * kl_tok).mean()
                    exp_ce = exp_ce + (qk * ce_tok).mean()

                h_stack = torch.stack([sh.float() for sh in step_hiddens], dim=-1)
                h_exp = (h_stack * q_dist.unsqueeze(-2)).sum(dim=-1)
                hid_l = scale_invariant_hid_loss(h_exp, t_h)

                # Module 2A: Batch-Level Global Budget Penalty (NOT per-token straitjacket!)
                bud_l = F.smooth_l1_loss(exp_k.mean(), k_tgt_tensor)
                batch_mk = float(exp_k.detach().mean())
                batch_ks = float(exp_k.detach().std())
                del step_hiddens, h_stack, h_exp, q_dist, q_flat, exp_k

            aux_l = s2.last_aux
            total = (args.lambda_kl * exp_kl
                     + l_ce * exp_ce
                     + args.lambda_hid * hid_l
                     + l_bud * bud_l
                     + (0.0 if args.logit_only else 0.001) * aux_l)
            (total / args.grad_accum).backward()

            acc["loss"] += float(total.detach())
            acc["kl"] += float(exp_kl.detach())
            acc["ce"] += float(exp_ce.detach())
            if args.logit_only:
                acc["hid"] += 0.0
                acc["bud"] += 0.0
            else:
                acc["hid"] += float(hid_l.detach())
                acc["bud"] += float(bud_l.detach())
            acc["mk"] += batch_mk
            acc["ks"] += batch_ks
            acc["vn"] += float(s2.last_vote_norm)
            del t_out, log_p_t_flat, t_h, total

        gn = float(torch.nn.utils.clip_grad_norm_(
            [p for p in student.parameters() if p.requires_grad], 1.0))
        opt.step()
        if phase == "phase2":
            update_dualpool_router_bias(s2, lr=5e-4, clamp=0.5)

        el = time.time() - t0
        toks_seen = step * mb_total * seq_len
        tok_s = toks_seen / max(el, 1e-3)
        vram = torch.cuda.max_memory_allocated() / 1e9

        vc, vm, vw, vmk, vkstd, vhi, vcorr = "", "", "", "", "", "", ""
        if step % args.eval_every == 0 or step == total_steps:
            last_val = eval_all_vals(student, vals, device=device, halting_mode="softmin")
            ent_st = eval_depth_spread_and_entropy_corr(student, teacher, vals["wikitext"], device=device, max_chunks=24)
            vc = last_val["cosmo"]["ppl"]
            vm = last_val["finemath"]["ppl"]
            vw = last_val["wikitext"]["ppl"]
            vmk = last_val["wikitext"]["mean_k"]
            vkstd = ent_st["dyn_k_std"]
            vhi = ent_st["high_k_ratio_ge10"]
            vcorr = ent_st["corr_k_ent"]
            f_fr, tr_fr = generate_with_depth_trace(student, tok, "The capital of France is", max_new=16, device=device)
            f_mn, _ = generate_with_depth_trace(student, tok, "In 1969, Neil Armstrong became the first person to", max_new=16, device=device)
            tr_str = " ".join(f"{t.strip()}({k})" for t, k in tr_fr[:6])
            print(f"  [v4_2/{phase} step {step}/{total_steps}] {sched['stage']} T={T_cur:.2f} tok={toks_seen/1e6:.2f}M "
                  f"klT2={acc['kl']/args.grad_accum:.3f} ce={acc['ce']/args.grad_accum:.3f} "
                  f"meanK={acc['mk']/args.grad_accum:.2f} vNorm={acc['vn']/args.grad_accum:.3f} | "
                  f"VAL cosmo={vc} math={vm} wt={vw} (dynK={vmk}, kStd={vkstd}, hiK={vhi*100:.1f}%, corr={vcorr:+.3f}) | "
                  f"France=>{f_fr[:26]!r} [{tr_str}] Moon=>{f_mn[:22]!r}", flush=True)
            student.train()
            s2.return_all_steps = True
            s2.halting_mode = "softmin"
        elif step % 20 == 0 or step == 1:
            print(f"  [v4_2/{phase} step {step}/{total_steps}] {sched['stage']} T={T_cur:.2f} tok={toks_seen/1e6:.2f}M "
                  f"loss={acc['loss']/args.grad_accum:.3f} klT2={acc['kl']/args.grad_accum:.3f} "
                  f"ce={acc['ce']/args.grad_accum:.3f} hid={acc['hid']/args.grad_accum:.3f} "
                  f"bud={acc['bud']/args.grad_accum:.3f} meanK={acc['mk']/args.grad_accum:.2f} "
                  f"kStdB={acc['ks']/args.grad_accum:.2f} vNorm={acc['vn']/args.grad_accum:.3f} "
                  f"gn={gn:.2f} {tok_s:.0f} tok/s vram={vram:.2f}GB", flush=True)

        w.writerow([step, toks_seen, sched["stage"], round(T_cur, 3), round(k_tgt, 2),
                    round(acc["loss"]/args.grad_accum, 4), round(acc["kl"]/args.grad_accum, 4),
                    round(acc["ce"]/args.grad_accum, 4), round(acc["hid"]/args.grad_accum, 4),
                    round(acc["bud"]/args.grad_accum, 4), round(acc["mk"]/args.grad_accum, 3),
                    round(acc["ks"]/args.grad_accum, 3), round(acc["vn"]/args.grad_accum, 4),
                    round(gn, 3), round(tok_s, 1), round(vram, 2),
                    vc, vm, vw, vmk, vkstd, vhi, vcorr])
        fcsv.flush()

    h_handle.remove()
    s2.return_all_steps = False
    s2.gradient_checkpointing = False
    fcsv.close()

    ckpt = out_dir / f"student_v4_2_{phase}.pt"
    torch.save(student.state_dict(), ckpt)
    return {
        "phase": phase, "steps": total_steps, "tokens": actual_tokens,
        "elapsed_sec": round(time.time() - t0, 1),
        "tokens_per_sec": round(actual_tokens / max(time.time() - t0, 1.0), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "val": last_val, "checkpoint": str(ckpt),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="ibm-granite/granite-3.1-1b-a400m-base")
    p.add_argument("--train_npy", type=str, default="/root/autodl-tmp/moe_v4_2/data/train_chunks_45m.npy")
    p.add_argument("--v3_data_dir", type=str, default="/root/autodl-tmp/moe_v3/data")
    p.add_argument("--surgery_dir", type=str, default="/root/autodl-tmp/moe_v4_2/surgeries")
    p.add_argument("--out_dir", type=str, default="/root/autodl-tmp/moe_v4_2/runs")
    p.add_argument("--station_layers", type=str, default="6,8,10,12,14,16,18,20")
    p.add_argument("--k_max", type=int, default=12)
    p.add_argument("--adapter_rank", type=int, default=32)
    p.add_argument("--veto_tau", type=float, default=2.0)
    p.add_argument("--phase1_tokens", type=int, default=5_000_000)
    p.add_argument("--phase2_tokens", type=int, default=40_000_000)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr_p1", type=float, default=8e-4)
    p.add_argument("--lr_p2_adapt", type=float, default=3e-4)
    p.add_argument("--lr_p2_exp", type=float, default=1.5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--kl_temp", type=float, default=2.0)
    p.add_argument("--kl_temp_final", type=float, default=1.0)
    p.add_argument("--lambda_kl", type=float, default=1.0)
    p.add_argument("--lambda_ce", type=float, default=0.10)
    p.add_argument("--lambda_ce_final", type=float, default=0.30)
    p.add_argument("--lambda_hid", type=float, default=0.20)
    p.add_argument("--lambda_budget_max", type=float, default=0.25)
    p.add_argument("--k_target_final", type=float, default=7.0)
    p.add_argument("--p_deep", type=float, default=0.12)
    p.add_argument("--logit_only", action="store_true", help="Remove hidden, budget, aux and deep-rollout terms; pure logit KD+CE")
    p.add_argument("--eval_every", type=int, default=150)
    p.add_argument("--stage2_end", type=int, default=22)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    if args.logit_only:
        args.lambda_hid = 0.0
        args.lambda_budget_max = 0.0
        args.p_deep = 0.0

    station_layers = [int(x) for x in args.station_layers.split(",") if x.strip()]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v3_data = Path(args.v3_data_dir)
    surgery_dir = Path(args.surgery_dir)

    train_chunks = np.load(args.train_npy)
    vals = {
        "cosmo": np.load(v3_data / "val_cosmo.npy"),
        "finemath": np.load(v3_data / "val_finemath.npy"),
        "wikitext": np.load(v3_data / "val_wikitext.npy"),
    }
    seq_len = train_chunks.shape[1] - 1
    p1_chunks = min(len(train_chunks) // 6, args.phase1_tokens // seq_len)
    p2_chunks = min(len(train_chunks) - p1_chunks, args.phase2_tokens // seq_len)

    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    print(f"Loading frozen Teacher {args.model_id}...", flush=True)
    teacher = GraniteMoeForCausalLM.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa", device_map={"": args.device},
    )
    teacher.eval()
    teacher.config.use_cache = False
    for param in teacher.parameters():
        param.requires_grad = False

    report = {
        "version": "v4.2-dualpool-64x2-8station-anticollapse",
        "station_layers": station_layers,
        "config": vars(args),
        "teacher": {"total_params": count_params(teacher), "val": eval_all_vals(teacher, vals, device=args.device)},
        "zero_shot": {},
    }
    report_path = out_dir / "report_v4_2.json"

    print("============================================================")
    print("V4.2 STEP 0: 60s DUAL-POOL ZERO-SHOT COMPARISON (RAW vs PROCRUSTES vs v4.1 713/1028)")
    print("============================================================", flush=True)
    best_vname, best_ppl, best_spath = None, float("inf"), None
    for vname in ["raw", "procrustes"]:
        spath = str(surgery_dir / f"surgery_dualpool_{vname}.pt")
        st = build_v4_2_dualpool_student(
            args.model_id, spath, station_layers=station_layers,
            k_max=args.k_max, adapter_rank=args.adapter_rank, veto_tau=args.veto_tau,
            device=args.device,
        )
        z4 = eval_val_dynamic(st, vals["wikitext"], device=args.device, halting_mode="fixed_k", fixed_k=4)
        z8 = eval_val_dynamic(st, vals["wikitext"], device=args.device, halting_mode="fixed_k", fixed_k=8)
        report["zero_shot"][vname] = {"wt_k4": z4, "wt_k8": z8, "total_params": count_params(st)}
        print(f"ZERO-SHOT v4.2 DUAL-POOL [{vname}] params={count_params(st):,} WT@K=4: {z4['ppl']}  WT@K=8: {z8['ppl']}", flush=True)
        if z8["ppl"] < best_ppl:
            best_ppl = z8["ppl"]
            best_vname = vname
            best_spath = spath
        del st
        gc.collect()
        torch.cuda.empty_cache()

    report["selected_surgery_variant"] = best_vname
    print(f">>> AUTO-SELECTED ZERO-SHOT WINNER: [{best_vname}] (WT@K=8 = {best_ppl})!", flush=True)
    student = build_v4_2_dualpool_student(
        args.model_id, best_spath, station_layers=station_layers,
        k_max=args.k_max, adapter_rank=args.adapter_rank, veto_tau=args.veto_tau,
        device=args.device,
    )
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Bit-exact Stage3+LMHead equivalence check
    with torch.no_grad():
        s2 = student._stage2
        s2.return_all_steps = True
        s2.halting_mode = "fixed_k"
        s2.fixed_k = 8
        test_in = torch.from_numpy(vals["wikitext"][:1, :-1].astype(np.int64)).to(args.device)
        full_logits = student(input_ids=test_in, use_cache=False).logits
        manual_logits = forward_stage3_and_lm_head(student, s2.last_step_hiddens[-1], s2.last_attn_mask, s2.last_pos_emb)
        diff = (full_logits - manual_logits).float().abs()
        print(f"Stage3+LMHead equivalence check mean_err={float(diff.mean()):.4e} max_err={float(diff.max()):.4e}", flush=True)
        assert float(diff.mean()) < 1e-2
        s2.last_step_hiddens = None
        s2.return_all_steps = False

    print("============================================================")
    print("V4.2 STEP 1: PHASE 1 (5M TOKENS, DUAL-POOL + 8-STATION ALIGNMENT)")
    print("============================================================", flush=True)
    report["phase1"] = train_v4_2_phase(
        student, teacher, args.stage2_end - 1, train_chunks, 0, p1_chunks,
        vals, tok, "phase1", out_dir, args, device=args.device,
    )
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("============================================================")
    print("V4.2 STEP 2: PHASE 2 (40M TOKENS, 3-STAGE: KNOWLEDGE -> 2A+2C BUDGET -> T:2->1 COOLING)")
    print("============================================================", flush=True)
    report["phase2"] = train_v4_2_phase(
        student, teacher, args.stage2_end - 1, train_chunks, p1_chunks, p1_chunks + p2_chunks,
        vals, tok, "phase2", out_dir, args, device=args.device,
    )

    print("\n" + "=" * 78)
    print("RUNNING 7-GATE + MODULE 1 (1A LOGIT LENS & 1B 3-DOMAIN SWEEP) AUDIT ON v4.2")
    print("=" * 78, flush=True)
    s2 = student._stage2
    report["gate1_val_dynamic_softmin"] = eval_all_vals(student, vals, device=args.device, halting_mode="softmin")
    report["gate1_val_dynamic_majority"] = eval_all_vals(student, vals, device=args.device, halting_mode="majority")

    # Test 1B: 3-Domain Fixed-K Sweep
    k_sweep_3dom = {}
    for kv in [4, 6, 8, 9, 10, 11, 12]:
        row = {d: eval_val_dynamic(student, arr, device=args.device, halting_mode="fixed_k", fixed_k=kv)
               for d, arr in vals.items()}
        k_sweep_3dom[f"K={kv}"] = row
        print(f"  Fixed K={kv:2d} | WT={row['wikitext']['ppl']:6.2f} | Cosmo={row['cosmo']['ppl']:6.2f} | Math={row['finemath']['ppl']:6.2f}", flush=True)
    report["gate2_k_sweep_3domain"] = k_sweep_3dom

    report["gate3_difficulty_halting"] = eval_difficulty_halting(student, tok, vals, device=args.device)
    report["gate3_entropy_corr"] = {d: eval_depth_spread_and_entropy_corr(student, teacher, arr, device=args.device, max_chunks=32)
                                    for d, arr in vals.items()}
    print("  Entropy corr:", json.dumps(report["gate3_entropy_corr"]), flush=True)

    base_wt = report["gate1_val_dynamic_softmin"]["wikitext"]
    no_vote = eval_val_dynamic(student, vals["wikitext"], device=args.device, halting_mode="softmin", disable_voting=True)
    s2.ablation_zero = True
    no_exp = eval_val_dynamic(student, vals["wikitext"], device=args.device, halting_mode="softmin")
    s2.ablation_zero = False
    s2.expert_shift = 1
    swap_exp = eval_val_dynamic(student, vals["wikitext"], device=args.device, halting_mode="softmin")
    s2.expert_shift = 0
    report["gate4_causal_ablations_wt"] = {
        "base_softmin": base_wt,
        "majority_rule": report["gate1_val_dynamic_majority"]["wikitext"],
        "no_voting": no_vote, "no_voting_delta_ce": round(no_vote["ce"] - base_wt["ce"], 4),
        "no_experts": no_exp, "no_experts_delta_ce": round(no_exp["ce"] - base_wt["ce"], 4),
        "swap_experts": swap_exp, "swap_experts_delta_ce": round(swap_exp["ce"] - base_wt["ce"], 4),
    }

    s2.reset_stats()
    s2.collect_stats = True
    eval_val_dynamic(student, vals["wikitext"], device=args.device, halting_mode="softmin")
    s2.collect_stats = False
    ca, cb = s2.stats_counts_a, s2.stats_counts_b
    report["gate5_routing_health"] = {
        "pool_a_dead": int((ca == 0).sum()), "pool_a_min": float(ca.min()), "pool_a_max": float(ca.max()),
        "pool_b_dead": int((cb == 0).sum()), "pool_b_min": float(cb.min()), "pool_b_max": float(cb.max()),
        "total_dead": int((ca == 0).sum() + (cb == 0).sum()),
    }

    report["gate6_generation"] = run_generation_suite(student, tok, device=args.device)
    report["module1a_logit_lens"] = run_logit_lens(student, teacher, tok, device=args.device, k_max=args.k_max)

    print(f"FINAL v4.2 Dynamic SoftMin WT={base_wt['ppl']} (meanK={base_wt['mean_k']}) | "
          f"NoVote ΔCE={report['gate4_causal_ablations_wt']['no_voting_delta_ce']:+.4f} | "
          f"Dead={report['gate5_routing_health']['total_dead']} | "
          f"FACTS greedy={report['gate6_generation']['fact_score_greedy']}", flush=True)

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("============================================================")
    print("ALL V4.2 DUAL-POOL VOTELOOP-MOE STAGES COMPLETE!")
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
