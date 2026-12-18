"""v4.2 Dual-Pool (Shallow-Mid 64 + Deep 64) Procrustes Surgery for Granite-3.1-1B-A400M.

Eliminates shallow-vs-deep expert memory interference at ZERO extra parameter cost:
  - Pool A (Shallow-Mid, 64 experts): merges L6..L13 (8 layers x 32 = 256 experts -> 64), ref L9
  - Pool B (Deep Reasoning, 64 experts): merges L14..L21 (8 layers x 32 = 256 experts -> 64), ref L17
  - Applies Hungarian inner-SwiGLU neuron alignment + Frobenius norm restoration (gamma=0.75)
  - Saves BOTH `surgery_dualpool_procrustes.pt` and `surgery_dualpool_raw.pt` so v4.2 can measure
    zero-shot WT@K=8 for both and compare directly against v4.1 Single-Pool (713 / 1028)!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from transformers import GraniteMoeForCausalLM


def collect_layer_inputs_and_counts(model, calib_tokens: np.ndarray, layer_indices: list[int], device: str = "cuda"):
    idx_of = {l: i for i, l in enumerate(layer_indices)}
    E = model.config.num_local_experts
    counts = torch.zeros(len(layer_indices), E, dtype=torch.float64)
    paired_X = {l: [] for l in layer_indices}
    capture_flag = [False]
    handles = []

    def make_hook(l):
        def hook(mod, args):
            x = args[0]
            with torch.no_grad():
                flat = x.reshape(-1, x.shape[-1])
                logits = mod.router.layer(flat).float()
                _, topi = logits.topk(mod.router.top_k, dim=1)
                counts[idx_of[l]] += torch.bincount(topi.reshape(-1).cpu(), minlength=E).double()
                if capture_flag[0]:
                    paired_X[l].append(flat[::16].detach().cpu().float())
        return hook

    for l in layer_indices:
        handles.append(model.model.layers[l].block_sparse_moe.register_forward_pre_hook(make_hook(l)))

    bs = 8
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(calib_tokens), bs):
            capture_flag[0] = (i < 64)
            ids = torch.from_numpy(calib_tokens[i: i + bs].astype(np.int64)).to(device)
            model.model(input_ids=ids, use_cache=False)
    for h in handles:
        h.remove()
    paired_X = {l: torch.cat(v, dim=0) for l, v in paired_X.items()}
    print(f"Collected paired X_l ({paired_X[layer_indices[0]].shape[0]} tokens/layer) in {time.time()-t0:.1f}s", flush=True)
    return counts, paired_X


def compute_procrustes_rotations(paired_X: dict[int, torch.Tensor], zone_layers: list[int], ref_layer: int):
    X_ref = paired_X[ref_layer].float()
    Q_map = {}
    metrics = {}
    for l in zone_layers:
        X_l = paired_X[l].float()
        cos_before = float(F.cosine_similarity(X_l, X_ref, dim=-1).mean())
        if l == ref_layer:
            Q = torch.eye(X_ref.shape[-1], dtype=torch.float32)
        else:
            M = X_ref.T @ X_l
            U, _, Vh = torch.linalg.svd(M, full_matrices=True)
            Q = U @ Vh
        X_aligned = X_l @ Q.T
        cos_after = float(F.cosine_similarity(X_aligned, X_ref, dim=-1).mean())
        Q_map[l] = Q
        metrics[str(l)] = {"cos_before": round(cos_before, 4), "cos_after": round(cos_after, 4)}
    mb = float(np.mean([v["cos_before"] for v in metrics.values()]))
    ma = float(np.mean([v["cos_after"] for v in metrics.values()]))
    print(f"  Zone {zone_layers[0]}..{zone_layers[-1]} (ref=L{ref_layer}): mean cos {mb:.4f} -> {ma:.4f}", flush=True)
    return Q_map, metrics, mb, ma


def compute_aligned_fingerprints(model, zone_layers: list[int], X_probe: torch.Tensor,
                                 Q_map: dict[int, torch.Tensor] | None, device: str = "cuda"):
    X = X_probe.to(device=device, dtype=torch.float32)
    Hs, Ys = [], []
    with torch.no_grad():
        for l in zone_layers:
            moe = model.model.layers[l].block_sparse_moe
            Wi = moe.input_linear.weight.float()
            Wo = moe.output_linear.weight.float()
            r = Wi.shape[1] // 2
            Wg, Wu = Wi[:, :r, :], Wi[:, r:, :]
            if Q_map is not None:
                Q = Q_map[l].to(device=device, dtype=torch.float32)
                Wg = torch.einsum("erd,kd->erk", Wg, Q)
                Wu = torch.einsum("erd,kd->erk", Wu, Q)
                Wo = torch.einsum("kd,edr->ekr", Q, Wo)
            gate = torch.einsum("nd,erd->enr", X, Wg)
            up = torch.einsum("nd,erd->enr", X, Wu)
            H = F.silu(gate) * up
            Y = torch.einsum("enr,edr->end", H, Wo)
            Hs.append(H.cpu())
            Ys.append(Y.cpu())
    return torch.cat(Hs, dim=0), torch.cat(Ys, dim=0)


def balanced_agglomerative(Y_all: torch.Tensor, n_clusters: int):
    M = Y_all.shape[0]
    target = M // n_clusters
    flat = F.normalize(Y_all.reshape(M, -1).float(), dim=-1)
    S = np.clip((flat @ flat.T).numpy().astype(np.float64), -1.0, 1.0)
    mean_pair = float(S[~np.eye(M, dtype=bool)].mean())

    D = np.clip(1.0 - S, 0.0, 2.0)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    raw = fcluster(Z, t=n_clusters, criterion="maxclust") - 1
    clusters = [list(np.where(raw == c)[0]) for c in range(raw.max() + 1) if np.any(raw == c)]

    while len(clusters) < n_clusters:
        big = max(range(len(clusters)), key=lambda i: len(clusters[i]))
        mem = clusters[big]
        sub = S[np.ix_(mem, mem)].copy()
        np.fill_diagonal(sub, np.nan)
        rem = mem[int(np.argmin(np.nanmean(sub, axis=1)))]
        clusters[big] = [x for x in mem if x != rem]
        clusters.append([rem])
    while len(clusters) > n_clusters:
        order = sorted(range(len(clusters)), key=lambda i: len(clusters[i]))
        clusters[order[0]] = clusters[order[0]] + clusters[order[1]]
        clusters.pop(order[1])

    for _ in range(30000):
        over = [i for i, c in enumerate(clusters) if len(c) > target]
        under = [i for i, c in enumerate(clusters) if len(c) < target]
        if not over:
            break
        ci = over[0]
        mem = clusters[ci]
        sub = S[np.ix_(mem, mem)].copy()
        np.fill_diagonal(sub, np.nan)
        rem = mem[int(np.argmin(np.nanmean(sub, axis=1)))]
        best_j = max(under, key=lambda j: float(np.mean(S[rem, clusters[j]])))
        clusters[ci] = [x for x in mem if x != rem]
        clusters[best_j].append(rem)

    labels = np.empty(M, dtype=np.int64)
    intra = []
    for c, mem in enumerate(clusters):
        labels[mem] = c
        if len(mem) > 1:
            sub = S[np.ix_(mem, mem)]
            intra.append(float(sub[~np.eye(len(mem), dtype=bool)].mean()))
    return labels, mean_pair, float(np.mean(intra)) if intra else 0.0


def corr_matrix(Ha: torch.Tensor, Hb: torch.Tensor) -> torch.Tensor:
    A = Ha.float() - Ha.float().mean(0, keepdim=True)
    B = Hb.float() - Hb.float().mean(0, keepdim=True)
    A = A / (A.pow(2).sum(0, keepdim=True).sqrt() + 1e-6)
    B = B / (B.pow(2).sum(0, keepdim=True).sqrt() + 1e-6)
    return torch.nan_to_num(A.T @ B, nan=0.0, posinf=0.0, neginf=0.0)


def merge_zone_pool(model, zone_layers: list[int], labels: np.ndarray, freqs: np.ndarray,
                    H_all: torch.Tensor, Q_map: dict[int, torch.Tensor] | None,
                    n_slots: int, gamma: float = 0.75):
    E = model.config.num_local_experts
    r = model.config.intermediate_size
    d = model.config.hidden_size
    M = len(zone_layers) * E
    meta = [(zone_layers[i // E], i % E) for i in range(M)]

    members = [[] for _ in range(n_slots)]
    for i in range(M):
        members[int(labels[i])].append(i)
    anchors = [max(mem, key=lambda idx: float(freqs[idx])) for mem in members]

    perms = {}
    ident = torch.arange(r, dtype=torch.long)
    for c in range(n_slots):
        a = anchors[c]
        for gi in members[c]:
            if gi == a:
                perms[gi] = ident
            else:
                C = corr_matrix(H_all[a], H_all[gi])
                _, col = linear_sum_assignment(-C.numpy())
                perms[gi] = torch.as_tensor(col, dtype=torch.long)

    pool_gate = torch.zeros(n_slots, r, d, dtype=torch.float32)
    pool_up = torch.zeros(n_slots, r, d, dtype=torch.float32)
    pool_out = torch.zeros(n_slots, d, r, dtype=torch.float32)
    router_centroid = torch.zeros(n_slots, d, dtype=torch.float32)
    r_wsum = torch.zeros(n_slots, dtype=torch.float32)

    for c in range(n_slots):
        mem = members[c]
        ws = np.array([max(0.0, float(freqs[i])) for i in mem], dtype=np.float64)
        ws = ws / ws.sum() if ws.sum() > 0 else np.ones(len(mem), dtype=np.float64) / len(mem)

        g_acc = torch.zeros(r, d, dtype=torch.float32)
        u_acc = torch.zeros(r, d, dtype=torch.float32)
        o_acc = torch.zeros(d, r, dtype=torch.float32)
        g_nt, u_nt, o_nt = 0.0, 0.0, 0.0

        for w, gi in zip(ws, mem):
            l, e = meta[gi]
            moe = model.model.layers[l].block_sparse_moe
            Wi = moe.input_linear.weight[e].detach().cpu().float()
            Wo = moe.output_linear.weight[e].detach().cpu().float()
            rw = moe.router.layer.weight[e].detach().cpu().float()
            gate, up, out = Wi[:r], Wi[r:], Wo
            if Q_map is not None:
                Q = Q_map[l]
                gate = gate @ Q.T
                up = up @ Q.T
                out = Q @ out
                rw = Q @ rw
            p = perms[gi]
            if p is not ident:
                gate = gate.index_select(0, p)
                up = up.index_select(0, p)
                out = out.index_select(1, p)
            wf = float(w)
            g_acc += gate * wf
            u_acc += up * wf
            o_acc += out * wf
            g_nt += wf * float(gate.norm())
            u_nt += wf * float(up.norm())
            o_nt += wf * float(out.norm())
            router_centroid[c] += rw * wf
            r_wsum[c] += wf

        if gamma > 0.0:
            g_acc *= (g_nt / max(float(g_acc.norm()), 1e-8)) ** gamma
            u_acc *= (u_nt / max(float(u_acc.norm()), 1e-8)) ** gamma
            o_acc *= (o_nt / max(float(o_acc.norm()), 1e-8)) ** gamma

        pool_gate[c] = g_acc
        pool_up[c] = u_acc
        pool_out[c] = o_acc

    router_centroid /= r_wsum.clamp_min(1e-8)[:, None]
    pool_in = torch.cat([pool_gate, pool_up], dim=1).to(torch.bfloat16)
    return pool_in, pool_out.to(torch.bfloat16), router_centroid.to(torch.bfloat16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="ibm-granite/granite-3.1-1b-a400m-base")
    p.add_argument("--data_dir", type=str, default="/root/autodl-tmp/moe_v3/data")
    p.add_argument("--out_dir", type=str, default="/root/autodl-tmp/moe_v4_2/surgeries")
    p.add_argument("--n_slots_each", type=int, default=64)
    p.add_argument("--gamma", type=float, default=0.75)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_a_layers = list(range(6, 14))   # L6..L13 -> ref L9
    pool_b_layers = list(range(14, 22))  # L14..L21 -> ref L17
    all_layers = pool_a_layers + pool_b_layers
    ref_a, ref_b = 9, 17
    calib = np.load(Path(args.data_dir) / "calib.npy")

    print(f"Loading Teacher {args.model_id} for Dual-Pool Surgery (PoolA L6..13 + PoolB L14..21)...", flush=True)
    model = GraniteMoeForCausalLM.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa", device_map={"": args.device},
    )
    model.eval()
    model.config.use_cache = False

    counts, paired_X = collect_layer_inputs_and_counts(model, calib, all_layers, device=args.device)
    Q_a, met_a, mb_a, ma_a = compute_procrustes_rotations(paired_X, pool_a_layers, ref_a)
    Q_b, met_b, mb_b, ma_b = compute_procrustes_rotations(paired_X, pool_b_layers, ref_b)

    rng = np.random.default_rng(42)
    idx_a = np.sort(rng.choice(paired_X[ref_a].shape[0], size=min(256, paired_X[ref_a].shape[0]), replace=False))
    idx_b = np.sort(rng.choice(paired_X[ref_b].shape[0], size=min(256, paired_X[ref_b].shape[0]), replace=False))
    X_probe_a = paired_X[ref_a][idx_a]
    X_probe_b = paired_X[ref_b][idx_b]
    freqs_a = counts[: len(pool_a_layers)].numpy().reshape(-1)
    freqs_b = counts[len(pool_a_layers):].numpy().reshape(-1)

    summary = {
        "pool_a_layers": pool_a_layers, "ref_a": ref_a, "cos_a_before": round(mb_a, 4), "cos_a_after": round(ma_a, 4),
        "pool_b_layers": pool_b_layers, "ref_b": ref_b, "cos_b_before": round(mb_b, 4), "cos_b_after": round(ma_b, 4),
        "n_slots_each": args.n_slots_each, "gamma": args.gamma, "variants": {},
    }

    for vname, qa, qb in [("procrustes", Q_a, Q_b), ("raw", None, None)]:
        print(f"\n=== Merging Dual-Pool (64+64): {vname} (gamma={args.gamma}) ===", flush=True)
        Ha, Ya = compute_aligned_fingerprints(model, pool_a_layers, X_probe_a, qa, device=args.device)
        la, pa_cos, ia_cos = balanced_agglomerative(Ya, n_clusters=args.n_slots_each)
        pa_in, pa_out, pa_rw = merge_zone_pool(model, pool_a_layers, la, freqs_a, Ha, qa, args.n_slots_each, args.gamma)

        Hb, Yb = compute_aligned_fingerprints(model, pool_b_layers, X_probe_b, qb, device=args.device)
        lb, pb_cos, ib_cos = balanced_agglomerative(Yb, n_clusters=args.n_slots_each)
        pb_in, pb_out, pb_rw = merge_zone_pool(model, pool_b_layers, lb, freqs_b, Hb, qb, args.n_slots_each, args.gamma)

        out_path = out_dir / f"surgery_dualpool_{vname}.pt"
        torch.save({
            "variant": vname,
            "layer_indices": all_layers,
            "pool_a_layers": pool_a_layers, "ref_a": ref_a,
            "pool_b_layers": pool_b_layers, "ref_b": ref_b,
            "n_slots_each": args.n_slots_each,
            "top_k": int(model.config.num_experts_per_tok),
            "gamma": args.gamma,
            "pool_a_in": pa_in, "pool_a_out": pa_out, "router_a": pa_rw,
            "pool_b_in": pb_in, "pool_b_out": pb_out, "router_b": pb_rw,
        }, out_path)
        summary["variants"][vname] = {
            "pool_a_pair_cos": round(pa_cos, 4), "pool_a_intra_cos": round(ia_cos, 4),
            "pool_b_pair_cos": round(pb_cos, 4), "pool_b_intra_cos": round(ib_cos, 4),
            "path": str(out_path),
        }
        print(f"  [{vname}] PoolA intra={ia_cos:.4f} | PoolB intra={ib_cos:.4f} -> saved {out_path}", flush=True)

    (out_dir / "surgery_v4_2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nDONE surgery_dualpool_v4_2!", flush=True)


if __name__ == "__main__":
    main()
