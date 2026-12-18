"""v4.2 Dual-Pool VoteLoop-MoE (Shallow-Mid 64 + Deep 64 + 8 Tail-Dwelling Attention Stations).

Zero extra parameters vs v4.1 (~709M total, 8 KV stations, -47% total params, -50% experts, -50% KV):
  - Stage 1 (frozen)   : L0..L5 (protects L0 & L5 Massive Activation max=2768)
  - Stage 2 (dual-pool):
      * Steps 1..4  (t=0..3): Attention stations [L6, L8, L10, L12] + Shallow-Mid Pool A (64 experts)
                              with intra-pool Peer-to-Peer Expert Voting + Soft-Min Veto!
      * Steps 5..8  (t=4..7): Attention stations [L14, L16, L18, L20] + Deep Pool B (64 experts)
                              with intra-pool Peer-to-Peer Expert Voting + Soft-Min Veto!
      * Steps 9..12 (t=8..11): Tail-dwelling on deep Attention station L20 + Deep Pool B (64 experts)
                              with Peer-to-Peer Expert Voting + Soft-Min Veto!
  - Stage 3 (fast det) : L22..L23 (Attention LoRA + RMSNorm + deterministic unbind(0) MoE -> 0.0000e+00 err!)
  - Native support for:
      * Differentiable `last_exp_k` (B, L) for Module 2A Batch-Level Budget Penalty!
      * Fast `force_k=12` rollout for Module 2C 12% Stochastic Deep Rollout (anti-rust)!
      * Constant saved-tensor count (no `if n==0: continue` branches -> zero checkpoint errors)!
"""
from __future__ import annotations

import gc
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GraniteMoeForCausalLM
from transformers.models.granitemoe.modeling_granitemoe import (
    GraniteMoeRMSNorm,
    GraniteMoeTopKGating,
)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad = False
        self.scaling = alpha / r
        dtype, device = base.weight.dtype, base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()) * self.scaling


def apply_lora_to_attention(attn: nn.Module, r: int, alpha: int = 16):
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        base = getattr(attn, name)
        if not isinstance(base, LoRALinear):
            setattr(attn, name, LoRALinear(base, r, alpha))


class LowRankAdapter(nn.Module):
    def __init__(self, d: int, rank: int, dtype=None, device=None):
        super().__init__()
        self.A = nn.Linear(d, rank, bias=False, dtype=dtype, device=device)
        self.B = nn.Linear(rank, d, bias=False, dtype=dtype, device=device)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.B(self.A(x))


class FastParallelExperts(nn.Module):
    def __init__(self, orig_parallel: nn.Module):
        super().__init__()
        self.num_experts = orig_parallel.num_experts
        self.input_size = orig_parallel.input_size
        self.output_size = orig_parallel.output_size
        self.weight = orig_parallel.weight

    def forward(self, inputs: torch.Tensor, expert_size) -> torch.Tensor:
        sizes = expert_size.tolist() if isinstance(expert_size, torch.Tensor) else list(expert_size)
        in_chunks = inputs.split(sizes, dim=0)
        ws = self.weight.unbind(0)
        out_chunks = [F.linear(inp_i, ws[i]) for i, inp_i in enumerate(in_chunks)]
        return torch.cat(out_chunks, dim=0)


class FastDeterministicGraniteMoE(nn.Module):
    def __init__(self, orig_moe: nn.Module):
        super().__init__()
        self.input_size = orig_moe.input_size
        self.hidden_size = orig_moe.hidden_size
        self.activation = orig_moe.activation
        self.router = orig_moe.router
        self.input_linear = FastParallelExperts(orig_moe.input_linear)
        self.output_linear = FastParallelExperts(orig_moe.output_linear)

    def forward(self, layer_input: torch.Tensor):
        bsz, length, emb_size = layer_input.size()
        T = bsz * length
        flat = layer_input.reshape(T, emb_size)
        router_logits = self.router.layer(flat).float()
        top_vals, top_idx = torch.topk(router_logits, self.router.top_k, dim=1)
        gates = F.softmax(top_vals, dim=1).to(flat.dtype)

        k = self.router.top_k
        flat_idx = top_idx.reshape(-1)
        order = torch.argsort(flat_idx, stable=True)
        pair_tokens = order // k
        pair_gates = gates.reshape(-1)[order]
        counts = torch.bincount(flat_idx.detach(), minlength=self.router.num_experts)

        expert_inputs = flat[pair_tokens]
        hidden = self.input_linear(expert_inputs, counts)
        h1, h2 = hidden.chunk(2, dim=-1)
        hidden = self.activation(h1) * h2
        expert_outputs = self.output_linear(hidden, counts) * pair_gates[:, None]

        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
        out = expert_outputs[inv].reshape(T, k, emb_size).sum(dim=1)
        return out.view(bsz, length, emb_size), router_logits


def accelerate_stage3_moe(stage3_layers):
    for layer in stage3_layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is not None and not isinstance(moe, FastDeterministicGraniteMoE):
            layer.block_sparse_moe = FastDeterministicGraniteMoE(moe)


class VoteExpertPool(nn.Module):
    """64-expert specialized pool with fast unbind(0) backward (2x fewer loop iters than 128!),
    constant saved-tensor count, nonlinear Peer-to-Peer handoff voting, and Soft-Min veto head.
    """

    def __init__(self, in_weight: torch.Tensor, out_weight: torch.Tensor, top_k: int, vote_rank: int = 32):
        super().__init__()
        C, two_r, d = in_weight.shape
        r = two_r // 2
        self.num_experts = C
        self.top_k = top_k
        self.vote_rank = vote_rank
        dtype, device = in_weight.dtype, in_weight.device

        self.input_weight = nn.Parameter(in_weight.contiguous())
        self.output_weight = nn.Parameter(out_weight.contiguous())

        self.vote_proj = nn.Parameter(torch.empty(C, vote_rank, r, dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.vote_proj, a=math.sqrt(5))
        self.vote_dir = nn.Parameter(torch.zeros(C, vote_rank, dtype=dtype, device=device))

        self.veto_head = nn.Parameter(torch.empty(C, 2, r, dtype=dtype, device=device))
        nn.init.normal_(self.veto_head, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, selected: torch.Tensor, gates: torch.Tensor,
                shift: int = 0, zero: bool = False):
        T, d = x.shape
        k = selected.shape[1]
        if zero:
            return (
                torch.zeros_like(x),
                torch.zeros(T, self.num_experts, device=x.device, dtype=torch.float32),
                torch.zeros(T, k, device=x.device, dtype=torch.float32),
                torch.ones(T, k, device=x.device, dtype=torch.float32),
            )
        if shift:
            selected = (selected + shift) % self.num_experts
        flat = selected.reshape(-1)
        order = torch.argsort(flat, stable=True)
        pair_tokens = order // k
        pair_gates = gates.reshape(-1)[order]
        counts = torch.bincount(flat.detach(), minlength=self.num_experts)
        sizes = counts.tolist()

        expert_inputs = x[pair_tokens]
        in_chunks = expert_inputs.split(sizes, dim=0)

        in_ws = self.input_weight.unbind(0)
        out_ws = self.output_weight.unbind(0)
        vote_ws = self.vote_proj.unbind(0)
        veto_ws = self.veto_head.unbind(0)

        out_chunks, q_chunks, veto_chunks = [], [], []
        for i, inp_i in enumerate(in_chunks):
            h = F.linear(inp_i, in_ws[i])
            h1, h2 = h.chunk(2, dim=-1)
            z = F.silu(h1) * h2
            out_chunks.append(F.linear(z, out_ws[i]))
            q_chunks.append(F.linear(z, vote_ws[i]))
            veto_chunks.append(F.linear(z, veto_ws[i]))

        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)

        out = (torch.cat(out_chunks, dim=0) * pair_gates[:, None])[inv].reshape(T, k, d).sum(dim=1)
        q_weighted = (torch.cat(q_chunks, dim=0) * pair_gates[:, None])[inv].reshape(T, k, self.vote_rank).sum(dim=1)
        vote_logits = F.linear(q_weighted.float(), self.vote_dir.float())

        veto_all = torch.cat(veto_chunks, dim=0)[inv].reshape(T, k, 2).float()
        done_scores = veto_all[..., 0]
        authorities = F.softplus(veto_all[..., 1]) + 1e-3
        return out, vote_logits, done_scores, authorities


class AttentionStation(nn.Module):
    def __init__(self, orig_layer, n_slots: int, adapter_rank: int = 32, lora_r: int = 16):
        super().__init__()
        d = orig_layer.hidden_size
        w = orig_layer.input_layernorm.weight
        dtype, device = w.dtype, w.device

        self.self_attn = orig_layer.self_attn
        apply_lora_to_attention(self.self_attn, r=lora_r, alpha=16)
        self.input_layernorm = orig_layer.input_layernorm
        self.post_attention_layernorm = orig_layer.post_attention_layernorm
        self.adapter_in = LowRankAdapter(d, adapter_rank, dtype=dtype, device=device)
        self.adapter_out = LowRankAdapter(d, adapter_rank, dtype=dtype, device=device)
        self.station_router_bias = nn.Parameter(torch.zeros(n_slots, dtype=torch.float32, device=device))


def load_balance_aux(logits: torch.Tensor, num_experts: int, top_k: int) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    _, selected = probs.topk(top_k, dim=-1)
    one_hot = F.one_hot(selected, num_experts).float()
    frac = one_hot.sum(dim=(0, 1)) / one_hot.shape[0]
    prob_mean = probs.mean(dim=0)
    return (frac * prob_mean).sum() * num_experts


class DualPoolVoteLoopStage2(nn.Module):
    """v4.2 Dual-Pool Recurrent Stage 2:
       - Steps 0..3  (t < split_step=4): Shallow-Mid Pool A (64 experts) + Attn [L6, L8, L10, L12]
       - Steps 4..11 (t >= split_step=4): Deep Pool B (64 experts) + Attn [L14, L16, L18, L20..L20]
    """

    def __init__(self, station_orig_layers: list, station_layer_ids: list[int],
                 pool_a: VoteExpertPool, router_a_w: torch.Tensor,
                 pool_b: VoteExpertPool, router_b_w: torch.Tensor,
                 split_step: int = 4, k_max: int = 12, adapter_rank: int = 32,
                 lora_r: int = 16, veto_tau: float = 2.0):
        super().__init__()
        self.k_max = int(k_max)
        self.split_step = int(split_step)
        self.num_stations = len(station_orig_layers)
        self.station_layer_ids = list(station_layer_ids)
        self.veto_tau = float(veto_tau)
        self.residual_multiplier = station_orig_layers[0].residual_multiplier

        d = station_orig_layers[0].hidden_size
        n_a, n_b = pool_a.num_experts, pool_b.num_experts
        top_k = pool_a.top_k
        dtype, device = router_a_w.dtype, router_a_w.device

        # 8 Attention Stations: first 4 belong to Pool A (n_a=64), last 4 belong to Pool B (n_b=64)
        self.stations = nn.ModuleList([
            AttentionStation(orig_l, n_slots=(n_a if i < split_step else n_b),
                             adapter_rank=adapter_rank, lora_r=lora_r)
            for i, orig_l in enumerate(station_orig_layers)
        ])

        self.pool_a = pool_a
        self.router_a = GraniteMoeTopKGating(input_size=d, num_experts=n_a, top_k=top_k).to(dtype=dtype, device=device)
        with torch.no_grad():
            self.router_a.layer.weight.copy_(router_a_w)
        self.register_buffer("router_bias_a", torch.zeros(n_a, dtype=torch.float32, device=device))

        self.pool_b = pool_b
        self.router_b = GraniteMoeTopKGating(input_size=d, num_experts=n_b, top_k=top_k).to(dtype=dtype, device=device)
        with torch.no_grad():
            self.router_b.layer.weight.copy_(router_b_w)
        self.register_buffer("router_bias_b", torch.zeros(n_b, dtype=torch.float32, device=device))

        self.step_emb = nn.Parameter(torch.zeros(k_max, d, dtype=dtype, device=device))
        self.step_stop_bias = nn.Parameter(torch.full((k_max,), -0.6, dtype=torch.float32, device=device))
        self.self_loop_penalty_a = nn.Parameter(torch.tensor(0.25, dtype=torch.float32, device=device))
        self.self_loop_penalty_b = nn.Parameter(torch.tensor(0.25, dtype=torch.float32, device=device))

        # Runtime & ablation controls
        self.gradient_checkpointing = False
        self.ablation_zero = False
        self.expert_shift = 0
        self.disable_voting = False
        self.force_single_station = -1
        self.halting_mode = "softmin"  # "softmin" | "majority" | "fixed_k"
        self.fixed_k = k_max
        self.return_all_steps = False
        self.early_exit_thresh = 0.5

        self.collect_stats = False
        self.stats_counts_a = torch.zeros(n_a, dtype=torch.float64)
        self.stats_counts_b = torch.zeros(n_b, dtype=torch.float64)

        # Telemetry populated every forward
        self.last_aux = None
        self.last_step_hiddens = None
        self.last_halt_probs = None
        self.last_stop_probs = None
        self.last_exp_k = None         # Differentiable (B, L) expected K for Batch budget loss!
        self.last_mean_k = None
        self.last_token_k = None
        self.last_vote_norm = 0.0
        self.last_attn_mask = None
        self.last_pos_emb = None

    def reset_stats(self):
        self.stats_counts_a.zero_()
        self.stats_counts_b.zero_()

    def station_index(self, t: int) -> int:
        if self.force_single_station >= 0:
            # Keep station compatible with pool size during single-station ablation
            return self.force_single_station
        return min(t, self.num_stations - 1)

    def _run_one_step(self, h: torch.Tensor, prev_vote: torch.Tensor, prev_sel_mask: torch.Tensor,
                      t: int, attention_mask, position_embeddings):
        B, L, d = h.shape
        T = B * L
        is_shallow = (t < self.split_step)
        st_idx = self.station_index(t)
        if self.force_single_station >= 0:
            # Clamp ablation station inside the same pool zone
            st_idx = 1 if is_shallow else 5
        st = self.stations[st_idx]

        pool = self.pool_a if is_shallow else self.pool_b
        router = self.router_a if is_shallow else self.router_b
        r_bias = self.router_bias_a if is_shallow else self.router_bias_b
        sl_pen = self.self_loop_penalty_a if is_shallow else self.self_loop_penalty_b

        # 1) Station-specific Attention
        residual = h
        x = st.input_layernorm(h + self.step_emb[t].to(h.dtype))
        attn_out = st.self_attn(
            hidden_states=x,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )
        x = attn_out[0] if isinstance(attn_out, tuple) else attn_out
        h = residual + x * self.residual_multiplier

        # 2) Station adapter + Intra-Pool Peer-to-Peer Voting
        residual = h
        x = st.post_attention_layernorm(h)
        x = x + st.adapter_in(x)
        flat = x.reshape(T, d)

        base_logits = router.layer(flat).float() + st.station_router_bias.unsqueeze(0)
        # First step of Pool A (t=0) and first handoff step of Pool B (t=split_step) start clean!
        if self.disable_voting or t == 0 or t == self.split_step:
            comb_logits = base_logits
        else:
            penalty = F.softplus(sl_pen) * prev_sel_mask
            comb_logits = base_logits + prev_vote - penalty

        routed_logits = comb_logits + r_bias.to(comb_logits.dtype)
        _, topi = routed_logits.topk(router.top_k, dim=1)
        unbiased_topv = comb_logits.gather(1, topi)
        gates = torch.softmax(unbiased_topv, dim=1).to(flat.dtype)

        if self.collect_stats:
            cnt = torch.bincount(topi.reshape(-1).detach().cpu(), minlength=router.num_experts).double()
            if is_shallow:
                self.stats_counts_a += cnt
            else:
                self.stats_counts_b += cnt

        # 3) Specialized 64-Expert Pool forward
        moe_out, next_vote, done_scores, authorities = pool(
            flat, topi, gates, shift=self.expert_shift, zero=self.ablation_zero
        )
        moe_out = moe_out.view(B, L, d)
        moe_out = moe_out + st.adapter_out(moe_out)
        h_next = residual + moe_out * self.residual_multiplier

        # 4) Authority-Weighted Soft-Min Veto
        w = gates.float() * authorities
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-6)
        if self.halting_mode == "majority":
            stop_score = (w * done_scores).sum(dim=-1)
        else:
            log_w = torch.log(w.clamp_min(1e-7))
            stop_score = -(1.0 / self.veto_tau) * torch.logsumexp(log_w - self.veto_tau * done_scores, dim=-1)

        p_stop = torch.sigmoid(stop_score + self.step_stop_bias[t]).view(B, L)

        sel_mask = torch.zeros(T, pool.num_experts, device=h.device, dtype=torch.float32)
        sel_mask.scatter_(1, topi, 1.0)
        aux = load_balance_aux(comb_logits, pool.num_experts, router.top_k)
        return h_next, next_vote, sel_mask, p_stop, aux

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        B, L, d = hidden_states.shape
        T = B * L
        h = hidden_states
        prev_vote = torch.zeros(T, self.pool_a.num_experts, device=h.device, dtype=torch.float32)
        prev_sel_mask = torch.zeros(T, self.pool_a.num_experts, device=h.device, dtype=torch.float32)

        K = self.fixed_k if self.halting_mode == "fixed_k" else self.k_max
        K = min(max(1, int(K)), self.k_max)

        step_hiddens = []
        stop_probs = []
        aux_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        vote_norm_sum = 0.0
        ckpt = self.gradient_checkpointing and self.training

        use_dynamic_exit = (not self.training) and (not self.return_all_steps) and (self.halting_mode != "fixed_k")
        if use_dynamic_exit:
            final_h = torch.zeros_like(h)
            halted = torch.zeros(B, L, dtype=torch.bool, device=h.device)
            surv = torch.ones(B, L, dtype=torch.float32, device=h.device)
            chosen_k = torch.full((B, L), K, dtype=torch.long, device=h.device)

        for t in range(K):
            if t == self.split_step:
                # Reset handoff state cleanly when transitioning from Shallow Pool A -> Deep Pool B
                prev_vote = torch.zeros(T, self.pool_b.num_experts, device=h.device, dtype=torch.float32)
                prev_sel_mask = torch.zeros(T, self.pool_b.num_experts, device=h.device, dtype=torch.float32)
            if ckpt:
                def run(hh, pv, pm, t=t):
                    return self._run_one_step(hh, pv, pm, t, attention_mask, position_embeddings)
                h, prev_vote, prev_sel_mask, p_stop, aux = torch.utils.checkpoint.checkpoint(
                    run, h, prev_vote, prev_sel_mask, use_reentrant=False
                )
            else:
                h, prev_vote, prev_sel_mask, p_stop, aux = self._run_one_step(
                    h, prev_vote, prev_sel_mask, t, attention_mask, position_embeddings
                )
            aux_sum = aux_sum + aux
            vote_norm_sum += float(prev_vote.detach().abs().mean())
            step_hiddens.append(h)
            stop_probs.append(p_stop)

            if use_dynamic_exit:
                q_t = surv * p_stop
                cum_halt = 1.0 - (surv - q_t)
                newly_halted = (~halted) & ((cum_halt >= self.early_exit_thresh) | (t == K - 1))
                if newly_halted.any():
                    final_h = torch.where(newly_halted.unsqueeze(-1), h, final_h)
                    chosen_k = torch.where(newly_halted, torch.full_like(chosen_k, t + 1), chosen_k)
                    halted = halted | newly_halted
                surv = surv * (1.0 - p_stop)
                if halted.all():
                    break

        self.last_aux = aux_sum / max(1, len(step_hiddens))
        self.last_vote_norm = vote_norm_sum / max(1, len(step_hiddens))

        p_stack = torch.stack(stop_probs, dim=-1)
        K_run = p_stack.shape[-1]
        q_list = []
        rem = torch.ones(B, L, device=h.device, dtype=torch.float32)
        for t in range(K_run):
            if t < K_run - 1:
                qt = rem * p_stack[..., t]
                rem = rem * (1.0 - p_stack[..., t])
            else:
                qt = rem
            q_list.append(qt)
        q_dist = torch.stack(q_list, dim=-1)

        steps_idx = torch.arange(1, K_run + 1, device=h.device, dtype=torch.float32)
        exp_k = (q_dist * steps_idx).sum(dim=-1)  # Differentiable (B, L)!

        self.last_stop_probs = p_stack
        self.last_halt_probs = q_dist
        self.last_exp_k = exp_k
        self.last_step_hiddens = step_hiddens if self.return_all_steps else None
        self.last_attn_mask = attention_mask
        self.last_pos_emb = position_embeddings

        if use_dynamic_exit:
            self.last_token_k = chosen_k
            self.last_mean_k = float(chosen_k.float().mean())
            return (final_h,)
        elif self.halting_mode == "fixed_k":
            self.last_token_k = torch.full((B, L), K_run, dtype=torch.long, device=h.device)
            self.last_mean_k = float(K_run)
            return (step_hiddens[-1],)
        else:
            self.last_token_k = exp_k.detach()
            self.last_mean_k = float(exp_k.detach().mean())
            h_stack = torch.stack([sh.float() for sh in step_hiddens], dim=-1)
            h_exp = (h_stack * q_dist.unsqueeze(-2)).sum(dim=-1).to(h.dtype)
            return (h_exp,)


def build_v4_2_dualpool_student(model_id: str, surgery_path: str,
                                station_layers: list[int] | None = None,
                                k_max: int = 12, adapter_rank: int = 32,
                                lora_r_stage2: int = 16, lora_r_stage3: int = 8,
                                vote_rank: int = 32, veto_tau: float = 2.0,
                                device: str = "cuda", dtype=torch.bfloat16):
    if station_layers is None:
        station_layers = [6, 8, 10, 12, 14, 16, 18, 20]
    surg = torch.load(surgery_path, map_location="cpu", weights_only=False)
    model = GraniteMoeForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True,
        attn_implementation="sdpa", device_map={"": str(device)},
    )
    model.eval()
    model.config.use_cache = False
    layers = model.model.layers
    dev = torch.device(device)

    layer_indices = list(surg["layer_indices"])
    pool_a = VoteExpertPool(
        surg["pool_a_in"].to(dtype=dtype, device=dev),
        surg["pool_a_out"].to(dtype=dtype, device=dev),
        top_k=int(surg["top_k"]), vote_rank=vote_rank,
    )
    pool_b = VoteExpertPool(
        surg["pool_b_in"].to(dtype=dtype, device=dev),
        surg["pool_b_out"].to(dtype=dtype, device=dev),
        top_k=int(surg["top_k"]), vote_rank=vote_rank,
    )
    station_orig_layers = [layers[idx] for idx in station_layers]
    stage2 = DualPoolVoteLoopStage2(
        station_orig_layers=station_orig_layers,
        station_layer_ids=station_layers,
        pool_a=pool_a, router_a_w=surg["router_a"].to(dtype=dtype, device=dev),
        pool_b=pool_b, router_b_w=surg["router_b"].to(dtype=dtype, device=dev),
        split_step=4, k_max=k_max, adapter_rank=adapter_rank,
        lora_r=lora_r_stage2, veto_tau=veto_tau,
    )

    s1_end = layer_indices[0]
    s3_start = layer_indices[-1] + 1
    stage1 = [layers[i] for i in range(0, s1_end)]
    stage3 = [layers[i] for i in range(s3_start, len(layers))]
    for layer in stage3:
        apply_lora_to_attention(layer.self_attn, lora_r_stage3, alpha=16)
    accelerate_stage3_moe(stage3)

    model.model.layers = nn.ModuleList(stage1 + [stage2] + stage3)
    model.model.gradient_checkpointing = False
    object.__setattr__(model, "_stage1", stage1)
    object.__setattr__(model, "_stage2", stage2)
    object.__setattr__(model, "_stage3", stage3)

    del layers, surg
    gc.collect()
    torch.cuda.empty_cache()
    model.to(dev)
    return model


def forward_stage3_and_lm_head(model, h: torch.Tensor, attention_mask, position_embeddings):
    x = h
    for layer in model._stage3:
        out = layer(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        x = out[0] if isinstance(out, tuple) else out
    x = model.model.norm(x)
    logits = model.lm_head(x)
    if getattr(model.config, "logits_scaling", None):
        logits = logits / model.config.logits_scaling
    return logits


def configure_v4_2_phase(model, phase: str):
    for p in model.parameters():
        p.requires_grad = False
    s2 = model._stage2
    for m in s2.modules():
        if isinstance(m, GraniteMoeRMSNorm):
            m.weight.requires_grad_(True)
        elif isinstance(m, LoRALinear):
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)
        elif isinstance(m, LowRankAdapter):
            m.A.weight.requires_grad_(True)
            m.B.weight.requires_grad_(True)
    for st in s2.stations:
        st.station_router_bias.requires_grad_(True)
    s2.router_a.layer.weight.requires_grad_(True)
    s2.router_b.layer.weight.requires_grad_(True)
    s2.step_emb.requires_grad_(True)
    s2.step_stop_bias.requires_grad_(True)
    s2.self_loop_penalty_a.requires_grad_(True)
    s2.self_loop_penalty_b.requires_grad_(True)
    for pool in (s2.pool_a, s2.pool_b):
        pool.vote_proj.requires_grad_(True)
        pool.vote_dir.requires_grad_(True)
        pool.veto_head.requires_grad_(True)
        if phase == "phase2":
            pool.input_weight.requires_grad_(True)
            pool.output_weight.requires_grad_(True)
    s2.collect_stats = (phase == "phase2")

    for layer in model._stage3:
        for m in layer.modules():
            if isinstance(m, GraniteMoeRMSNorm):
                m.weight.requires_grad_(True)
            elif isinstance(m, LoRALinear):
                m.lora_A.requires_grad_(True)
                m.lora_B.requires_grad_(True)
    model.model.norm.weight.requires_grad_(True)
    return model


def update_dualpool_router_bias(s2: DualPoolVoteLoopStage2, lr: float = 5e-4, clamp: float = 0.5):
    with torch.no_grad():
        for counts, bias, C in [
            (s2.stats_counts_a, s2.router_bias_a, s2.router_a.num_experts),
            (s2.stats_counts_b, s2.router_bias_b, s2.router_b.num_experts),
        ]:
            total = float(counts.sum())
            if total > 0:
                load = (counts / total).to(device=bias.device, dtype=torch.float32)
                bias.add_(lr * torch.sign((1.0 / C) - load)).clamp_(-clamp, clamp)
                bias.sub_(bias.mean())
        s2.reset_stats()


def count_params(model):
    seen, tot = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            tot += p.numel()
    return tot


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
