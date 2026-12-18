#!/usr/bin/env python3
"""Regenerate the two mechanism figures from the released CSV/JSON artifacts."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
RESULTS = ROOT / "results"

COLORS = {42: "#4C72B0", 43: "#DD8452", 44: "#2A9D8F"}
LW = {42: 1.7, 43: 1.7, 44: 3.0}
DOMAINS = [
    ("cosmo", "Cosmopedia-v2"),
    ("finemath", "FineMath-4plus"),
    ("wikitext", "WikiText-103"),
]

D = defaultdict(dict)
with open(RESULTS / "v42_k_distribution.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        D[(int(row["seed"]), row["domain"])][int(row["K"])] = float(row["prob"])

mech = {
    seed: json.loads((RESULTS / "mechanism" / f"v42_mechanism_seed{seed}.json").read_text(encoding="utf-8"))
    for seed in (42, 43, 44)
}

# Figure 1: K distribution
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), sharey=True)
for ax, (dom, title) in zip(axes, DOMAINS):
    for seed in (42, 43, 44):
        ax.plot(
            range(8, 13), [D[(seed, dom)][k] * 100 for k in range(8, 13)],
            marker="o", ms=4, color=COLORS[seed], lw=LW[seed], label=f"seed {seed}",
        )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("K")
    ax.set_xticks(range(8, 13))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25, linestyle=":")
axes[0].set_ylabel("tokens (%)")
axes[-1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(PAPER / "fig_kdist.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 2: conditional stop probability
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), sharey=True)
for ax, (dom, title) in zip(axes, DOMAINS):
    for seed in (42, 43, 44):
        vals = np.array(mech[seed]["domains"][dom]["p_stop_mean_by_step"])
        ax.plot(
            range(1, 13), vals, marker="o", ms=3.5,
            color=COLORS[seed], lw=LW[seed], label=f"seed {seed}",
        )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("K")
    ax.set_xticks(range(1, 13, 2))
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25, linestyle=":")
axes[0].set_ylabel("p_stop (conditional hazard)")
axes[-1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(PAPER / "fig_stopprob.pdf", bbox_inches="tight")
plt.close(fig)

print("Wrote paper/fig_kdist.pdf and paper/fig_stopprob.pdf")
