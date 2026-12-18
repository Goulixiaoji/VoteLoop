# VoteLoop — v4.2 mechanism study

Public repository for the Chinese and English manuscripts and reproducibility artifacts of the
**VoteLoop-MoE v4.2 mechanism study**.

## Paper

- [English submission-final manuscript (PDF)](paper/voteloop_v4_2_mechanism_final_en.pdf)
- [English LaTeX source](paper/voteloop_v4_2_mechanism_final_en.tex)
- [Chinese final manuscript (PDF)](paper/voteloop_v4_2_mechanism_final.pdf)
- [Chinese LaTeX source](paper/voteloop_v4_2_mechanism_final.tex)
- Figures: [K distribution](paper/fig_kdist.pdf), [conditional stop probability](paper/fig_stopprob.pdf), [training dynamics](paper/fig_training_dynamics.pdf)

The final manuscripts use the official TMLR LaTeX style in anonymous submission
mode (`paper/tmlr.sty`, `paper/tmlr.bst`, `paper/voteloop.bib`). To build them
from `paper/`, run `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` for the English
version, or `xelatex`, `bibtex`, `xelatex`, `xelatex` for the Chinese version.

The paper is a **diagnostic study**, not an efficiency claim. Its main scope is:

- where the v4.2 stopper actually stops (K concentrated at 9–10);
- what inference-time no-voting does to CE and depth;
- how dynamic K compares with fixed K=8/9 under paired evaluation;
- what the actual-K vs teacher-entropy correlation does and does not show.

It does **not** include v4.3, E1/E2 bridge, full fine-tune, budget-conditioned
training, depth dropout, or an external architecture comparison.

## Repository layout

```text
paper/                      Chinese and English final PDF/LaTeX, TMLR style files, bibliography, figures, dataset manifest
code/training/              v4.2 model, surgery, data builders, training script
code/analysis/              stopping/K analysis, fixed-K/no-vote controls, figures
results/reports/            final report_v4_2.json for seeds 42/43/44
results/mechanism/          complete stop/K distributions and actual-K correlations
results/paired/             dynamic vs fixed-K=8/9 paired-CE results
results/no_vote_fixedK/     no-voting at fixed K=9 control
results/bench/              independent v4.2 cost-audit benchmark data
dataset_manifest.json       model/data revisions and derived-array SHA256 hashes
```

## Reproducibility notes

### Model and data

- Model/tokenizer: `ibm-granite/granite-3.1-1b-a400m-base`
  at revision `408b6e90baab8cf24f4aa9f8e19703ffa0a53b29`.
- Datasets, configs, and revisions are recorded in `paper/dataset_manifest.json`.
- The tokenized arrays used in the study are **not** committed here. Rebuild them
  with `prepare_data_v3.py` and `prepare_data_v4_2.py` from the pinned dataset
  revisions, then compare the resulting arrays against the SHA256 values in the
  manifest.

### Training (Protocol V, logit-only)

The paper uses 45M tokens, Phase1 5M + Phase2 40M, seeds 42/43/44:

```bash
python train_logitonly_v4_2.py \
  --seed 42 \
  --logit_only \
  --train_npy /path/to/train_chunks_45m.npy \
  --v3_data_dir /path/to/val_data
```

The default paths inside the scripts point to the original AutoDL workspace;
override them for a local reproduction.

### Analysis

From `code/analysis/`, after a checkpoint is available:

```bash
python analyze_v42_mechanism.py --seeds 42 43 44
python paired_dynamic_fixed.py --seeds 42 43 44
python no_vote_fixed_control.py --seeds 42 43 44
python make_mechanism_figures.py
```

The analysis scripts load the model from `code/training/` relative to their own
location and default to checkpoints/report paths from the original workspace.
The released JSON/CSV files in `results/` are the artifacts from the three-seed run.

### Figure regeneration

`make_mechanism_figures.py` reads `results/v42_k_distribution.csv` and
`results/mechanism/*.json`, then writes the stopping/K PDF figures into `paper/`.
The training-dynamics figure is generated separately from the Phase-2 validation
logs.

## Environment

The recorded run used Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8,
Transformers 4.52.4, Tokenizers 0.21.4, Datasets 3.6.0, NumPy 2.3.2, and
Matplotlib 3.10.5 on RTX 4090D. Exact core versions are in `requirements.txt`.

## Known boundaries

- Only three training seeds; depth behavior varies considerably across seeds.
- The main K distribution comes from the final dynamic report. The analysis JSON
  reconstructs chosen K from the complete 12-step stop distribution; meanK differs
  by less than 0.01.
- Reported confidence intervals are sequence-cluster bootstrap intervals for a
  fixed checkpoint. They do not include training-seed uncertainty.
- No reusable KV cache is implemented; the cost benchmark is an implementation audit,
  not an architecture speed claim.
- Dataset revisions are known. The paper cites the repository and the release tag;
  the final commit hash is recorded by GitHub.
