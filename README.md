# Pareto Pipeline

Probabilistic multi-objective Pareto analysis + DPO pair generation for
peptide design. Predicts Tm / solubility / toxicity for a peptide library,
computes a Pareto front under uncertainty, peels probabilistic shells, and
emits preference pairs ready for DPO fine-tuning of a mutation /
inverse-folding model.

## Objectives

| Axis | Source | Direction |
|---|---|---|
| `Tm` | TemStaPro (ProtT5 + per-threshold MLP heads) | higher better |
| `solubility` (logit) | NetSolP (ESM-12 ONNX, 5-fold ensemble) | higher better |
| `non_toxicity` | ToxinPred3 (Extra-Trees ML Score) | higher better |
| `energy` | Pre-computed MD averages (`coulens` + `ljens`) | lower better |

All objectives are calibrated with per-candidate σ; the Pareto math is
probabilistic (Gaussian dominance + Monte-Carlo expected hypervolume
contribution), not just deterministic on the means.

## Repo layout

```
.
├── pyproject.toml              # pip install -e . → CLI entry points
├── requirements.txt
├── README.md
├── LICENSE
│
├── src/pareto_pipeline/        # library + pipeline modules
│   ├── __init__.py
│   ├── peptide_objectives.py   # predictor wrappers (Tm/sol/tox/energy)
│   ├── pareto_analysis.py      # probability of dominance, EHVC, plotting
│   ├── score_all.py            # CLI: score a CSV of sequences
│   ├── analyze_scored.py       # CLI: Pareto analysis on a scored CSV
│   ├── expand_front.py         # CLI: cascade-filter p_dom per rank shell
│   ├── peel_shells.py          # CLI: peel probabilistic shells iteratively
│   ├── plot_ranks.py           # CLI: pairwise plot colored by rank/shell
│   ├── dpo_pairs.py            # CLI: emit (preferred, dispreferred) pairs
│   └── train_dpo.py            # CLI: DPO fine-tune ProteinGLM on the pairs
│
├── scripts/                    # examples + ad-hoc test runners
│   ├── example_pipeline.py
│   └── run_test.py
│
├── data/                       # inputs (developable.csv)
├── outputs/                    # CSV + PNG artifacts from each stage
├── third_party/                # vendored predictor installs
│   ├── TemStaPro/
│   ├── NetSolP-1.0/
│   └── toxinpred3/
├── envs/                       # toxinpred3 conda env (pinned sklearn 1.0.2)
└── weights/                    # fine-tuned DPO model checkpoints
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate

# Editable install — pulls core deps and exposes CLI scripts on $PATH
pip install -e .

# Predictor stack (TemStaPro / NetSolP / safetensors / HF)
pip install -e ".[predictors]"

# DPO training (also needs deepspeed for ProteinGLM on GPU)
pip install -e ".[train]"
pip install deepspeed   # GPU machines only
```

The three external predictor repos and the toxinpred3 sklearn env are
expected at the paths shown above. The wrapper *code* is vendored in
`third_party/`, but the heavy artifacts (language-model weights, ONNX
ensembles, model pickles, datasets) are `.gitignore`d and must be
downloaded — see the next section.

## Downloading the models

A fresh clone contains every predictor's wrapper code but **none** of the
weights. Download them per-tool into the exact target paths below; the
predictor wrappers hard-code these locations.

### Tm — TemStaPro (`third_party/TemStaPro/`)

Two pieces: the trained MLP heads (ship with the upstream repo) and the
ProtT5 language model (downloaded from HuggingFace).

```bash
# 1. MLP head checkpoints → third_party/TemStaPro/models/*.pt  (~40 files, ~140 MB)
#    These come bundled in the upstream repo; re-clone if you don't have them.
git clone https://github.com/ievapudz/TemStaPro /tmp/TemStaPro_upstream
cp /tmp/TemStaPro_upstream/models/*.pt third_party/TemStaPro/models/
#    (or clone directly into third_party/TemStaPro if you don't have it yet;
#     mirror on Zenodo: https://doi.org/10.5281/zenodo.7743637)

# 2. ProtT5-XL encoder → third_party/TemStaPro/ProtTrans/  (model.safetensors ~4.8 GB)
pip install -U "huggingface_hub[cli]"
huggingface-cli download Rostlab/prot_t5_xl_half_uniref50-enc \
    --local-dir third_party/TemStaPro/ProtTrans
```

The wrapper invokes `temstapro -d third_party/TemStaPro/ProtTrans`, so the
config/tokenizer/`model.safetensors` must sit directly in `ProtTrans/`.

### solubility — NetSolP (`third_party/NetSolP-1.0/PredictionServer/models/`)

The 5-fold ESM-12 quantized ONNX ensemble (~88 MB each, ~445 MB total).
Grab them from the DTU NetSolP-1.0 webserver **Downloads** tab
(<https://services.healthtech.dtu.dk/services/NetSolP-1.0/>) and drop the
five files into `models/`:

```
third_party/NetSolP-1.0/PredictionServer/models/
├── ESM12_alphabet.pkl                    # tiny, already committed
├── Solubility_ESM12_0_quantized.onnx
├── Solubility_ESM12_1_quantized.onnx
├── Solubility_ESM12_2_quantized.onnx
├── Solubility_ESM12_3_quantized.onnx
└── Solubility_ESM12_4_quantized.onnx
```

Filenames must follow `{PREDICTION_TYPE}_{MODEL_TYPE}_{fold}_quantized.onnx`
(the wrapper defaults to `MODEL_TYPE=ESM12`, `PREDICTION_TYPE=S`).

### non_toxicity — ToxinPred3 (`third_party/toxinpred3/`)

The model pickle plus a dedicated sklearn 1.0.2 conda env (the pickle was
serialized under that version and won't unpickle on others).

```bash
# 1. Model pickle → third_party/toxinpred3/model/toxinpred3.0_model.pkl  (~52 MB)
#    Download toxinpred3.0_model.pkl.zip from the standalone download page:
#    https://webs.iiitd.edu.in/raghava/toxinpred3/stand.html
cd third_party/toxinpred3/model && unzip toxinpred3.0_model.pkl.zip && cd -

# 2. sklearn 1.0.2 env → envs/toxinpred3/
conda create -p envs/toxinpred3 python=3.10 -y
conda run -p envs/toxinpred3 pip install scikit-learn==1.0.2 pandas numpy
```

`blastp` (`ncbi-blast-2.2.29+`) is only needed for the hybrid model
(`-m 2`); the wrapper defaults to `model=1` (ML-only), which needs no BLAST.

## Workflow

The pipeline is a series of CLIs, each reading the previous stage's output.
All defaults point to the `outputs/` directory; nothing needs explicit
paths for a standard run.

```bash
# 1. Score every (filtered) sequence in data/developable.csv
python -m pareto_pipeline.score_all --n 10000

# 2. Pareto-analyze the scored CSV (recomputes energy with new dielectric)
python -m pareto_pipeline.analyze_scored --dielectric 20.0

# 3a. Cascade-filter by P(dominated by rank-r) for top K ranks
python -m pareto_pipeline.expand_front --n-ranks 10 --p-dom-threshold 0.95

# 3b. Or peel probabilistic shells iteratively (prune curse-of-n with --prune-threshold)
python -m pareto_pipeline.peel_shells --shell-threshold 0.05 --prune-threshold 0.95

# 4. Plot ranks or shells (standalone, reads a CSV, fast iteration)
python -m pareto_pipeline.plot_ranks --rank-col prob_shell --rank-label shell --n-ranks 6

# 5. Generate (preferred, dispreferred) pairs for DPO
python -m pareto_pipeline.dpo_pairs --max-bg-per-shell-cand 200 --p-dom-threshold 0.85

# 6. DPO-fine-tune ProteinGLM (needs GPU + deepspeed)
python -m pareto_pipeline.train_dpo --epochs 10
```

`pip install -e .` also installs shorter console entry points: `pareto-score-all`,
`pareto-analyze`, `pareto-expand-front`, `pareto-peel-shells`, `pareto-plot-ranks`,
`pareto-dpo-pairs`, `pareto-train-dpo`.

## Key design choices

- **Probabilistic, not just deterministic.** Every objective carries a
  per-candidate σ; `pareto_analysis` computes P(dominance) and expected HV
  contribution under Gaussian uncertainty rather than only ranking on means.
- **Sigma calibration is load-bearing.** Each predictor's σ is calibrated
  against the reported test-set performance from its paper. Overestimated
  σ silently eats discriminative power (one objective with σ ~ pop_std × 10
  will dominate 96% of `sigma_total²`). The current calibrations:
  - Tm: flat 5.0 °C (paper MAE 5–7 °C)
  - non_toxicity: flat 0.06 (paper AUROC 0.98)
  - solubility (logit): per-candidate cross-fold std + 0.20 floor
  - energy: flat 10 kcal/mol (tune via `--energy-sigma` for your MD protocol)
- **Logit > probability for clustered objectives.** NetSolP solubility uses
  the pre-sigmoid logit because the probability scale saturates near 1.0
  on a confidently-soluble library and destroys gradient.
- **Cascade pruning beats pure peeling at large n.** With n=10k the
  9999-fold product in p_nd crushes even genuine front candidates. Pruning
  clearly-dominated points after each shell lets deeper shells stay
  meaningful (see `peel_shells.py --prune-threshold`).
- **DPO pairs are stratified, not enumerated.** Naive cross-product would
  give ~800k pairs (mostly redundant). `dpo_pairs.py` caps per-preferred
  and stratifies by objective-delta magnitude, producing a few thousand
  diverse pairs spanning easy and hard preference signals.

## Mutable region

The 58-mer peptide library has 26 fixed scaffold positions and 32 mutable
positions, auto-detected from the sequence diversity in `developable.csv`:

```
VDNKF__________LPNL___Q__A___________SANL___AKKLNDAQAPK
     ^^^^^^^^^^^^^   ^^^   ^^             ^^^      ^^^
0   5            17 22-24 26-27         29-39    44-46
```

`train_dpo` defaults `--mutable-positions` to
`"5-17,22-24,26-27,29-39,44-46"`; the DPO loss is computed only on these
token positions so fixed scaffold residues don't contribute to the
gradient.

## License

BSD-3-Clause (see [LICENSE](LICENSE)).
