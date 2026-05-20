"""
Run the Pareto pipeline against a sample of data/developable.csv.

Defaults to --stub mode (mocked predictors) so you can verify the math
end-to-end without installing TemStaPro/ToxinPred3/NetSolP. Use --real
once you have those set up.

Examples:
    python run_test.py                          # 20 sequences, stub mode
    python run_test.py --n 50 --seed 7
    python run_test.py --n 20 --real \
        --temstapro-dir /path/to/TemStaPro \
        --toxinpred-script /path/to/toxinpred3/toxinpred3.py \
        --netsolp-root /path/to/NetSolP-1.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from pareto_pipeline.peptide_objectives import (
    PredictorResult,
    PrecomputedEnergyResult,
    TemStaProPredictor,
    ToxinPred3Predictor,
    NetSolPPredictor,
)
from pareto_pipeline.pareto_analysis import (
    assemble_objectives,
    pareto_summary,
    next_batch_to_evaluate,
    plot_pairwise,
)

DATA_PATH = REPO_ROOT / "data" / "developable.csv"
SEQ_COL = "seqs"
COULOMB_COL = "coulens"
LJ_COL = "ljens"


def _stub_tm(n: int, rng: np.random.Generator) -> PredictorResult:
    mu = rng.normal(loc=60.0, scale=8.0, size=n)
    sigma = np.full(n, 5.5)
    return PredictorResult("Tm", mu, sigma, True, np.ones(n, bool))


def _stub_solubility(n: int, rng: np.random.Generator) -> PredictorResult:
    mu = np.clip(rng.beta(2.0, 2.0, size=n), 0.01, 0.99)
    sigma = np.sqrt(mu * (1 - mu)) + 0.06
    return PredictorResult("solubility", mu, sigma, True, np.ones(n, bool))


def _stub_non_toxicity(n: int, rng: np.random.Generator) -> PredictorResult:
    p = np.clip(rng.beta(1.5, 4.0, size=n), 0.01, 0.99)
    mu = 1.0 - p
    sigma = np.sqrt(p * (1 - p)) + 0.05
    return PredictorResult("non_toxicity", mu, sigma, True, np.ones(n, bool))


def evaluate_candidates(
    sequences,
    energies,
    energy_sigma,
    *,
    real_tm: bool,
    real_sol: bool,
    real_tox: bool,
    temstapro_dir: str,
    toxinpred_script: str,
    toxinpred_cwd: str,
    toxinpred_python: str,
    netsolp_root: str,
    rng_seed: int = 0,
):
    """Build predictor results per-objective (real or stub) and run the pipeline."""
    n = len(sequences)
    rng = np.random.default_rng(rng_seed)

    if real_tm:
        # TemStaPro needs torch+transformers, which live in the harness env
        tm_res = TemStaProPredictor(
            temstapro_dir=temstapro_dir,
            python_exe=sys.executable,
        ).predict(sequences)
    else:
        tm_res = _stub_tm(n, rng)

    if real_sol:
        sol_res = NetSolPPredictor(
            netsolp_root=netsolp_root,
            python_exe=sys.executable,
        ).predict(sequences)
    else:
        sol_res = _stub_solubility(n, rng)

    if real_tox:
        tox_res = ToxinPred3Predictor(
            toxinpred_script=toxinpred_script,
            toxinpred_cwd=toxinpred_cwd,
            python_exe=toxinpred_python,
        ).predict(sequences)
    else:
        tox_res = _stub_non_toxicity(n, rng)

    eng_res = PrecomputedEnergyResult.make(energies, sigma=energy_sigma)

    objs = assemble_objectives([tm_res, sol_res, tox_res, eng_res])
    summary = pareto_summary(objs, sequences, hv_samples=256)
    next_batch = next_batch_to_evaluate(summary, k=5, mode="near_front_high_sigma")
    return summary, next_batch, objs


def load_sample(
    n: int,
    seed: int,
    energy_clip: float = 1e4,
    dielectric: float = 78.5,
) -> pd.DataFrame:
    """
    Random sample of n rows from developable.csv with energies + sequence.

    Coulombic energies from MD are computed in vacuum (ε=1); scaling by a
    dielectric constant (78.5 for bulk water at 25°C, ~4 for protein
    interior, ~20-40 for solvent-exposed regions) approximates the
    screening of an aqueous environment.

    Filters out rows whose post-scaling total energy is non-negative or
    has magnitude > energy_clip (kcal/mol), which catches sentinel values
    like ~5e14 that destroy z-score normalization downstream.
    """
    df = pd.read_csv(DATA_PATH, usecols=[SEQ_COL, COULOMB_COL, LJ_COL])
    df = df.dropna(subset=[SEQ_COL, COULOMB_COL, LJ_COL])
    df = df[df[SEQ_COL].str.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$")]  # valid AAs only
    df["coul_scaled"] = df[COULOMB_COL] / dielectric
    df["total_energy"] = df["coul_scaled"] + df[LJ_COL]

    before = len(df)
    df = df[(df["total_energy"] < 0) & (df["total_energy"].abs() < energy_clip)]
    dropped = before - len(df)
    if dropped:
        print(f"Filtered {dropped} rows with bad energy "
              f"(non-negative or |E| > {energy_clip:.0f} kcal/mol after ε={dielectric})")

    sample = df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)
    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20,
                    help="Number of sequences to sample from developable.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real", action="store_true",
                    help="Use all real predictors (= --real-tm --real-sol --real-tox)")
    ap.add_argument("--real-tm", action="store_true",
                    help="Use real TemStaPro for Tm; stub for the others")
    ap.add_argument("--real-sol", action="store_true",
                    help="Use real NetSolP for solubility; stub for the others")
    ap.add_argument("--real-tox", action="store_true",
                    help="Use real ToxinPred3 for toxicity; stub for the others")
    ap.add_argument("--temstapro-dir", default=str(REPO_ROOT / "third_party" / "TemStaPro"))
    ap.add_argument("--toxinpred-script", default="toxinpred3.py")
    ap.add_argument("--toxinpred-cwd", default=str(REPO_ROOT / "third_party" / "toxinpred3"),
                    help="Directory containing toxinpred3.py + model/")
    ap.add_argument("--toxinpred-python",
                    default=str(REPO_ROOT / "envs" / "toxinpred3" / "bin" / "python"),
                    help="Python interpreter with sklearn 1.0.2 + numpy<2")
    ap.add_argument("--netsolp-root", default=str(REPO_ROOT / "third_party" / "NetSolP-1.0"))
    ap.add_argument("--energy-sigma", type=float, default=10.0,
                    help="Per-sequence energy sigma (kcal/mol). Default is loose; "
                         "tighten if you trust the MD averages")
    ap.add_argument("--energy-clip", type=float, default=1e4,
                    help="Drop rows whose |total_energy| exceeds this (kcal/mol). "
                         "Catches sentinel/blown-up values from the MD pipeline.")
    ap.add_argument("--dielectric", type=float, default=78.5,
                    help="Dielectric constant for scaling Coulombic energies "
                         "(78.5 = water at 25°C, ~4 = protein interior, "
                         "~20-40 = solvent-exposed surface). Set to 1.0 to "
                         "leave coulens unscaled.")
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "pareto_pairwise.png"),
                    help="Path for the pairwise plot")
    ap.add_argument("--csv-out", default=str(REPO_ROOT / "outputs" / "pareto_summary.csv"),
                    help="Path for the ranked summary CSV")
    ap.add_argument("--no-plot", action="store_true",
                    help="Skip the pairwise plot (avoids the matplotlib dep)")
    args = ap.parse_args()

    sample = load_sample(
        args.n, args.seed,
        energy_clip=args.energy_clip,
        dielectric=args.dielectric,
    )
    sequences = sample[SEQ_COL].tolist()
    energies = sample["total_energy"].to_numpy()
    energy_sigma = np.full_like(energies, args.energy_sigma)

    real_tm = args.real or args.real_tm
    real_sol = args.real or args.real_sol
    real_tox = args.real or args.real_tox

    print(f"Loaded {len(sequences)} sequences from {DATA_PATH.name}")
    print(f"Sequence length: min={min(map(len, sequences))} "
          f"max={max(map(len, sequences))}")
    print(f"Energy range: [{energies.min():.1f}, {energies.max():.1f}] kcal/mol "
          f"(coulens/{args.dielectric} + ljens)")
    print(f"Mode: Tm={'REAL' if real_tm else 'stub'}, "
          f"sol={'REAL' if real_sol else 'stub'}, "
          f"tox={'REAL' if real_tox else 'stub'}, "
          f"energy=precomputed")
    print()

    # Resolve to absolute since toxinpred3 runs with cwd=toxinpred_cwd
    toxinpred_python = str(Path(args.toxinpred_python).resolve())

    summary, batch, objs = evaluate_candidates(
        sequences=sequences,
        energies=energies,
        energy_sigma=energy_sigma,
        real_tm=real_tm,
        real_sol=real_sol,
        real_tox=real_tox,
        temstapro_dir=args.temstapro_dir,
        toxinpred_script=args.toxinpred_script,
        toxinpred_cwd=args.toxinpred_cwd,
        toxinpred_python=toxinpred_python,
        netsolp_root=args.netsolp_root,
        rng_seed=args.seed,
    )

    print("=== Top 10 by Pareto rank, then expected HV contribution ===")
    cols = ["pareto_rank", "p_non_dominated", "expected_hv_contribution",
            "sigma_total", "Tm_mu", "solubility_mu", "non_toxicity_mu", "energy_mu"]
    print(summary[cols].head(10).round(3).to_string())
    print()

    print(f"=== Next {len(batch)} candidates to evaluate (near-front + high-sigma) ===")
    show = ["expected_hv_contribution", "sigma_total",
            "Tm_mu", "solubility_mu", "non_toxicity_mu", "energy_mu"]
    print(batch[show].round(3).to_string())
    print()

    summary.to_csv(args.csv_out, index=False)
    print(f"Wrote ranked summary -> {args.csv_out}")

    if args.no_plot:
        print("Skipped pairwise plot (--no-plot)")
    else:
        plot_pairwise(summary, ["Tm", "solubility", "non_toxicity", "energy"],
                      savepath=args.out)
        print(f"Wrote pairwise plot   -> {args.out}")


if __name__ == "__main__":
    main()
