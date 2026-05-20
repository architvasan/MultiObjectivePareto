"""
Score sequences from data/developable.csv with Tm + non-toxicity predictors,
processing in fixed-size portions and appending each portion's results to
the output CSV. An interrupted run leaves a partial CSV with whatever
portions finished.

Same energy filter as run_test.py (drop NaN, non-AA letters, non-negative
or |E| > 1e4 kcal/mol after dielectric scaling).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

from .peptide_objectives import (
    TemStaProPredictor,
    NetSolPPredictor,
    ToxinPred3Predictor,
)


DATA_PATH = REPO_ROOT / "data" / "developable.csv"


def filter_rows(df: pd.DataFrame, dielectric: float, energy_clip: float) -> pd.DataFrame:
    df = df.dropna(subset=["seqs", "coulens", "ljens"])
    df = df[df["seqs"].str.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$")]
    df = df.copy()
    df["coul_scaled"] = df["coulens"] / dielectric
    df["total_energy"] = df["coul_scaled"] + df["ljens"]
    before = len(df)
    df = df[(df["total_energy"] < 0) & (df["total_energy"].abs() < energy_clip)]
    print(f"Filter dropped {before - len(df)} rows; {len(df)} remain")
    return df.reset_index(drop=True)


def score_portion(
    portion: pd.DataFrame,
    *,
    tm_predictor: TemStaProPredictor,
    tox_predictor: ToxinPred3Predictor,
    sol_predictor: NetSolPPredictor | None,
) -> pd.DataFrame:
    seqs = portion["seqs"].tolist()
    out = portion.copy()

    tm = tm_predictor.predict(seqs)
    out["Tm_mu"] = tm.mu
    out["Tm_sigma"] = tm.sigma

    tox = tox_predictor.predict(seqs)
    out["non_toxicity_mu"] = tox.mu
    out["non_toxicity_sigma"] = tox.sigma

    if sol_predictor is not None:
        sol = sol_predictor.predict(seqs)
        out["solubility_logit_mu"] = sol.mu
        out["solubility_logit_sigma"] = sol.sigma

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000,
                    help="Number of sequences to sample (after filtering). "
                         "Use 0 for the full filtered set.")
    ap.add_argument("--seed", type=int, default=0,
                    help="Random seed for sampling")
    ap.add_argument("--portion-size", type=int, default=1000,
                    help="Sequences per checkpoint")
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "scored_all.csv"))
    ap.add_argument("--dielectric", type=float, default=78.5)
    ap.add_argument("--energy-clip", type=float, default=1e4)
    ap.add_argument("--with-sol", action="store_true",
                    help="Also run NetSolP solubility (slow). Default off.")
    ap.add_argument("--temstapro-dir", default=str(REPO_ROOT / "third_party" / "TemStaPro"))
    ap.add_argument("--netsolp-root", default=str(REPO_ROOT / "third_party" / "NetSolP-1.0"))
    ap.add_argument("--toxinpred-script", default="toxinpred3.py")
    ap.add_argument("--toxinpred-cwd", default=str(REPO_ROOT / "third_party" / "toxinpred3"))
    ap.add_argument("--toxinpred-python",
                    default=str(REPO_ROOT / "envs" / "toxinpred3" / "bin" / "python"))
    args = ap.parse_args()

    df = pd.read_csv(DATA_PATH)
    df = filter_rows(df, args.dielectric, args.energy_clip)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])

    if args.n > 0 and args.n < len(df):
        df = df.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
        print(f"Sampled {len(df)} rows (seed={args.seed})")

    tm_predictor = TemStaProPredictor(
        temstapro_dir=args.temstapro_dir,
        python_exe=sys.executable,
    )
    tox_predictor = ToxinPred3Predictor(
        toxinpred_script=args.toxinpred_script,
        toxinpred_cwd=args.toxinpred_cwd,
        python_exe=str(Path(args.toxinpred_python).resolve()),
    )
    sol_predictor = NetSolPPredictor(
        netsolp_root=args.netsolp_root,
        python_exe=sys.executable,
    ) if args.with_sol else None

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()  # fresh run; checkpointing is for crash recovery, not resume

    n = len(df)
    n_portions = (n + args.portion_size - 1) // args.portion_size
    print(f"\nScoring {n} sequences in {n_portions} portions of {args.portion_size}\n")

    total_start = time.time()
    for i in range(n_portions):
        lo = i * args.portion_size
        hi = min(lo + args.portion_size, n)
        portion = df.iloc[lo:hi]

        t0 = time.time()
        scored = score_portion(
            portion,
            tm_predictor=tm_predictor,
            tox_predictor=tox_predictor,
            sol_predictor=sol_predictor,
        )
        scored.to_csv(out_path, mode="a", header=(i == 0), index=False)
        elapsed = time.time() - t0
        total_elapsed = time.time() - total_start
        remaining = (n_portions - i - 1) * (total_elapsed / (i + 1))
        print(f"Portion {i+1}/{n_portions} ({hi}/{n} rows) "
              f"done in {elapsed:.0f}s  |  total {total_elapsed/60:.1f} min, "
              f"ETA {remaining/60:.1f} min")

    print(f"\nDone. Wrote {n} rows -> {out_path}")


if __name__ == "__main__":
    main()
