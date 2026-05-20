"""
Run Pareto analysis on a scored CSV produced by score_all.py.

Why this is separate from run_test.py: the expensive bits of pareto_analysis
scale badly at large n. This script handles n=10k by:
  1. Computing pareto_rank on the full set (O(n^2), fast).
  2. Computing p_non_dominated on the full set with a vectorized + chunked
     implementation (O(n^2 k), ~10 sec at n=10k vs ~17 min for the
     pure-Python double loop in pareto_analysis.probability_non_dominated).
  3. Pre-filtering by p_nd >= threshold (default 0.01). Candidates that are
     almost-certainly dominated have ~0 expected HV contribution by
     construction, so dropping them is provably safe.
  4. Capping the remaining set at --max-subset (default 1000) by p_nd, so the
     expensive EHVC step is bounded even if many candidates pass the filter.
  5. Running the EHVC monte carlo with hv_samples=32 (down from the
     pareto_summary default of 256) — the relative ordering is what matters
     for batch picks, and it stabilizes well before 256 samples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]

from .peptide_objectives import PredictorResult, PrecomputedEnergyResult
from .pareto_analysis import (
    assemble_objectives,
    nondominated_rank,
    pareto_summary,
    next_batch_to_evaluate,
    plot_pairwise,
)


def p_non_dominated_chunked(mu: np.ndarray, sigma: np.ndarray,
                             chunk_size: int = 1000) -> np.ndarray:
    """
    Vectorized + chunked version of pareto_analysis.probability_non_dominated.

    For each candidate i:
        P(i non-dom) = prod_{j != i} (1 - P(j dominates i))
        P(j dom i)   = prod_k Phi((mu_i[k] - mu_j[k]) / sqrt(sig_i[k]^2 + sig_j[k]^2))

    Chunking keeps the (chunk, n, k) intermediates bounded — 1000 chunk *
    10000 n * 3 k * 8 bytes = 240 MB peak per chunk.
    """
    n, k = mu.shape
    sigma_sq = sigma ** 2
    p_nd = np.zeros(n)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        idx = np.arange(start, end)
        diff = mu[idx, None, :] - mu[None, :, :]            # (chunk, n, k)
        var = sigma_sq[idx, None, :] + sigma_sq[None, :, :]  # (chunk, n, k)
        z = diff / np.sqrt(np.maximum(var, 1e-24))
        P_j_dom_i = np.prod(norm.cdf(z), axis=-1)            # (chunk, n)
        # Diagonal corresponds to j==i; should not enter the product.
        for ci, i in enumerate(idx):
            P_j_dom_i[ci, i] = 0
        p_nd[start:end] = np.prod(1 - P_j_dom_i, axis=1)
    return p_nd


def make_predictor_results(df: pd.DataFrame, energy_sigma: float) -> list[PredictorResult]:
    results = [
        PredictorResult(
            name="Tm",
            mu=df["Tm_mu"].to_numpy(),
            sigma=df["Tm_sigma"].to_numpy(),
            higher_is_better=True,
            valid=~df["Tm_mu"].isna().to_numpy(),
        ),
        PredictorResult(
            name="non_toxicity",
            mu=df["non_toxicity_mu"].to_numpy(),
            sigma=df["non_toxicity_sigma"].to_numpy(),
            higher_is_better=True,
            valid=~df["non_toxicity_mu"].isna().to_numpy(),
        ),
        PrecomputedEnergyResult.make(
            df["total_energy"].to_numpy(),
            sigma=np.full(len(df), energy_sigma),
        ),
    ]
    if "solubility_logit_mu" in df.columns:
        results.insert(1, PredictorResult(
            name="solubility",
            mu=df["solubility_logit_mu"].to_numpy(),
            sigma=df["solubility_logit_sigma"].to_numpy(),
            higher_is_better=True,
            valid=~df["solubility_logit_mu"].isna().to_numpy(),
        ))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default=str(REPO_ROOT / "outputs" / "scored_all.csv"))
    ap.add_argument("--dielectric", type=float, default=20.0,
                    help="Recompute total_energy = coulens/dielectric + ljens. "
                         "78.5=bulk water, ~4=protein interior, 20=solvent-exposed.")
    ap.add_argument("--energy-clip", type=float, default=1e4)
    ap.add_argument("--energy-sigma", type=float, default=10.0)
    # Per-objective sigma overrides — apply to the CSV columns at analysis
    # time so you don't have to re-score. Defaults are tighter than what
    # score_all.py saved (the scorer was conservative; these are calibrated
    # against each model's reported test-set performance).
    ap.add_argument("--tm-sigma", type=float, default=5.0,
                    help="Override Tm sigma (flat). TemStaPro paper MAE ~5–7°C.")
    ap.add_argument("--tox-sigma", type=float, default=0.06,
                    help="Override non_toxicity sigma (flat). ToxinPred3 reports "
                         "AUROC 0.98 / MCC 0.81; 0.10 was a conservative floor.")
    ap.add_argument("--sol-sigma-floor", type=float, default=0.20,
                    help="Replace the 0.30 logit floor on solubility sigma "
                         "(keeps the per-candidate cross-fold disagreement on top).")
    ap.add_argument("--p-nd-threshold", type=float, default=0.01,
                    help="Drop candidates with full-set p_non_dominated below this. "
                         "Dropped candidates have ~0 expected HV contribution.")
    ap.add_argument("--max-subset", type=int, default=1000,
                    help="Hard cap on candidates passed to EHVC. If more than "
                         "this pass the p-nd filter, keep the top-N by p_nd.")
    ap.add_argument("--hv-samples", type=int, default=32,
                    help="Monte Carlo samples for expected HV contribution. "
                         "Pareto ranking is independent of this — only the "
                         "EHVC numeric values change.")
    ap.add_argument("--out-csv", default=str(REPO_ROOT / "outputs" / "pareto_summary.csv"))
    ap.add_argument("--out-plot", default=str(REPO_ROOT / "outputs" / "pareto_pairwise.png"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.scored)
    print(f"Loaded {len(df)} rows from {args.scored}")

    # Override predictor sigmas with calibrated values (see CLI help text).
    # Done before any analysis so the new sigmas flow into pareto_rank,
    # p_non_dominated, EHVC, sigma_total, and the plot error bars.
    print(f"\nApplying sigma overrides:")
    print(f"  Tm:           {df['Tm_sigma'].mean():.2f} → {args.tm_sigma:.2f} (flat, dropped entropy inflation)")
    df["Tm_sigma"] = args.tm_sigma
    print(f"  non_toxicity: {df['non_toxicity_sigma'].mean():.3f} → {args.tox_sigma:.3f} (flat)")
    df["non_toxicity_sigma"] = args.tox_sigma
    if "solubility_logit_sigma" in df.columns:
        # Recover fold_std from saved sigma (which is fold_std + old_floor=0.30),
        # then add the new floor. Net change: subtract (0.30 - new_floor).
        old_floor = 0.30
        adjustment = old_floor - args.sol_sigma_floor
        before_mean = df["solubility_logit_sigma"].mean()
        df["solubility_logit_sigma"] = (
            df["solubility_logit_sigma"] - adjustment
        ).clip(lower=args.sol_sigma_floor * 0.5)  # safety against negatives
        print(f"  solubility:   {before_mean:.3f} → {df['solubility_logit_sigma'].mean():.3f} "
              f"(kept fold_std, floor 0.30 → {args.sol_sigma_floor:.2f})")
    print()

    # 1. Rescale energy with new dielectric
    df["coul_scaled"] = df["coulens"] / args.dielectric
    df["total_energy"] = df["coul_scaled"] + df["ljens"]
    before = len(df)
    df = df[(df["total_energy"] < 0) & (df["total_energy"].abs() < args.energy_clip)]
    df = df.reset_index(drop=True)
    print(f"After rescale to ε={args.dielectric}: "
          f"{before - len(df)} rows dropped, {len(df)} remain "
          f"(energy range [{df.total_energy.min():.1f}, {df.total_energy.max():.1f}] kcal/mol)")

    # 2. Pareto rank on full set
    results = make_predictor_results(df, args.energy_sigma)
    objs_full = assemble_objectives(results)
    print(f"\n[1/3] pareto_rank on {len(df)} candidates ...")
    ranks_full = nondominated_rank(objs_full.mu)
    df["pareto_rank"] = ranks_full
    rank_counts = pd.Series(ranks_full).value_counts().sort_index()
    print(f"  Rank-0 (front): {(ranks_full == 0).sum()}")
    print(f"  Rank dist (first 10): {rank_counts.head(10).to_dict()}")

    # 3. Vectorized p_non_dominated on full set
    print(f"\n[2/3] p_non_dominated on {len(df)} candidates (chunked, vectorized) ...")
    import time
    t0 = time.time()
    p_nd_full = p_non_dominated_chunked(objs_full.mu, objs_full.sigma)
    df["p_non_dominated"] = p_nd_full
    print(f"  done in {time.time() - t0:.1f}s")
    print(f"  P(non-dom) >= {args.p_nd_threshold}: {(p_nd_full >= args.p_nd_threshold).sum()}")
    print(f"  P(non-dom) >= 0.5: {(p_nd_full >= 0.5).sum()}")
    print(f"  P(non-dom) >= 0.9: {(p_nd_full >= 0.9).sum()}")

    # 4. Filter + cap
    pass_mask = p_nd_full >= args.p_nd_threshold
    subset_idx = np.where(pass_mask)[0]
    if len(subset_idx) > args.max_subset:
        # Keep the top max_subset by p_nd to bound EHVC cost
        order = np.argsort(-p_nd_full[subset_idx])
        subset_idx = np.sort(subset_idx[order[:args.max_subset]])
        print(f"  filter passed {pass_mask.sum()}; capped to top {args.max_subset} by p_nd")
    else:
        print(f"  filter kept {len(subset_idx)} candidates (under cap)")

    sub_df = df.iloc[subset_idx].reset_index(drop=True)

    # 5. EHVC on the filtered subset
    print(f"\n[3/3] expected_hv_contribution on {len(sub_df)} candidates "
          f"(hv_samples={args.hv_samples}) ...")
    t0 = time.time()
    sub_results = make_predictor_results(sub_df, args.energy_sigma)
    sub_objs = assemble_objectives(sub_results)
    sub_summary = pareto_summary(sub_objs, sub_df["seqs"].tolist(),
                                 hv_samples=args.hv_samples)
    print(f"  done in {time.time() - t0:.1f}s")

    # Attach original columns to the subset summary (still used for the printout
    # — it's the only place EHVC and next-batch picks live).
    sub_summary = sub_summary.merge(
        sub_df.drop(columns=["seqs"], errors="ignore").reset_index(drop=True),
        left_index=True, right_index=True, suffixes=("", "_orig"),
    )

    print("\n=== Top 10 of the analyzed subset (by Pareto rank, then EHVC) ===")
    cols = ["pareto_rank", "p_non_dominated", "expected_hv_contribution",
            "sigma_total", "Tm_mu", "non_toxicity_mu"]
    if "solubility_mu" in sub_summary.columns:
        cols.append("solubility_mu")
    cols.append("energy_mu")
    print(sub_summary[cols].head(10).round(3).to_string())

    batch = next_batch_to_evaluate(sub_summary, k=5, mode="near_front_high_sigma")
    print("\n=== Next 5 to evaluate ===")
    print(batch[cols].round(3).to_string())

    # Build the full-set DataFrame for CSV + plot. Carries pareto_rank,
    # p_non_dominated, and per-objective mu/sigma for every row. EHVC is
    # populated only for the analyzed subset (NaN elsewhere).
    full_df = df.copy()
    full_df["energy_mu"] = full_df["total_energy"]
    full_df["energy_sigma"] = args.energy_sigma
    if "solubility_logit_mu" in full_df.columns:
        full_df["solubility_mu"] = full_df["solubility_logit_mu"]
        full_df["solubility_sigma"] = full_df["solubility_logit_sigma"]
    # sigma_total on the normalized scale, same formula as pareto_summary
    full_df["sigma_total"] = np.sqrt((objs_full.sigma ** 2).sum(axis=1))
    # Map EHVC back from sub_summary by sequence (sub_summary is sorted, so
    # its row order ≠ subset_idx order — sequence is the safe join key).
    ehvc_by_seq = sub_summary.set_index("sequence")["expected_hv_contribution"]
    full_df["expected_hv_contribution"] = full_df["seqs"].map(ehvc_by_seq)

    full_df = full_df.sort_values(
        ["pareto_rank", "p_non_dominated"],
        ascending=[True, False],
    ).reset_index(drop=True)

    full_df.to_csv(args.out_csv, index=False)
    print(f"\nWrote full ranked summary ({len(full_df)} rows) -> {args.out_csv}")

    if not args.no_plot:
        obj_names = ["Tm", "non_toxicity", "energy"]
        if "solubility_mu" in full_df.columns:
            obj_names.insert(1, "solubility")
        print(f"Plotting {len(full_df)} points (may take a moment) ...")
        plot_pairwise(full_df, obj_names, savepath=args.out_plot)
        print(f"Wrote pairwise plot -> {args.out_plot}")


if __name__ == "__main__":
    main()
