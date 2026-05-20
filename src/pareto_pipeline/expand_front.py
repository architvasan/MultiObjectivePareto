"""
Cascade-filter the top-K Pareto ranks by probability of being dominated,
then compute Expected Hypervolume Contribution on the resulting expanded
front.

Reads pareto_summary.csv (or whatever --in points at), which already has
the override-adjusted per-objective μ/σ columns and a pareto_rank column.
Does not re-run any predictor.

For each rank r in 0..K-1:
  - Compute P(i is dominated by anything in rank r) for every candidate i.
  - Add as column p_dom_rank{r}.
  - Mark candidates with P > threshold (default 0.95) as removed from the
    cascade-survivor set.

After K cascades, the survivors are the "expanded front" — points that
aren't clearly dominated by ANY of the top K ranks. EHVC is then computed
on this expanded set.

Probability model (matches pareto_analysis.probability_dominates):
  Under independent Gaussian uncertainty and minimization,
  P(j dom i) ≈ ∏_k Φ((μ_i[k] - μ_j[k]) / √(σ_i[k]² + σ_j[k]²))
  P(i dominated by any in S) = 1 - ∏_{j ∈ S, j≠i} (1 - P(j dom i))
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]

from .peptide_objectives import PredictorResult, PrecomputedEnergyResult
from .pareto_analysis import assemble_objectives, expected_hv_contribution


def p_dom_by_subset_chunked(mu: np.ndarray, sigma: np.ndarray,
                            subset_mask: np.ndarray,
                            query_mask: np.ndarray,
                            chunk: int = 1000) -> np.ndarray:
    """
    For each candidate in query_mask, return P(dominated by anything in subset).
    Self-excludes if a query candidate is also in the subset.
    """
    n_total, k = mu.shape
    sub_idx = np.where(subset_mask)[0]
    if len(sub_idx) == 0:
        return np.zeros(query_mask.sum())
    sub_mu = mu[sub_idx]
    sub_sigma_sq = sigma[sub_idx] ** 2
    # Map original index → position in subset (for self-exclusion)
    in_sub_pos = -np.ones(n_total, dtype=int)
    in_sub_pos[sub_idx] = np.arange(len(sub_idx))

    query_idx = np.where(query_mask)[0]
    sigma_sq = sigma ** 2
    p_dom = np.zeros(len(query_idx))

    for start in range(0, len(query_idx), chunk):
        end = min(start + chunk, len(query_idx))
        idx = query_idx[start:end]
        diff = mu[idx, None, :] - sub_mu[None, :, :]                  # (chunk, n_sub, k)
        var = sigma_sq[idx, None, :] + sub_sigma_sq[None, :, :]
        z = diff / np.sqrt(np.maximum(var, 1e-24))
        P_subj_dom_i = np.prod(norm.cdf(z), axis=-1)                  # (chunk, n_sub)
        # Self-exclude: zero out the (i, i) entries where applicable
        for ci, i in enumerate(idx):
            pos = in_sub_pos[i]
            if pos >= 0:
                P_subj_dom_i[ci, pos] = 0
        p_dom[start:end] = 1 - np.prod(1 - P_subj_dom_i, axis=1)
    return p_dom


def make_results_from_df(df: pd.DataFrame) -> list[PredictorResult]:
    """Build PredictorResults straight from the override-adjusted columns."""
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
    ]
    if "solubility_mu" in df.columns:
        results.insert(1, PredictorResult(
            name="solubility",
            mu=df["solubility_mu"].to_numpy(),
            sigma=df["solubility_sigma"].to_numpy(),
            higher_is_better=True,
            valid=~df["solubility_mu"].isna().to_numpy(),
        ))
    results.append(PrecomputedEnergyResult.make(
        df["energy_mu"].to_numpy(),
        sigma=df["energy_sigma"].to_numpy(),
    ))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv",
                    default=str(REPO_ROOT / "outputs" / "pareto_summary.csv"))
    ap.add_argument("--out",
                    default=str(REPO_ROOT / "outputs" / "expanded_front.csv"))
    ap.add_argument("--n-ranks", type=int, default=5,
                    help="Cascade through the first N ranks.")
    ap.add_argument("--p-dom-threshold", type=float, default=0.95,
                    help="Drop candidates with P(dominated by rank r) > this. "
                         "Lower = more aggressive filtering.")
    ap.add_argument("--hv-samples", type=int, default=32)
    ap.add_argument("--max-subset", type=int, default=1000,
                    help="Cap on candidates passed to EHVC.")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    print(f"Loaded {len(df)} rows from {args.in_csv}")

    # Build the same normalized ObjectiveSet that pareto_analysis uses,
    # so p_dom is computed on the same scale as the existing front structure.
    results = make_results_from_df(df)
    objs = assemble_objectives(results)
    mu_norm = objs.mu
    sigma_norm = objs.sigma
    n = len(df)

    # Cascade through the first N ranks
    survivors = np.ones(n, dtype=bool)
    print(f"\nCascade-filtering through top {args.n_ranks} ranks "
          f"(drop if P(dom) > {args.p_dom_threshold}):")
    for r in range(args.n_ranks):
        # Restrict the competing set to rank-r candidates that ARE STILL in
        # the cascade (haven't already been dropped). This way rank-1 doesn't
        # get to "punish" with members it would have lost itself, and so on.
        # Net effect: smaller competing sets at deeper r → smaller p_dom →
        # more survivors.
        rank_r_mask = (df["pareto_rank"] == r).to_numpy() & survivors
        n_in_rank_orig = int((df["pareto_rank"] == r).sum())
        n_in_rank = int(rank_r_mask.sum())
        if n_in_rank == 0:
            print(f"  rank {r}: empty after survivor restriction, skipping")
            df[f"p_dom_rank{r}"] = np.nan
            continue
        t0 = time.time()
        # Compute p_dom for ALL candidates (so it gets reported), against the
        # (shrunken) rank-r survivor subset.
        p_dom_full = p_dom_by_subset_chunked(
            mu_norm, sigma_norm,
            subset_mask=rank_r_mask,
            query_mask=np.ones(n, dtype=bool),
        )
        df[f"p_dom_rank{r}"] = p_dom_full
        before = int(survivors.sum())
        survivors = survivors & (p_dom_full <= args.p_dom_threshold)
        after = int(survivors.sum())
        print(f"  rank {r} (subset {n_in_rank}/{n_in_rank_orig} survivors): "
              f"p_dom in {time.time()-t0:.1f}s; "
              f"survivors {before} → {after} (removed {before-after})")

    print(f"\nExpanded front: {int(survivors.sum())} candidates")

    # EHVC on the expanded front. Keep the original df row index so we can
    # assign EHVC back unambiguously — the dataset has duplicate sequences
    # (same peptide, different MD energies), so seq is not a unique key.
    sub_df = df[survivors].copy()  # preserves original integer index
    if len(sub_df) > args.max_subset:
        p_dom_cols = [f"p_dom_rank{r}" for r in range(args.n_ranks)
                      if f"p_dom_rank{r}" in sub_df.columns]
        sub_df["_quality"] = 1.0 - sub_df[p_dom_cols].max(axis=1)
        sub_df = sub_df.nlargest(args.max_subset, "_quality").drop(columns=["_quality"])
        print(f"  capped to top {args.max_subset} by min cross-rank competitiveness")

    df["expected_hv_contribution_expanded"] = np.nan
    if len(sub_df) > 0:
        print(f"\nComputing EHVC on {len(sub_df)} expanded-front candidates "
              f"(hv_samples={args.hv_samples}) ...")
        t0 = time.time()
        sub_results = make_results_from_df(sub_df)
        sub_objs = assemble_objectives(sub_results)
        ref = np.nanmax(sub_objs.mu + 3 * sub_objs.sigma, axis=0) + 1.0
        ehvc = expected_hv_contribution(sub_objs, n_samples=args.hv_samples, reference=ref)
        print(f"  done in {time.time()-t0:.1f}s")

        # Assign back by original row index (guaranteed unique within df)
        df.loc[sub_df.index, "expected_hv_contribution_expanded"] = ehvc

    df.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")

    # Top by expanded EHVC
    print(f"\n=== Top 10 by expanded EHVC ===")
    cols = ["pareto_rank"] + [f"p_dom_rank{r}" for r in range(args.n_ranks)
                              if f"p_dom_rank{r}" in df.columns] + \
           ["expected_hv_contribution_expanded",
            "Tm_mu", "non_toxicity_mu"]
    if "solubility_mu" in df.columns:
        cols.append("solubility_mu")
    cols.append("energy_mu")
    cols = [c for c in cols if c in df.columns]
    sorted_df = df.sort_values("expected_hv_contribution_expanded",
                               ascending=False, na_position="last")
    print(sorted_df[cols].head(10).round(3).to_string())


if __name__ == "__main__":
    main()
