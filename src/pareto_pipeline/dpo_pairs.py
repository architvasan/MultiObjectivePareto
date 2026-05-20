"""
Generate (preferred, dispreferred) candidate pairs for DPO fine-tuning of
mutation / inverse-folding models.

Reads probabilistic_shells.csv (output of peel_shells.py). Produces pairs
where P(preferred dominates dispreferred) > threshold under the same
independent-Gaussian model used throughout the pipeline.

Two pair sources:
  1. Shell-vs-background: preferred = shell member, dispreferred = unassigned
     candidate. Caps per preferred to avoid over-weighting one candidate, and
     stratifies sampled dispreferred by objective-space delta magnitude
     (small / medium / large) so DPO sees easy and hard pairs.
  2. Shell-vs-shell: preferred = shell-r member, dispreferred = shell-(r+k)
     member, k >= 1. These are "hard" pairs — both confidently near the
     front, but probabilistic dominance still holds.

Dominance formula (matches pareto_analysis.probability_dominates):
  P(pref dom disp) ≈ ∏_k Φ((μ_disp[k] - μ_pref[k]) / √(σ_pref[k]² + σ_disp[k]²))

Output columns:
  preferred_seq, preferred_shell, dispreferred_seq, dispreferred_shell,
  P_dominates, delta_<objective> (raw-scale, sign as natural for objective),
  pair_type ('shell_vs_background' or 'shell_vs_shell').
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
from .pareto_analysis import assemble_objectives


def make_results_from_df(df: pd.DataFrame) -> list[PredictorResult]:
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


def p_dom_pairwise_chunked(mu_pref: np.ndarray, sigma_pref: np.ndarray,
                           mu_disp: np.ndarray, sigma_disp: np.ndarray,
                           chunk: int = 500) -> np.ndarray:
    """
    For every preferred[i] and dispreferred[j], return P(pref_i dominates disp_j).
    Assumes mu/sigma are on the normalized minimization scale.
    Returns shape (len(mu_pref), len(mu_disp)).
    """
    n_pref, n_disp = len(mu_pref), len(mu_disp)
    if n_pref == 0 or n_disp == 0:
        return np.zeros((n_pref, n_disp))
    sigma_pref_sq = sigma_pref ** 2
    sigma_disp_sq = sigma_disp ** 2
    p_dom = np.zeros((n_pref, n_disp))
    for start in range(0, n_pref, chunk):
        end = min(start + chunk, n_pref)
        diff = mu_disp[None, :, :] - mu_pref[start:end, None, :]   # (chunk, n_disp, k)
        var = sigma_pref_sq[start:end, None, :] + sigma_disp_sq[None, :, :]
        z = diff / np.sqrt(np.maximum(var, 1e-24))
        p_dom[start:end] = np.prod(norm.cdf(z), axis=-1)
    return p_dom


def stratified_sample(candidates: np.ndarray, delta_mag: np.ndarray,
                      n_to_sample: int, rng: np.random.Generator,
                      n_strata: int = 3) -> np.ndarray:
    """
    Stratified sample by delta_mag quantiles. Small / medium / large
    objective-delta buckets, balanced count per stratum.
    """
    if len(candidates) <= n_to_sample:
        return candidates
    if n_to_sample < n_strata:
        return rng.choice(candidates, size=n_to_sample, replace=False)
    quantiles = np.quantile(delta_mag, np.linspace(0, 1, n_strata + 1)[1:-1])
    bucket_masks = [delta_mag <= quantiles[0]]
    for q_lo, q_hi in zip(quantiles[:-1], quantiles[1:]):
        bucket_masks.append((delta_mag > q_lo) & (delta_mag <= q_hi))
    bucket_masks.append(delta_mag > quantiles[-1])

    per_stratum = n_to_sample // n_strata
    sampled = []
    for mask in bucket_masks:
        pool = candidates[mask]
        k = min(per_stratum, len(pool))
        if k > 0:
            sampled.extend(rng.choice(pool, size=k, replace=False))
    # Top up the remainder uniformly
    remaining = n_to_sample - len(sampled)
    if remaining > 0:
        leftover = np.setdiff1d(candidates, sampled)
        if len(leftover) > 0:
            sampled.extend(rng.choice(leftover, size=min(remaining, len(leftover)), replace=False))
    return np.array(sampled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv",
                    default=str(REPO_ROOT / "outputs" / "probabilistic_shells.csv"))
    ap.add_argument("--out",
                    default=str(REPO_ROOT / "outputs" / "dpo_pairs.csv"))
    ap.add_argument("--p-dom-threshold", type=float, default=0.95,
                    help="Keep only pairs with P(preferred dominates dispreferred) > this.")
    ap.add_argument("--max-bg-per-shell-cand", type=int, default=50,
                    help="Cap on background pairs per shell candidate "
                         "(prevents over-weighting one candidate).")
    ap.add_argument("--no-shell-shell", action="store_true",
                    help="Skip Phase 2 (shell-vs-shell pairs). By default we include them.")
    ap.add_argument("--n-strata", type=int, default=3,
                    help="Number of delta-magnitude strata for sampling backgrounds.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    print(f"Loaded {len(df)} rows from {args.in_csv}")
    if "prob_shell" not in df.columns:
        raise ValueError(f"{args.in_csv} is missing 'prob_shell' column "
                         "(produced by peel_shells.py).")

    rng = np.random.default_rng(args.seed)
    results = make_results_from_df(df)
    objs = assemble_objectives(results)
    mu, sigma = objs.mu, objs.sigma

    shell_idx = np.where(df["prob_shell"] >= 0)[0]
    bg_idx = np.where(df["prob_shell"] < 0)[0]
    print(f"Shell candidates: {len(shell_idx)}, background: {len(bg_idx)}")

    obj_cols = [c[:-3] for c in df.columns if c.endswith("_mu")
                and c[:-3] in ("Tm", "solubility", "non_toxicity", "energy")]
    obj_higher_is_better = {"Tm": True, "solubility": True,
                            "non_toxicity": True, "energy": False}

    def pair_row(i_pref, i_disp, p_value, pair_type):
        row = {
            "preferred_seq": df["seqs"].iloc[i_pref],
            "preferred_shell": int(df["prob_shell"].iloc[i_pref]),
            "dispreferred_seq": df["seqs"].iloc[i_disp],
            "dispreferred_shell": int(df["prob_shell"].iloc[i_disp]),
            "P_dominates": float(p_value),
            "pair_type": pair_type,
        }
        for obj in obj_cols:
            # Raw delta = pref - disp. Sign convention left natural: a positive
            # delta_Tm means preferred has higher Tm (good); negative delta_energy
            # means preferred has lower energy (good).
            row[f"delta_{obj}"] = float(df[f"{obj}_mu"].iloc[i_pref] - df[f"{obj}_mu"].iloc[i_disp])
        return row

    pairs = []

    # ---------- Phase 1: shell vs background ----------
    if len(shell_idx) > 0 and len(bg_idx) > 0:
        print(f"\n[Phase 1] P(shell dom background) for {len(shell_idx)} × {len(bg_idx)} pairs ...")
        t0 = time.time()
        p_dom_sb = p_dom_pairwise_chunked(
            mu[shell_idx], sigma[shell_idx],
            mu[bg_idx], sigma[bg_idx],
        )
        print(f"  matrix computed in {time.time()-t0:.1f}s. "
              f"P > {args.p_dom_threshold}: {(p_dom_sb > args.p_dom_threshold).sum()} pairs total")

        n_added = 0
        for i, pi in enumerate(shell_idx):
            qualified = np.where(p_dom_sb[i] > args.p_dom_threshold)[0]  # indices into bg_idx
            if len(qualified) == 0:
                continue
            # Delta magnitude on normalized minimization scale (already in mu)
            deltas = mu[bg_idx[qualified]] - mu[pi]
            delta_mag = np.linalg.norm(deltas, axis=1)
            sampled = stratified_sample(qualified, delta_mag,
                                        args.max_bg_per_shell_cand, rng, args.n_strata)
            for ci in sampled:
                pairs.append(pair_row(pi, bg_idx[ci], p_dom_sb[i, ci], "shell_vs_background"))
                n_added += 1
        print(f"  added {n_added} pairs after per-preferred cap + stratified sampling")

    # ---------- Phase 2: shell vs shell ----------
    if not args.no_shell_shell and len(shell_idx) > 1:
        print(f"\n[Phase 2] shell-vs-shell pairs (earlier shell → later shell) ...")
        t0 = time.time()
        p_dom_ss = p_dom_pairwise_chunked(
            mu[shell_idx], sigma[shell_idx],
            mu[shell_idx], sigma[shell_idx],
        )
        shells = df["prob_shell"].iloc[shell_idx].to_numpy()
        # i = preferred (earlier shell), j = dispreferred (later shell)
        n_added = 0
        for i in range(len(shell_idx)):
            valid_j = np.where(
                (shells > shells[i]) & (p_dom_ss[i] > args.p_dom_threshold)
            )[0]
            for j in valid_j:
                pairs.append(pair_row(shell_idx[i], shell_idx[j], p_dom_ss[i, j], "shell_vs_shell"))
                n_added += 1
        print(f"  added {n_added} pairs in {time.time()-t0:.1f}s")

    out_df = pd.DataFrame(pairs)
    # Dedupe (same preferred, dispreferred pair shouldn't appear twice)
    out_df = out_df.drop_duplicates(subset=["preferred_seq", "dispreferred_seq"]).reset_index(drop=True)

    print(f"\nTotal unique pairs: {len(out_df)}")
    if len(out_df) > 0:
        print(f"  pair-type breakdown: {out_df['pair_type'].value_counts().to_dict()}")
        print(f"  P(dominates) stats: min={out_df['P_dominates'].min():.3f}, "
              f"median={out_df['P_dominates'].median():.3f}, "
              f"max={out_df['P_dominates'].max():.3f}")
        print(f"  unique preferred candidates: {out_df['preferred_seq'].nunique()}")
        print(f"  unique dispreferred candidates: {out_df['dispreferred_seq'].nunique()}")

    out_df.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
