"""
Peel "probabilistic shells" from a Pareto-summary CSV.

Each shell is defined by uncertainty-aware non-dominance, NOT deterministic
pareto_rank. The procedure:

  pool = all candidates
  for r in 0, 1, 2, ...:
    # Compute P(candidate i is non-dominated by anything else in pool)
    p_nd = probability_non_dominated_within(pool)
    # Shell r = pool members with p_nd >= threshold
    shell_r = pool members with p_nd >= threshold
    peel shell_r from pool

Differences from expand_front.py:
- Shell membership is determined PROBABILISTICALLY at each peeling step.
  A candidate's σ matters for which shell it lands in.
- Shells get "discovered" as the pool shrinks: a candidate that's hidden
  behind a front at step 0 may be exposed at step 2 once the earlier
  shells are peeled.
- No reliance on the pre-computed deterministic pareto_rank column.

For DPO pair generation: (shell-r candidate, shell-(r+k) candidate) pairs
have a clean directional preference by construction — the shell-r member
was probabilistically non-dominated when the shell-r+k member was still in
the pool, so the shell-r+k member had low probability of dominating it.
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


def p_nd_within_pool(mu: np.ndarray, sigma: np.ndarray,
                     pool_mask: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """
    For each pool member, P(non-dominated by every OTHER pool member).
    Returns array of length pool_mask.sum() in the same order as np.where(pool_mask)[0].
    """
    pool_idx = np.where(pool_mask)[0]
    n_pool = len(pool_idx)
    if n_pool <= 1:
        return np.ones(n_pool)
    pool_mu = mu[pool_idx]
    pool_sigma_sq = sigma[pool_idx] ** 2
    p_nd = np.zeros(n_pool)

    for start in range(0, n_pool, chunk):
        end = min(start + chunk, n_pool)
        diff = pool_mu[start:end, None, :] - pool_mu[None, :, :]   # (chunk, n_pool, k)
        var = pool_sigma_sq[start:end, None, :] + pool_sigma_sq[None, :, :]
        z = diff / np.sqrt(np.maximum(var, 1e-24))
        P_j_dom_i = np.prod(norm.cdf(z), axis=-1)                  # (chunk, n_pool)
        # Self-exclude
        for ci in range(end - start):
            P_j_dom_i[ci, start + ci] = 0
        p_nd[start:end] = np.prod(1 - P_j_dom_i, axis=1)
    return p_nd


def p_dom_against_subset(mu: np.ndarray, sigma: np.ndarray,
                         query_idx: np.ndarray, subset_idx: np.ndarray,
                         chunk: int = 1000) -> np.ndarray:
    """
    For each candidate in query_idx, return P(dominated by anything in subset_idx).
    Assumes query and subset are disjoint (no self-exclusion done).
    """
    if len(subset_idx) == 0:
        return np.zeros(len(query_idx))
    sub_mu = mu[subset_idx]
    sub_sigma_sq = sigma[subset_idx] ** 2
    sigma_sq = sigma ** 2
    p_dom = np.zeros(len(query_idx))
    for start in range(0, len(query_idx), chunk):
        end = min(start + chunk, len(query_idx))
        idx = query_idx[start:end]
        diff = mu[idx, None, :] - sub_mu[None, :, :]
        var = sigma_sq[idx, None, :] + sub_sigma_sq[None, :, :]
        z = diff / np.sqrt(np.maximum(var, 1e-24))
        P_subj_dom_i = np.prod(norm.cdf(z), axis=-1)
        p_dom[start:end] = 1 - np.prod(1 - P_subj_dom_i, axis=1)
    return p_dom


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv",
                    default=str(REPO_ROOT / "outputs" / "pareto_summary.csv"))
    ap.add_argument("--out",
                    default=str(REPO_ROOT / "outputs" / "probabilistic_shells.csv"))
    ap.add_argument("--n-shells", type=int, default=10,
                    help="Peel up to this many shells.")
    ap.add_argument("--shell-threshold", type=float, default=0.1,
                    help="A pool member joins the current shell if its "
                         "p_non_dominated (within the current pool) is >= this. "
                         "Lower = bigger shells, more peel-able rounds.")
    ap.add_argument("--prune-threshold", type=float, default=0.95,
                    help="After peeling a shell, also remove pool members with "
                         "P(dominated by shell) > this. Counteracts the "
                         "curse-of-large-n that otherwise suppresses p_nd. "
                         "1.0 disables pruning (pure peeling).")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    print(f"Loaded {len(df)} rows")

    results = make_results_from_df(df)
    objs = assemble_objectives(results)
    mu = objs.mu
    sigma = objs.sigma
    n = len(df)

    pool = np.ones(n, dtype=bool)
    shell_assignment = np.full(n, -1, dtype=int)
    p_nd_at_assignment = np.full(n, np.nan)

    print(f"\nPeeling up to {args.n_shells} shells (threshold p_nd >= {args.shell_threshold}):")
    for r in range(args.n_shells):
        n_pool = int(pool.sum())
        if n_pool == 0:
            print(f"  shell {r}: pool empty — stopping")
            break
        t0 = time.time()
        p_nd = p_nd_within_pool(mu, sigma, pool)
        pool_idx = np.where(pool)[0]
        in_shell = p_nd >= args.shell_threshold
        if not in_shell.any():
            print(f"  shell {r}: no pool members hit threshold (pool={n_pool}, "
                  f"max p_nd in pool={p_nd.max():.3f}) — stopping")
            break
        shell_orig_idx = pool_idx[in_shell]
        shell_assignment[shell_orig_idx] = r
        p_nd_at_assignment[shell_orig_idx] = p_nd[in_shell]
        pool[shell_orig_idx] = False

        # Cascade-prune: drop pool members that are clearly dominated by the
        # shell. Otherwise these "weak threats" inflate the n-fold product
        # at the next step and crush p_nd to ~0 even when nobody's actually
        # threatening the next-best candidates.
        pruned = 0
        if args.prune_threshold < 1.0 and pool.any():
            remaining_idx = np.where(pool)[0]
            p_dom = p_dom_against_subset(mu, sigma, remaining_idx, shell_orig_idx)
            drop_mask = p_dom > args.prune_threshold
            drop_idx = remaining_idx[drop_mask]
            pool[drop_idx] = False
            pruned = len(drop_idx)

        print(f"  shell {r}: peeled {len(shell_orig_idx)} of {n_pool} "
              f"(max p_nd in shell {p_nd[in_shell].max():.3f}), "
              f"pruned {pruned} clearly-dominated, "
              f"pool {n_pool} → {int(pool.sum())} in {time.time()-t0:.1f}s")

    df["prob_shell"] = shell_assignment
    df["p_nd_at_assignment"] = p_nd_at_assignment

    print(f"\nShell distribution:")
    counts = pd.Series(shell_assignment).value_counts().sort_index()
    counts.index = ["unassigned" if i == -1 else f"shell {i}" for i in counts.index]
    print(counts.to_string())

    df = df.sort_values(["prob_shell", "p_nd_at_assignment"],
                        ascending=[True, False],
                        na_position="last").reset_index(drop=True)
    # Move "unassigned" (-1) to the end
    df = pd.concat([df[df["prob_shell"] >= 0], df[df["prob_shell"] < 0]]).reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")

    print(f"\n=== Top of each peeled shell (up to 3 per shell) ===")
    for r in sorted([s for s in df["prob_shell"].unique() if s >= 0]):
        sub = df[df["prob_shell"] == r].head(3)
        cols = ["prob_shell", "p_nd_at_assignment", "pareto_rank",
                "Tm_mu", "non_toxicity_mu"]
        if "solubility_mu" in df.columns:
            cols.append("solubility_mu")
        cols.append("energy_mu")
        cols = [c for c in cols if c in df.columns]
        print(sub[cols].round(3).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
