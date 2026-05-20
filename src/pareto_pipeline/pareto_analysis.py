"""
Probabilistic Pareto analysis with expected hypervolume contribution.

Internal convention: all objectives are MINIMIZED. We flip
higher-is-better objectives by negation when assembling.

Sigmas are scaled to match z-score normalization so they stay
on the same scale as the means.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from scipy.stats import norm

from .peptide_objectives import PredictorResult


@dataclass
class ObjectiveSet:
    names: List[str]
    mu: np.ndarray              # shape (n, k), normalized, minimize
    sigma: np.ndarray           # shape (n, k), normalized
    raw_mu: np.ndarray          # original-scale, for reporting
    raw_sigma: np.ndarray
    higher_is_better: List[bool]
    means_used: np.ndarray      # for un-normalizing later
    stds_used: np.ndarray


def assemble_objectives(results: Sequence[PredictorResult]) -> ObjectiveSet:
    """
    Combine PredictorResult objects into a single normalized ObjectiveSet.

    Pre-computed energies should be wrapped using
    PrecomputedEnergyResult.make() before passing in.

    Normalization is z-score across the input set on the (already-flipped)
    minimization scale.
    """
    raw_mu = np.stack([r.mu for r in results], axis=1).astype(float)
    raw_sigma = np.stack([r.sigma for r in results], axis=1).astype(float)
    names = [r.name for r in results]
    hib = [r.higher_is_better for r in results]

    # Flip higher-is-better to minimize
    sign = np.array([-1.0 if h else 1.0 for h in hib])
    mu_min = raw_mu * sign  # minimization scale

    # Z-score per column (ignoring NaN)
    means = np.nanmean(mu_min, axis=0)
    stds = np.nanstd(mu_min, axis=0) + 1e-9
    mu_norm = (mu_min - means) / stds
    sigma_norm = raw_sigma / stds  # scale sigmas by same factor

    return ObjectiveSet(
        names=names, mu=mu_norm, sigma=sigma_norm,
        raw_mu=raw_mu, raw_sigma=raw_sigma,
        higher_is_better=hib, means_used=means, stds_used=stds,
    )


# ---------------------------------------------------------------------------
# Probabilistic dominance
# ---------------------------------------------------------------------------

def probability_dominates(
    mu_a: np.ndarray, sigma_a: np.ndarray,
    mu_b: np.ndarray, sigma_b: np.ndarray,
) -> float:
    """
    P(A dominates B) under independent Gaussians (minimization).

    P(A dom B) = ∏_k Φ((μ_b^k - μ_a^k) / sqrt(σ_a^k² + σ_b^k²))
                * (1 - ∏_k Φ((μ_a^k - μ_b^k) / sqrt(σ_a^k² + σ_b^k²)))

    The second factor enforces strict dominance in at least one objective.
    For practical purposes with continuous distributions, the strict-ineq
    factor is ~1, so we drop it.
    """
    denom = np.sqrt(sigma_a**2 + sigma_b**2)
    z = (mu_b - mu_a) / np.maximum(denom, 1e-12)
    return float(np.prod(norm.cdf(z)))


def probability_non_dominated(objs: ObjectiveSet) -> np.ndarray:
    """
    Per-candidate probability of being non-dominated by any other in the set.

    P(i non-dom) ≈ ∏_{j != i} (1 - P(j dominates i))
    """
    n = objs.mu.shape[0]
    p_nd = np.ones(n)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p_ji = probability_dominates(
                objs.mu[j], objs.sigma[j],
                objs.mu[i], objs.sigma[i],
            )
            p_nd[i] *= (1 - p_ji)
    return p_nd


# ---------------------------------------------------------------------------
# Hypervolume (minimization)
# ---------------------------------------------------------------------------

def _hypervolume(points: np.ndarray, reference: np.ndarray) -> float:
    """
    Hypervolume dominated by the point set above the reference (minimization).
    For >2 objectives, requires pymoo.
    """
    if points.shape[0] == 0:
        return 0.0

    # Drop points that don't dominate the reference
    keep = np.all(points < reference[None, :], axis=1)
    points = points[keep]
    if points.shape[0] == 0:
        return 0.0

    if points.shape[1] == 2:
        # 2D: sort by x, sweep
        idx = np.argsort(points[:, 0])
        sorted_pts = points[idx]
        front = []
        best_y = np.inf
        for p in sorted_pts:
            if p[1] < best_y:
                front.append(p)
                best_y = p[1]
        front = np.array(front)
        hv = 0.0
        prev_x = reference[0]
        for p in front:
            hv += (prev_x - p[0]) * (reference[1] - p[1])
            prev_x = p[0]
        return max(hv, 0.0)

    # >=3D: use pymoo
    try:
        from pymoo.indicators.hv import HV
        ind = HV(ref_point=reference)
        return float(ind(points))
    except ImportError as e:
        raise RuntimeError(
            "For >2 objectives, install pymoo: pip install pymoo"
        ) from e


def expected_hv_contribution(
    objs: ObjectiveSet,
    n_samples: int = 256,
    reference: Optional[np.ndarray] = None,
    rng_seed: int = 0,
) -> np.ndarray:
    """
    Monte Carlo expected hypervolume contribution per candidate.

    For each MC sample, draw a realization from each candidate's Gaussian,
    then for each i compute HV(all) - HV(all without i). Average over samples.

    Returns shape (n,) of expected HV contributions.
    """
    n, k = objs.mu.shape
    rng = np.random.default_rng(rng_seed)

    if reference is None:
        # Reference point is worse than the worst possible mu + 3*sigma cushion
        reference = np.nanmax(objs.mu + 3 * objs.sigma, axis=0) + 1.0

    contributions = np.zeros(n)

    for _ in range(n_samples):
        noise = rng.standard_normal((n, k))
        Y = objs.mu + objs.sigma * noise
        hv_total = _hypervolume(Y, reference)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            hv_without = _hypervolume(Y[mask], reference)
            contributions[i] += (hv_total - hv_without)
    return contributions / n_samples


# ---------------------------------------------------------------------------
# Non-dominated sorting (deterministic, on means)
# ---------------------------------------------------------------------------

def nondominated_rank(mu: np.ndarray) -> np.ndarray:
    """
    Compute Pareto rank (0 = front, 1 = second front, ...) on mean values.
    Minimization. Returns shape (n,).
    """
    n = mu.shape[0]
    ranks = np.full(n, -1)
    remaining = np.arange(n)
    current_rank = 0
    while len(remaining) > 0:
        front_mask = np.ones(len(remaining), dtype=bool)
        for i, idx_i in enumerate(remaining):
            for j, idx_j in enumerate(remaining):
                if i == j:
                    continue
                # j dominates i if all <= and one strict <
                if np.all(mu[idx_j] <= mu[idx_i]) and np.any(mu[idx_j] < mu[idx_i]):
                    front_mask[i] = False
                    break
        front_idx = remaining[front_mask]
        ranks[front_idx] = current_rank
        remaining = remaining[~front_mask]
        current_rank += 1
    return ranks


# ---------------------------------------------------------------------------
# Summary + batch selection
# ---------------------------------------------------------------------------

def pareto_summary(
    objs: ObjectiveSet,
    sequences: Sequence[str],
    hv_samples: int = 256,
):
    """Return a sorted DataFrame with all summary stats per candidate."""
    import pandas as pd

    p_nd = probability_non_dominated(objs)
    ehvc = expected_hv_contribution(objs, n_samples=hv_samples)
    ranks = nondominated_rank(objs.mu)
    sigma_total = np.sqrt(np.sum(objs.sigma ** 2, axis=1))

    rows = []
    for i, seq in enumerate(sequences):
        row = {
            "sequence": seq,
            "pareto_rank": ranks[i],
            "p_non_dominated": p_nd[i],
            "expected_hv_contribution": ehvc[i],
            "sigma_total": sigma_total[i],
        }
        for k, name in enumerate(objs.names):
            row[f"{name}_mu"] = objs.raw_mu[i, k]
            row[f"{name}_sigma"] = objs.raw_sigma[i, k]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(
        ["pareto_rank", "expected_hv_contribution"],
        ascending=[True, False],
    ).reset_index(drop=True)
    return df


def next_batch_to_evaluate(df, k: int = 5, mode: str = "near_front_high_sigma"):
    """
    Select next k candidates for high-fidelity evaluation.

    Modes:
        near_front_high_sigma -- top quantile by HV contribution, then highest sigma
        pure_exploit         -- top-k by HV contribution
        pure_explore         -- top-k by sigma_total
        on_front_high_sigma  -- among Pareto rank 0, highest sigma_total
    """
    if mode == "near_front_high_sigma":
        cutoff = df["expected_hv_contribution"].quantile(0.7)
        cands = df[df["expected_hv_contribution"] >= cutoff]
        return cands.nlargest(k, "sigma_total")
    if mode == "on_front_high_sigma":
        front = df[df["pareto_rank"] == 0]
        return front.nlargest(k, "sigma_total")
    if mode == "pure_exploit":
        return df.nlargest(k, "expected_hv_contribution")
    if mode == "pure_explore":
        return df.nlargest(k, "sigma_total")
    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# Visualization helpers (for the user to inspect; reasoner consumes the df)
# ---------------------------------------------------------------------------

def plot_pairwise(df, objectives, savepath: Optional[str] = None):
    """
    Pairwise scatter of objectives with error bars and Pareto-front highlighting.
    Returns a matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    K = len(objectives)
    fig, axes = plt.subplots(K, K, figsize=(3 * K, 3 * K))
    if K == 1:
        axes = np.array([[axes]])

    front = df["pareto_rank"] == 0
    for i, oi in enumerate(objectives):
        for j, oj in enumerate(objectives):
            ax = axes[i, j]
            if i == j:
                ax.hist(df[f"{oi}_mu"], bins=20, color="lightgray", edgecolor="k")
                ax.set_xlabel(oi); ax.set_ylabel("count")
                continue
            ax.errorbar(
                df[f"{oj}_mu"], df[f"{oi}_mu"],
                xerr=df[f"{oj}_sigma"], yerr=df[f"{oi}_sigma"],
                fmt="o", color="lightgray", alpha=0.5, markersize=4,
                ecolor="lightgray", elinewidth=0.5,
            )
            ax.errorbar(
                df.loc[front, f"{oj}_mu"], df.loc[front, f"{oi}_mu"],
                xerr=df.loc[front, f"{oj}_sigma"], yerr=df.loc[front, f"{oi}_sigma"],
                fmt="o", color="C3", markersize=6,
                ecolor="C3", elinewidth=0.8, label="Pareto front",
            )
            ax.set_xlabel(oj); ax.set_ylabel(oi)
            if i == 0 and j == 1:
                ax.legend(fontsize=8)

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=120, bbox_inches="tight")
    return fig
