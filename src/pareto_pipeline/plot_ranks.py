"""
Standalone plotting from a Pareto-summary CSV.

Reads pareto_summary.csv or probabilistic_shells.csv (or anything that has
*_mu / *_sigma column pairs and an integer rank column). Colors points by
the chosen rank column. No re-computation — just visualization.

Usage:
    # Deterministic Pareto ranks from analyze_scored.py
    .venv/bin/python plot_ranks.py

    # Probabilistic shells from peel_shells.py
    .venv/bin/python plot_ranks.py \\
        --in probabilistic_shells.csv \\
        --out probabilistic_shells.png \\
        --rank-col prob_shell \\
        --rank-label shell \\
        --n-ranks 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]


def detect_objectives(df: pd.DataFrame) -> list[str]:
    """Find objective names by looking for *_mu / *_sigma column pairs."""
    candidates = []
    for col in df.columns:
        if col.endswith("_mu"):
            name = col[:-3]
            if f"{name}_sigma" in df.columns:
                candidates.append(name)
    # Order: Tm, solubility, non_toxicity, energy (or whatever subset exists)
    preferred = ["Tm", "solubility", "non_toxicity", "energy"]
    ordered = [n for n in preferred if n in candidates]
    extras = [n for n in candidates if n not in preferred]
    return ordered + extras


def plot_pairwise_by_rank(df, objectives, savepath, n_ranks=5,
                          rank_col="pareto_rank", rank_label="rank"):
    """
    Pairwise scatter, colored by rank_col. Values >= n_ranks OR < 0 render
    as faded background. Errorbars drawn only for rank 0.
    """
    K = len(objectives)
    fig, axes = plt.subplots(K, K, figsize=(3 * K, 3 * K))
    if K == 1:
        axes = np.array([[axes]])

    cmap = plt.cm.viridis_r
    rank_colors = [cmap(r / max(n_ranks - 1, 1)) for r in range(n_ranks)]

    rank = df[rank_col]

    for i, oi in enumerate(objectives):
        for j, oj in enumerate(objectives):
            ax = axes[i, j]
            if i == j:
                ax.hist(df[f"{oi}_mu"], bins=40, color="lightgray", edgecolor="k")
                ax.set_xlabel(oi); ax.set_ylabel("count")
                continue

            # Background: rank >= n_ranks OR negative (unassigned)
            bg = (rank >= n_ranks) | (rank < 0)
            if bg.any():
                ax.scatter(
                    df.loc[bg, f"{oj}_mu"], df.loc[bg, f"{oi}_mu"],
                    color="lightgray", s=2, alpha=0.3,
                    label=(f"{rank_label} ≥{n_ranks} / unassigned"
                           if (i == 0 and j == 1) else None),
                )

            # Foreground: per-rank scatter, drawn high → low so rank 0 ends on top
            for r in range(n_ranks - 1, -1, -1):
                mask = rank == r
                if not mask.any():
                    continue
                ax.scatter(
                    df.loc[mask, f"{oj}_mu"], df.loc[mask, f"{oi}_mu"],
                    color=rank_colors[r],
                    s=(35 if r == 0 else 12),
                    edgecolor=("k" if r == 0 else "none"),
                    linewidth=0.4,
                    label=(f"{rank_label} {r}" if (i == 0 and j == 1) else None),
                )

            # Errorbars for rank 0 only — 10k errorbars is unreadable
            front = rank == 0
            if front.any():
                ax.errorbar(
                    df.loc[front, f"{oj}_mu"], df.loc[front, f"{oi}_mu"],
                    xerr=df.loc[front, f"{oj}_sigma"], yerr=df.loc[front, f"{oi}_sigma"],
                    fmt="none", ecolor=rank_colors[0], elinewidth=0.6, alpha=0.7,
                )

            ax.set_xlabel(oj); ax.set_ylabel(oi)
            if i == 0 and j == 1:
                ax.legend(fontsize=7, loc="best")

    fig.tight_layout()
    fig.savefig(savepath, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv",
                    default=str(REPO_ROOT / "outputs" / "pareto_summary.csv"))
    ap.add_argument("--out",
                    default=str(REPO_ROOT / "outputs" / "pareto_pairwise_by_rank.png"))
    ap.add_argument("--n-ranks", type=int, default=5,
                    help="Color the first N ranks; rest go to gray.")
    ap.add_argument("--rank-col", default="pareto_rank",
                    help="Which int-valued column to color by (e.g. prob_shell).")
    ap.add_argument("--rank-label", default="rank",
                    help="Legend label prefix (e.g. 'shell' for prob_shell).")
    ap.add_argument("--objectives", nargs="+", default=None,
                    help="Objective names to plot (defaults to auto-detect from columns)")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    print(f"Loaded {len(df)} rows from {args.in_csv}")

    objectives = args.objectives or detect_objectives(df)
    print(f"Objectives: {objectives}")
    print(f"{args.rank_col} distribution (first 10): "
          f"{df[args.rank_col].value_counts().sort_index().head(10).to_dict()}")

    plot_pairwise_by_rank(df, objectives, savepath=args.out,
                          n_ranks=args.n_ranks,
                          rank_col=args.rank_col,
                          rank_label=args.rank_label)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
