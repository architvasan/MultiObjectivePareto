"""
End-to-end example: evaluate Tm + solubility + toxicity, combine with
pre-computed energies, build probabilistic Pareto front.

Usage:
    python example_pipeline.py

Edit the paths/URLs in main() to match your local installations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from pareto_pipeline.peptide_objectives import (
    TemStaProPredictor,
    NetSolPPredictor,
    ToxinPred3Predictor,
    PrecomputedEnergyResult,
)
from pareto_pipeline.pareto_analysis import (
    assemble_objectives,
    pareto_summary,
    next_batch_to_evaluate,
    plot_pairwise,
)


def evaluate_candidates(
    sequences,
    energies,
    energy_sigma=None,
    temstapro_dir: str = str(REPO_ROOT / "third_party" / "TemStaPro"),
    toxinpred_script: str = str(REPO_ROOT / "third_party" / "toxinpred3" / "toxinpred3.py"),
    netsolp_root: str = str(REPO_ROOT / "third_party" / "NetSolP-1.0"),
    inflations: dict | None = None,   # {predictor_name: array of inflation factors}
):
    """
    Returns (summary_df, next_batch_df, objective_set).

    `inflations` lets you pass per-candidate sigma inflation factors per
    predictor — useful when the reasoner has flagged some candidates as
    out-of-distribution for a particular model.
    """
    inflations = inflations or {}

    tm = TemStaProPredictor(temstapro_dir=temstapro_dir)
    tox = ToxinPred3Predictor(toxinpred_script=toxinpred_script)
    sol = NetSolPPredictor(netsolp_root=netsolp_root)

    tm_res = tm.predict(sequences, inflation=inflations.get("Tm"))
    tox_res = tox.predict(sequences, inflation=inflations.get("non_toxicity"))
    sol_res = sol.predict(sequences, inflation=inflations.get("solubility"))
    eng_res = PrecomputedEnergyResult.make(energies, sigma=energy_sigma)

    objs = assemble_objectives([tm_res, sol_res, tox_res, eng_res])

    summary = pareto_summary(objs, sequences, hv_samples=256)
    next_batch = next_batch_to_evaluate(summary, k=5, mode="near_front_high_sigma")
    return summary, next_batch, objs


# ---------------------------------------------------------------------------
# Stub mode — for testing the Pareto math without running the predictors
# ---------------------------------------------------------------------------

def evaluate_candidates_stub(
    sequences,
    energies,
    energy_sigma=None,
    rng_seed: int = 0,
):
    """
    Same interface as evaluate_candidates, but mocks the three model
    predictions with random plausible values. Useful for testing the
    Pareto/visualization pipeline without docker / model downloads.
    """
    from pareto_pipeline.peptide_objectives import PredictorResult

    rng = np.random.default_rng(rng_seed)
    n = len(sequences)

    tm_mu = rng.normal(loc=60.0, scale=8.0, size=n)
    tm_sigma = np.full(n, 5.5)

    sol_mu = np.clip(rng.beta(2.0, 2.0, size=n), 0.01, 0.99)
    sol_sigma = np.sqrt(sol_mu * (1 - sol_mu)) + 0.06

    tox_p = np.clip(rng.beta(1.5, 4.0, size=n), 0.01, 0.99)
    non_tox_mu = 1.0 - tox_p
    non_tox_sigma = np.sqrt(tox_p * (1 - tox_p)) + 0.05

    tm_res = PredictorResult("Tm", tm_mu, tm_sigma, True, np.ones(n, bool))
    sol_res = PredictorResult("solubility", sol_mu, sol_sigma, True, np.ones(n, bool))
    tox_res = PredictorResult("non_toxicity", non_tox_mu, non_tox_sigma, True, np.ones(n, bool))
    eng_res = PrecomputedEnergyResult.make(energies, sigma=energy_sigma)

    objs = assemble_objectives([tm_res, sol_res, tox_res, eng_res])
    summary = pareto_summary(objs, sequences, hv_samples=256)
    next_batch = next_batch_to_evaluate(summary, k=5, mode="near_front_high_sigma")
    return summary, next_batch, objs


def main():
    # Toy set: 12 candidate peptides + ΔG energies (lower = better)
    sequences = [
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAE",
        "GIGAVLKVLTTGLPALISWIKRKRQQ",
        "AGAPHRGFPGAYAGYGRKKRRQRRR",
        "RQIKIWFQNRRMKWKK",
        "KKLFKKILKYLKKLFKKILKYL",
        "GLFDIIKKIAESF",
        "MAGAINIIKFLHSAKKFGKAFVGEIMNS",
        "ILPWKWPWWPWRR",
        "FLPIIAGMAAKLGPKLAAYLATIQ",
        "FRIRVRV",
        "MELITTLAQGAPLATAFIDIVTKLD",
        "DKLIGLFRKAKEKIGKEFKRIVQRIKDFLR",
    ]
    energies = np.array([-12.5, -3.2, -8.7, -5.1, -2.0, -9.4,
                         -7.8, -1.5, -10.2, -0.5, -4.6, -6.3])
    energy_sigma = np.full_like(energies, 1.1)  # ThermoMPNN-ish

    summary, batch, objs = evaluate_candidates_stub(
        sequences, energies, energy_sigma=energy_sigma,
    )

    print("=== Full summary (sorted by Pareto rank, then HV contribution) ===")
    cols = ["sequence", "pareto_rank", "p_non_dominated",
            "expected_hv_contribution", "sigma_total",
            "Tm_mu", "solubility_mu", "non_toxicity_mu", "energy_mu"]
    print(summary[cols].round(3).to_string(index=False))

    print("\n=== Next batch to evaluate (near-front + high sigma) ===")
    print(batch[["sequence", "expected_hv_contribution", "sigma_total"]]
          .round(3).to_string(index=False))

    # Save plot
    fig = plot_pairwise(summary, ["Tm", "solubility", "non_toxicity", "energy"],
                        savepath=str(REPO_ROOT / "outputs" / "pareto_pairwise.png"))
    print(f"\nSaved {REPO_ROOT / 'outputs' / 'pareto_pairwise.png'}")


if __name__ == "__main__":
    main()
