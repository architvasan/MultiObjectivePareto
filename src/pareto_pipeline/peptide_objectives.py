"""
Predictor wrappers for peptide property evaluation.

Each predictor exposes:
    predict(sequences) -> PredictorResult(mu, sigma, ...)

`mu` and `sigma` are on the predictor's native scale. `sigma` is calibrated
from each tool's reported benchmark RMSE/equivalent, and can be inflated
per-instance via the `inflation` argument (use this for OOD candidates
where short length, low BLAST identity, or low AlphaFold pLDDT signal that
the model is being asked to extrapolate).
"""

from __future__ import annotations

import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass
class PredictorResult:
    name: str
    mu: np.ndarray          # shape (n,)
    sigma: np.ndarray       # shape (n,)
    higher_is_better: bool
    valid: np.ndarray       # bool mask, shape (n,)


class ObjectivePredictor(ABC):
    """Base class for a single-objective predictor with calibrated uncertainty."""

    name: str = "base"
    higher_is_better: bool = True
    base_sigma: float = 1.0  # reported benchmark RMSE on native scale

    @abstractmethod
    def predict_raw(self, sequences: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mu, sigma) per sequence on the predictor's native scale."""
        ...

    def predict(
        self,
        sequences: Sequence[str],
        inflation: Optional[np.ndarray] = None,
    ) -> PredictorResult:
        mu, sigma = self.predict_raw(sequences)
        if inflation is not None:
            sigma = sigma * np.asarray(inflation)
        valid = ~np.isnan(mu)
        return PredictorResult(
            name=self.name,
            mu=np.asarray(mu),
            sigma=np.asarray(sigma),
            higher_is_better=self.higher_is_better,
            valid=valid,
        )


# ---------------------------------------------------------------------------
# DeepSTABp (Tm) — runs as a local FastAPI service
# ---------------------------------------------------------------------------

class DeepSTABpPredictor(ObjectivePredictor):
    """
    Wraps the local DeepSTABp FastAPI service.

    Setup:
        docker pull csbdocker/deepstabp_api:latest
        docker run -d -p 8000:8000 csbdocker/deepstabp_api:latest

    The OpenAPI schema lives at http://localhost:8000/docs — confirm the
    endpoint name and payload keys match what's set below. Field names
    have shifted between releases.

    Reported test-set RMSE on Meltome data: ~5-7 °C (paper reports ~4.9 °C
    interquartile range; conservative sigma = 5.5 °C).
    """

    name = "Tm"
    higher_is_better = True
    base_sigma = 5.5  # °C

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        endpoint: str = "/predict/sequence",
        growth_temp: float = 37.0,
        cell_type: str = "Cell",  # "Cell" or "Lysate" depending on training condition
        timeout: float = 120.0,
        tm_key_candidates: Tuple[str, ...] = ("melting_temperature", "tm", "Tm", "prediction"),
    ):
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint
        self.growth_temp = growth_temp
        self.cell_type = cell_type
        self.timeout = timeout
        self.tm_key_candidates = tm_key_candidates

    def _extract_tm(self, response_json):
        # walk common response shapes
        if isinstance(response_json, dict):
            for k in self.tm_key_candidates:
                if k in response_json:
                    return float(response_json[k])
            # nested
            for v in response_json.values():
                if isinstance(v, (int, float)):
                    return float(v)
                if isinstance(v, dict):
                    found = self._extract_tm(v)
                    if found is not None:
                        return found
        if isinstance(response_json, list) and response_json:
            return self._extract_tm(response_json[0])
        return None

    def predict_raw(self, sequences):
        import requests
        n = len(sequences)
        mu = np.full(n, np.nan)
        sigma = np.full(n, self.base_sigma)
        for i, seq in enumerate(sequences):
            payload = {
                "sequence": seq,
                "growth_temp": self.growth_temp,
                "cell_type": self.cell_type,
            }
            try:
                r = requests.post(
                    f"{self.base_url}{self.endpoint}",
                    json=payload,
                    timeout=self.timeout,
                )
                r.raise_for_status()
                tm = self._extract_tm(r.json())
                if tm is not None:
                    mu[i] = tm
                else:
                    print(f"[DeepSTABp] seq{i}: could not find Tm in response {r.json()}")
            except Exception as e:
                print(f"[DeepSTABp] seq{i}: {e}")
        return mu, sigma


# ---------------------------------------------------------------------------
# TemStaPro (Tm) — ESM-2-based thermostability predictor
# ---------------------------------------------------------------------------

class TemStaProPredictor(ObjectivePredictor):
    """
    Wraps TemStaPro (Pudžiuvelytė et al., Bioinformatics 2024).

    Setup:
        git clone https://github.com/ievapudz/TemStaPro
        cd TemStaPro
        # follow upstream README for conda env + ProtTrans/ESM-2 weight download

    TemStaPro outputs P(Tm > T) at thresholds T ∈ {40, 45, 50, 55, 60, 65,
    70, 75, 80}°C (default grid). We convert the survival-function values
    to a continuous Tm via a Riemann sum:

        E[Tm] ≈ T_min + step * Σ_i P(Tm > T_i)

    For the default grid (step=5°C), all-1 probabilities give Tm ≈ 85°C;
    all-0 give ~40°C. Per-candidate σ is `base_sigma` inflated by the
    per-threshold entropy (uncertain candidates get wider sigmas).

    Reported MAE: ~5-7°C on independent test set. Trained mainly on
    globular proteins; expect OOD behavior on very short or unusual
    peptides — pass an `inflation` array for those.

    The TemStaPro CLI flags and output column prefix have changed between
    releases. If parsing fails, override `cli_args`, `prob_col_prefix`, or
    `id_col_candidates`.
    """

    name = "Tm"
    higher_is_better = True
    base_sigma = 6.0  # °C

    THRESHOLDS = (40, 45, 50, 55, 60, 65, 70, 75, 80)

    def __init__(
        self,
        temstapro_dir: str,
        models_dir: Optional[str] = None,
        python_exe: str = "python",
    ):
        self.temstapro_dir = Path(temstapro_dir)
        self.models_dir = (
            Path(models_dir) if models_dir else self.temstapro_dir / "ProtTrans"
        )
        self.python_exe = python_exe

    def predict_raw(self, sequences):
        import pandas as pd
        n = len(sequences)
        mu = np.full(n, np.nan)
        sigma = np.full(n, self.base_sigma)

        with tempfile.TemporaryDirectory() as tmp:
            fasta_path = Path(tmp) / "in.fasta"
            out_path = Path(tmp) / "out.tsv"
            with open(fasta_path, "w") as f:
                for i, seq in enumerate(sequences):
                    f.write(f">seq{i}\n{seq}\n")

            # --more-thresholds gives 40-80°C grid; -t lets the script find its
            # local modules (it does sys.path.append on -t).
            cmd = [
                self.python_exe, "temstapro",
                "-f", str(fasta_path),
                "-d", str(self.models_dir.resolve()),
                "-t", str(self.temstapro_dir.resolve()),
                "--more-thresholds",
                "--mean-output", str(out_path),
            ]
            subprocess.run(cmd, check=True, cwd=self.temstapro_dir)
            df = pd.read_csv(out_path, sep="\t")

            prob_cols = [f"t{int(t)}_raw" for t in self.THRESHOLDS]
            missing = [c for c in prob_cols if c not in df.columns]
            if missing:
                raise RuntimeError(
                    f"TemStaPro output missing expected columns {missing}. "
                    f"Available columns: {list(df.columns)}."
                )

            if "protein_id" in df.columns:
                df = (
                    df.set_index("protein_id")
                      .reindex([f"seq{i}" for i in range(n)])
                      .reset_index()
                )

            probs = df[prob_cols].to_numpy(dtype=float)
            probs = np.clip(probs, 0.0, 1.0)

            step = self.THRESHOLDS[1] - self.THRESHOLDS[0]
            mu[:] = self.THRESHOLDS[0] + step * np.nansum(probs, axis=1)

            # Per-threshold Bernoulli entropy → normalized [0,1] confidence width
            p_safe = np.clip(probs, 1e-6, 1 - 1e-6)
            entropy = -(p_safe * np.log(p_safe) + (1 - p_safe) * np.log(1 - p_safe))
            ent_norm = np.nanmean(entropy, axis=1) / np.log(2)  # [0,1]
            sigma = self.base_sigma * (1.0 + 0.5 * ent_norm)
        return mu, sigma


# ---------------------------------------------------------------------------
# ToxinPred3 (toxicity) — peptide-focused, AUROC ~0.98 on independent set
# ---------------------------------------------------------------------------

class ToxinPred3Predictor(ObjectivePredictor):
    """
    Wraps the ToxinPred3 standalone script.

    Setup:
        git clone https://github.com/raghavagps/toxinpred3
        cd toxinpred3
        # Download model file from project page, unzip in repo root.

    Returns 1 - P(toxic) so that "higher is better" (less toxic).
    Per-point sigma uses binomial-style entropy under the predicted prob.

    Reported AUROC ~0.98, MCC ~0.81 on independent dataset.
    """

    name = "non_toxicity"
    higher_is_better = True
    base_sigma = 0.10  # on [0,1] probability scale

    def __init__(
        self,
        toxinpred_script: str = "toxinpred3.py",
        toxinpred_cwd: Optional[str] = None,
        model: int = 1,  # 1=ML only (faster); 2=hybrid still emits ML Score
        python_exe: str = "python",
    ):
        self.toxinpred_script = toxinpred_script
        self.toxinpred_cwd = toxinpred_cwd
        self.model = model
        self.python_exe = python_exe

    def predict_raw(self, sequences):
        import pandas as pd
        n = len(sequences)
        mu = np.full(n, np.nan)
        sigma = np.full(n, self.base_sigma)

        with tempfile.TemporaryDirectory() as tmp:
            fasta_path = Path(tmp) / "in.fasta"
            out_path = Path(tmp) / "out.csv"
            with open(fasta_path, "w") as f:
                for i, seq in enumerate(sequences):
                    f.write(f">seq{i}\n{seq}\n")
            cmd = [
                self.python_exe, self.toxinpred_script,
                "-i", str(fasta_path),
                "-o", str(out_path),
                "-m", str(self.model),
                "-d", "2",  # display all peptides
            ]
            subprocess.run(cmd, check=True, capture_output=True, cwd=self.toxinpred_cwd)
            df = pd.read_csv(out_path)

            # Always use ML Score (continuous ET probability). Hybrid Score adds
            # MERCI motif bumps of ±0.5 and clips to [0,1], which saturates the
            # objective and destroys the gradient. PPV is a linear rescale of
            # Hybrid with the same problem.
            score_col = "ML Score"
            if score_col not in df.columns:
                raise RuntimeError(
                    f"ToxinPred3 output missing '{score_col}': {list(df.columns)}"
                )

            # ToxinPred3 reassigns IDs to Seq_1..Seq_n based on input order, but
            # writes the CSV in alphabetic order (Seq_1, Seq_10, Seq_100, ...).
            # Reorder by the numeric suffix to recover input order.
            id_col = next(
                (c for c in ("Subject", "PeptideID", "ID") if c in df.columns), None
            )
            if id_col is not None:
                nums = (
                    df[id_col].astype(str).str.extract(r"(\d+)$", expand=False).astype(int)
                )
                df = df.assign(_order=nums).sort_values("_order").reset_index(drop=True)

            probs = df[score_col].to_numpy()
            mu[:] = 1.0 - probs                   # higher = less toxic
            # Flat base_sigma calibrated to ToxinPred3's reported MCC ≈ 0.81 /
            # AUROC ≈ 0.98 (independent set). The Bernoulli sqrt(p(1-p)) we
            # used to add here overestimates per-candidate uncertainty ~5× for
            # this model because the model is far more confident than a coin
            # — it dominated sigma_total at ~96% on the dev set.
        return mu, sigma


# ---------------------------------------------------------------------------
# NetSolP (solubility) — E. coli solubility from ESM embeddings
# ---------------------------------------------------------------------------

class NetSolPPredictor(ObjectivePredictor):
    """
    Wraps the NetSolP standalone predict.py.

    Setup:
        git clone https://github.com/teevee112/NetSolP-1.0
        # Download pre-trained models from DTU webserver Downloads tab.

    Reported MCC ~0.40 on independent set.
    """

    name = "solubility"
    higher_is_better = True
    base_sigma = 0.3  # on the logit scale; see predict_raw

    def __init__(
        self,
        netsolp_root: str,
        model_type: str = "ESM12",       # "ESM12" (faster) or "ESM1b" (better)
        prediction_type: str = "S",      # "S"=solubility, "U"=usability, "SU"=both
        python_exe: str = "python",
    ):
        self.netsolp_root = Path(netsolp_root)
        self.model_type = model_type
        self.prediction_type = prediction_type
        self.python_exe = python_exe

    def predict_raw(self, sequences):
        import pandas as pd
        n = len(sequences)
        with tempfile.TemporaryDirectory() as tmp:
            fasta_path = Path(tmp) / "in.fasta"
            out_path = Path(tmp) / "out.csv"
            with open(fasta_path, "w") as f:
                for i, seq in enumerate(sequences):
                    f.write(f">seq{i}\n{seq}\n")
            cmd = [
                self.python_exe, "predict.py",
                "--FASTA_PATH", str(fasta_path),
                "--OUTPUT_PATH", str(out_path),
                "--MODEL_TYPE", self.model_type,
                "--PREDICTION_TYPE", self.prediction_type,
            ]
            subprocess.run(cmd, check=True, cwd=self.netsolp_root / "PredictionServer")
            df = pd.read_csv(out_path)

            # Report on the logit scale rather than sigmoid'd probabilities.
            # Sigmoid clusters confident predictions near 0/1 and loses
            # gradient there; the underlying logit is unbounded and ~linear
            # in the model's learned feature, which makes the Pareto solver
            # see real spread between high-solubility candidates.
            #
            # logit(mean_prob) ≡ mean(per-fold logits) here because predict.py
            # averages the pre-sigmoid ONNX outputs, then sigmoids — so we can
            # recover per-fold logits from the saved per-fold probabilities.
            fold_cols = [f"predicted_solubility_model_{i}" for i in range(5)]
            fold_probs = np.clip(df[fold_cols].to_numpy(), 1e-6, 1 - 1e-6)
            fold_logits = np.log(fold_probs / (1 - fold_probs))
            mu = fold_logits.mean(axis=1)
            sigma = fold_logits.std(axis=1, ddof=1) + self.base_sigma
        return mu, sigma


# ---------------------------------------------------------------------------
# Pre-computed energy adapter — wraps your existing ΔG / ΔΔG values
# ---------------------------------------------------------------------------

class PrecomputedEnergyResult:
    """Helper to wrap pre-computed energies as a PredictorResult."""

    @staticmethod
    def make(
        energies: Sequence[float],
        sigma: Optional[Sequence[float]] = None,
        default_sigma: float = 1.0,  # kcal/mol; tune to your source (FoldX ~1, ThermoMPNN ~1.1)
        name: str = "energy",
        higher_is_better: bool = False,  # lower energy = more stable, usually
    ) -> PredictorResult:
        mu = np.asarray(energies, dtype=float)
        if sigma is None:
            sigma = np.full_like(mu, default_sigma)
        else:
            sigma = np.asarray(sigma, dtype=float)
        valid = ~np.isnan(mu)
        return PredictorResult(
            name=name, mu=mu, sigma=sigma,
            higher_is_better=higher_is_better, valid=valid,
        )
