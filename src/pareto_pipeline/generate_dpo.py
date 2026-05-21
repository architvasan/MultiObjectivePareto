"""
Inference for the DPO-finetuned peptide MLM.

Loads the model (either a `save_pretrained` directory from train_dpo.py, or
the base model + a .safetensors weights file), masks the same positions that
DPO was trained on, and samples replacement residues from the MLM head.

The mutable-position spec mirrors train_dpo.py:
    "all"           -> every position is resampled
    "10-25,35-50"   -> inclusive ranges (0-indexed AA positions)
    "5,7,9,15-20"   -> mix of single positions and ranges

Default is the train_dpo default ("5-17,22-24,26-27,29-39,44-46"), so by
default inference perturbs the same residues the model was trained on and
leaves the fixed scaffold alone.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd
import torch
from safetensors import safe_open
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MUTABLE_POSITIONS = "5-17,22-24,26-27,29-39,44-46"


def parse_mutable_positions(spec: str, seq_len: int) -> List[int]:
    """Same grammar as train_dpo.parse_mutable_positions, but returns
    0-indexed AA positions (no token offset applied)."""
    if spec.strip().lower() == "all":
        return list(range(seq_len))
    positions: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            for p in range(int(lo), int(hi) + 1):
                positions.add(p)
        else:
            positions.add(int(part))
    bad = [p for p in positions if p < 0 or p >= seq_len]
    if bad:
        raise ValueError(
            f"Mutable positions out of range [0, {seq_len-1}]: {sorted(bad)}"
        )
    return sorted(positions)


def load_weights_safetensors(model, safetensors_path, device="cpu"):
    """Load weights from a .safetensors file into a PyTorch model."""
    state_dict = {}
    with safe_open(safetensors_path, framework="pt", device=device) as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)
    model.load_state_dict(state_dict)
    return model


@dataclass
class Generate:
    sequences: List[str]
    mutable_positions: str = DEFAULT_MUTABLE_POSITIONS
    n_seq_out: int = 10
    model_id: str = "Bo1015/proteinglm-1b-mlm"
    model_dir: Optional[str] = None
    model_weights: Optional[str] = None
    dedup: bool = True
    device: torch.device = field(
        default_factory=lambda: torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )

    def __post_init__(self):
        seq_lens = {len(s) for s in self.sequences}
        if len(seq_lens) != 1:
            raise ValueError(
                f"All input sequences must share a length; got {sorted(seq_lens)}"
            )
        self.seq_len = seq_lens.pop()
        self.positions = parse_mutable_positions(
            self.mutable_positions, self.seq_len
        )
        print(
            f"mutable positions ({len(self.positions)} of {self.seq_len}): "
            f"{self.positions}"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True, use_fast=True
        )

        load_from = self.model_dir or self.model_id
        print(f"loading model from {load_from}")
        self.model = AutoModelForMaskedLM.from_pretrained(
            load_from, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
        if self.model_weights is not None:
            print(f"overlaying weights from {self.model_weights}")
            self.model = load_weights_safetensors(
                self.model, self.model_weights, device="cpu"
            )
        self.model.to(self.device).eval()

    def mask_seq(self, seq: str) -> str:
        """Build the space-separated tokenizable string with <mask> at every
        mutable position. ProteinGLM expects per-residue tokens separated by
        spaces (matches train_dpo's get_tokenizable_seq)."""
        mask_tok = self.tokenizer.mask_token
        mutable = set(self.positions)
        toks = [mask_tok if i in mutable else aa for i, aa in enumerate(seq)]
        return " ".join(toks)

    def tokenize_seq(self, masked_seq: str):
        inputs = self.tokenizer(masked_seq, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        mask_indices = (input_ids == self.tokenizer.mask_token_id).nonzero(
            as_tuple=False
        )
        return input_ids, attention_mask, mask_indices

    def generate(self, input_ids, attention_mask, mask_indices) -> List[str]:
        """One forward pass; sample n_seq_out completions by drawing each
        masked position independently from softmax(logits). The forward is
        deterministic in eval mode, so re-running it per sample (as the
        antibody script does) would only repeat the same logits — we compute
        them once and resample."""
        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits[0].float()  # (seq_len, vocab)
            probs_at_masks = torch.softmax(
                logits[mask_indices[:, 1]], dim=-1
            )  # (n_masks, vocab)

        generated: List[str] = []
        base = input_ids.clone()
        positions = mask_indices[:, 1]
        for _ in tqdm(range(self.n_seq_out), leave=False):
            sampled = torch.multinomial(probs_at_masks, num_samples=1).squeeze(-1)
            ids = base.clone()
            ids[0, positions] = sampled
            decoded = self.tokenizer.decode(ids[0], skip_special_tokens=True)
            generated.append("".join(decoded.split()))
        return generated

    def run(self) -> pd.DataFrame:
        rows = []
        for src_idx, seq in enumerate(tqdm(self.sequences, desc="inputs")):
            masked = self.mask_seq(seq)
            input_ids, attention_mask, mask_indices = self.tokenize_seq(masked)
            if mask_indices.numel() == 0:
                # No mutable positions; emit the input as-is.
                rows.append(
                    {"source_idx": src_idx, "input_seq": seq, "generated_seq": seq}
                )
                continue
            outs = self.generate(input_ids, attention_mask, mask_indices)
            if self.dedup:
                outs = list(dict.fromkeys(outs))  # preserve order
            for out in outs:
                rows.append(
                    {"source_idx": src_idx, "input_seq": seq, "generated_seq": out}
                )
        return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Sample sequences from the DPO-finetuned peptide MLM."
    )
    ap.add_argument(
        "-i", "--input-csv", required=True,
        help="CSV with one column of input AA sequences (see --seq-col).",
    )
    ap.add_argument(
        "--seq-col", default="seq",
        help="Name of the sequence column in --input-csv (default: 'seq').",
    )
    ap.add_argument(
        "-o", "--output-csv", required=True,
        help="Path to write generated sequences (one row per sample).",
    )
    ap.add_argument(
        "-n", "--n-seq-out", type=int, default=10,
        help="Number of samples to draw per input sequence (default: 10).",
    )
    ap.add_argument(
        "--mutable-positions", default=DEFAULT_MUTABLE_POSITIONS,
        help=(
            "Positions to mask and resample. Same grammar as train_dpo: "
            "'all', '10-25,35-50', or '5,7,9,15-20'. Default mirrors "
            f"train_dpo: '{DEFAULT_MUTABLE_POSITIONS}'."
        ),
    )
    ap.add_argument(
        "--model-id", default="Bo1015/proteinglm-1b-mlm",
        help="Base HF model id (also used for the tokenizer).",
    )
    ap.add_argument(
        "--model-dir", default=None,
        help=(
            "Directory of a fine-tuned model written by save_pretrained "
            "(e.g. weights/dpo_peptide or one of its checkpoint_dir/epoch_E "
            "subfolders). If given, used in place of --model-id for the "
            "model weights; the tokenizer still comes from --model-id."
        ),
    )
    ap.add_argument(
        "--model-weights", default=None,
        help=(
            "Optional .safetensors file to overlay onto the loaded model. "
            "Useful for the raw-state-dict checkpoints train_dpo can also "
            "consume via its own --model-weights."
        ),
    )
    ap.add_argument(
        "--no-dedup", action="store_true",
        help="By default duplicate sampled sequences are collapsed per input. "
             "Pass this to keep all n_seq_out draws (including duplicates).",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.seq_col not in df.columns:
        raise ValueError(
            f"Input CSV missing column '{args.seq_col}'. "
            f"Available: {list(df.columns)}"
        )
    sequences = df[args.seq_col].astype(str).tolist()
    print(f"loaded {len(sequences)} input sequences from {args.input_csv}")

    gen = Generate(
        sequences=sequences,
        mutable_positions=args.mutable_positions,
        n_seq_out=args.n_seq_out,
        model_id=args.model_id,
        model_dir=args.model_dir,
        model_weights=args.model_weights,
        dedup=not args.no_dedup,
    )
    out_df = gen.run()
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"wrote {len(out_df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
