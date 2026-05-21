"""
DPO fine-tuning for peptide design models.

Reads preference pairs (preferred_seq, dispreferred_seq) from a CSV produced
by dpo_pairs.py and fine-tunes a protein language model with DPO loss.

Adapted from an antibody-CDR version: the antibody-specific abnumber-based
CDR detection is replaced with a configurable mutable-positions interface,
so this works on any fixed-length peptide library where only certain
positions are allowed to mutate.

Mutable positions are specified via --mutable-positions:
  "all"           -> every residue contributes to the DPO loss (default)
  "10-25,35-50"   -> ranges (inclusive, 0-indexed AA positions)
  "5,7,9,15-20"   -> mix of individual positions and ranges

The DPO loss is computed only on logits at those positions, so the model
learns preference signal restricted to the mutable region — the fixed
scaffold residues don't contribute to the gradient.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer, get_scheduler
import wandb

from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[2]


# -- helpers -----------------------------------------------------------------

def get_tokenizable_seq(seq: str) -> str:
    """ProteinGLM tokenizer expects space-separated residues."""
    return " ".join(list(seq))


def batch_get_tokenizable_seq(seqs: List[str]) -> List[str]:
    return [get_tokenizable_seq(s) for s in seqs]


def parse_mutable_positions(spec: str, seq_len: int,
                            token_offset: int = 1) -> torch.Tensor:
    """
    Parse --mutable-positions into a LongTensor of TOKEN indices.

    spec:        "all" or comma-separated AA positions / ranges
                 (e.g. "10-25,35,40-45")
    seq_len:     length of the raw AA sequence (used to expand "all" and
                 to range-check explicit positions)
    token_offset: how many special tokens precede the first residue
                  (1 for a leading [CLS]; 0 if none)

    Returns sorted 1D LongTensor of token positions. These are the positions
    fed to batch_seq_logprobs to restrict the DPO loss to mutable residues.
    """
    if spec.strip().lower() == "all":
        aa_positions = list(range(seq_len))
    else:
        positions = set()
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
            raise ValueError(f"Mutable positions out of range [0, {seq_len-1}]: {sorted(bad)}")
        aa_positions = sorted(positions)
    token_positions = [p + token_offset for p in aa_positions]
    return torch.tensor(token_positions, dtype=torch.long)


def load_weights_safetensors(model, safetensors_path, device="cpu"):
    """Load weights from a .safetensors file into a PyTorch model."""
    state_dict = {}
    with safe_open(safetensors_path, framework="pt", device=device) as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)
    model.load_state_dict(state_dict)
    return model


# -- DPO trainer -------------------------------------------------------------

class DPOInstruct:
    """DPO fine-tuner restricted to a configurable set of token positions."""

    def __init__(self, model, ref_model, tokenizer, device,
                 batch_size, epochs, beta, context_length, learning_rate,
                 fscheduler: bool = False, fprint: bool = False,
                 indices: Optional[torch.Tensor] = None,
                 checkpoint_dir: Optional[str] = None,
                 save_every_n_steps: int = 200,
                 keep_last_n: int = 0):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.beta = beta
        self.context_length = context_length
        self.device = device

        self.learning_rate = learning_rate
        self.optimizer = AdamW(self.model.parameters(), lr=self.learning_rate)

        self.batch_size = batch_size
        self.epochs = epochs
        self.fscheduler = fscheduler
        self.fprint = fprint

        # Indices = token positions (already offset for [CLS]) where the
        # DPO loss is computed. None = full sequence.
        self.indices = indices

        # Checkpointing: save every `save_every_n_steps` optimizer steps and
        # at the end of each epoch under `checkpoint_dir`. If checkpoint_dir
        # is None, no intermediate checkpoints are written.
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.save_every_n_steps = save_every_n_steps
        # keep_last_n applies independently to step- and epoch-tagged
        # checkpoints so per-epoch milestones aren't evicted by the more
        # frequent step saves. 0 = keep all.
        self.keep_last_n = keep_last_n
        self._step_ckpts: List[Path] = []
        self._epoch_ckpts: List[Path] = []

    def batch_logits_labels(self, fmodel, preferred_tokenizable_batch,
                            unpreferred_tokenizable_batch):
        """Tokenize both batches, mask the mutable positions, forward.

        Masking the mutable positions before the forward pass matches
        generate_dpo.py inference: at the loss positions the model must
        predict the true AA from the surrounding scaffold context, not
        copy it from the input. Without this, the model trivially drives
        log-prob of the input sequence up by attending to its own tokens,
        the DPO loss collapses to ~0, and nothing about the masked-
        prediction distribution actually moves — which is exactly what
        the score-distribution diagnostic showed.

        Labels are kept as the *unmasked* token ids so gather() targets
        the true AA. self.indices is None → full-sequence MLM (no masking).
        """
        preferred_tokens = self.tokenizer(
            preferred_tokenizable_batch,
            max_length=self.context_length,
            padding="max_length",
            return_tensors="pt",
        )
        unpreferred_tokens = self.tokenizer(
            unpreferred_tokenizable_batch,
            max_length=self.context_length,
            padding="max_length",
            return_tensors="pt",
        )

        preferred_labels = preferred_tokens["input_ids"].to(self.device)
        unpreferred_labels = unpreferred_tokens["input_ids"].to(self.device)

        pref_input_ids = preferred_labels.clone()
        unpref_input_ids = unpreferred_labels.clone()
        if self.indices is not None:
            mask_id = self.tokenizer.mask_token_id
            if mask_id is None:
                raise RuntimeError(
                    "Tokenizer has no mask_token_id; cannot mask mutable "
                    "positions during DPO. Use an MLM tokenizer."
                )
            idx = self.indices.to(self.device)
            pref_input_ids[:, idx] = mask_id
            unpref_input_ids[:, idx] = mask_id

        preferred_logits = fmodel(
            pref_input_ids,
            attention_mask=preferred_tokens["attention_mask"].to(self.device),
        ).logits

        unpreferred_logits = fmodel(
            unpref_input_ids,
            attention_mask=unpreferred_tokens["attention_mask"].to(self.device),
        ).logits

        if self.fprint:
            print(f"preferred logits dtype: {preferred_logits.dtype}")
            print(f"unpreferred logits dtype: {unpreferred_logits.dtype}")

        return preferred_logits, unpreferred_logits, preferred_labels, unpreferred_labels

    def batch_seq_logprobs(self, logits, labels):
        """Sequence log-prob restricted to self.indices (if set).

        MLM convention: logits at position i predict the token at position i
        (no causal shift). The previous `logits[:, :-1]` + `labels[:, 1:]`
        was a causal-LM idiom that misaligned the targets here.
        """
        if self.indices is not None:
            logits = logits[:, self.indices, :]
            labels = labels[:, self.indices].clone()
        else:
            labels = labels.clone()

        logits_logsoftmax = logits.log_softmax(-1)
        loss_mask = labels != self.tokenizer.pad_token_id

        logprobs = torch.gather(
            logits_logsoftmax, dim=2, index=labels.unsqueeze(2)
        ).squeeze(2)

        seq_logprobs = (logprobs * loss_mask).sum(-1)
        seq_logprobs_norm = (logprobs * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1)

        if self.fprint:
            print(f"labels shape: {labels.shape}, loss_mask shape: {loss_mask.shape}")
            print(f"seq_logprobs shape: {logprobs.shape}")

        return seq_logprobs, logprobs, seq_logprobs_norm, loss_mask.sum(-1)

    def loss_function_dpo(self, preferred_logprobs, unpreferred_logprobs,
                          ref_preferred_logprobs, ref_unpreferred_logprobs):
        preferred_ratio = preferred_logprobs - ref_preferred_logprobs
        unpreferred_ratio = unpreferred_logprobs - ref_unpreferred_logprobs
        scaled = self.beta * (preferred_ratio - unpreferred_ratio)
        losses = -F.logsigmoid(scaled)
        preferred_rewards = (self.beta * preferred_ratio).detach()
        unpreferred_rewards = (self.beta * unpreferred_ratio).detach()
        return losses, preferred_rewards, unpreferred_rewards

    def compute_dpo_loss(self, preferred_batch, unpreferred_batch):
        pref_logits, unpref_logits, pref_labels, unpref_labels = self.batch_logits_labels(
            self.model, preferred_batch, unpreferred_batch
        )
        preferred_logps, _, _, _ = self.batch_seq_logprobs(pref_logits, pref_labels)
        unpreferred_logps, _, _, _ = self.batch_seq_logprobs(unpref_logits, unpref_labels)

        with torch.no_grad():
            ref_pref_logits, ref_unpref_logits, pref_labels, unpref_labels = self.batch_logits_labels(
                self.ref_model, preferred_batch, unpreferred_batch
            )
            ref_pref_logps, _, _, _ = self.batch_seq_logprobs(ref_pref_logits, pref_labels)
            ref_unpref_logps, _, _, _ = self.batch_seq_logprobs(ref_unpref_logits, unpref_labels)

        losses, pref_rewards, unpref_rewards = self.loss_function_dpo(
            preferred_logps, unpreferred_logps, ref_pref_logps, ref_unpref_logps
        )
        rewards = (pref_rewards > unpref_rewards).float().cpu().mean()
        return losses.mean(), rewards

    def train(self, tokenized_preferred, tokenized_unpreferred,
              proj_name="dpo-peptide", run_name="run-1",
              model_name="proteinglm-1b-mlm"):
        wandb.init(project=proj_name, name=run_name, config={
            "model": model_name,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "beta": self.beta,
            "n_mutable_positions": int(self.indices.numel()) if self.indices is not None else "all",
        })

        bs, epochs = self.batch_size, self.epochs
        steps = min(len(tokenized_preferred), len(tokenized_unpreferred)) // bs
        total_steps = steps * epochs
        warmup_steps = int(0.03 * total_steps)
        print(f"steps/epoch: {steps}, epochs: {epochs}, bs: {bs}, total: {total_steps}")

        self.scheduler = get_scheduler(
            "linear", optimizer=self.optimizer,
            num_warmup_steps=warmup_steps, num_training_steps=total_steps,
        )

        self.model.train()
        self.ref_model.eval()

        losst, rewardt = [], []
        loss_epoch, reward_epoch = [], []

        global_step = 0
        for epoch in range(epochs):
            for step in range(steps):
                pref_batch = tokenized_preferred[step * bs:(step + 1) * bs]
                unpref_batch = tokenized_unpreferred[step * bs:(step + 1) * bs]

                loss, reward = self.compute_dpo_loss(pref_batch, unpref_batch)
                print(f"epoch {epoch} step {step}: loss={loss.item():.4f} reward={reward:.4f}")
                wandb.log({"loss": loss.item(), "reward": reward, "step": step})
                losst.append(loss.item())
                rewardt.append(reward)

                loss.backward()
                self.optimizer.step()
                if self.fscheduler:
                    self.scheduler.step()
                self.optimizer.zero_grad()

                global_step += 1
                if (self.checkpoint_dir is not None
                        and self.save_every_n_steps > 0
                        and global_step % self.save_every_n_steps == 0):
                    self._save_checkpoint(f"step_{global_step}", self._step_ckpts)

            wandb.log({"loss_ep": loss.item(), "reward_ep": reward, "epoch": epoch})
            loss_epoch.append(float(np.mean(losst)))
            reward_epoch.append(float(np.mean(rewardt)))

            if self.checkpoint_dir is not None:
                self._save_checkpoint(f"epoch_{epoch}", self._epoch_ckpts)

        return losst, rewardt, loss_epoch, reward_epoch

    def _save_checkpoint(self, tag: str, tracked: List[Path]) -> None:
        """Save model weights to {checkpoint_dir}/{tag}/ and rotate `tracked`."""
        out = self.checkpoint_dir / tag
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out))
        print(f"[checkpoint] saved {tag} -> {out}")
        tracked.append(out)
        if self.keep_last_n > 0:
            while len(tracked) > self.keep_last_n:
                old = tracked.pop(0)
                shutil.rmtree(old, ignore_errors=True)
                print(f"[checkpoint] rotated out {old.name}")


# -- runner ------------------------------------------------------------------

def run(model_id, pref_seqs, unpref_seqs, lr, beta, mbs, epochs, context,
        best_model_path, indices=None, model_weights=None,
        checkpoint_dir=None, save_every_n_steps=200, keep_last_n=0):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16)
    ref_model = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=True,
                                                     torch_dtype=torch.bfloat16)

    if model_weights is not None:
        model = load_weights_safetensors(model, model_weights, device="cuda")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    model.to(device); ref_model.to(device)

    pref_tok = batch_get_tokenizable_seq(pref_seqs)
    unpref_tok = batch_get_tokenizable_seq(unpref_seqs)

    # Sanity check: confirm token offset matches the tokenizer's special-token
    # prefix. Print the first 5 tokens of the first preferred sequence so the
    # AA-position → token-position mapping is verifiable at a glance.
    _probe = tokenizer(pref_tok[0], return_tensors="pt")["input_ids"][0]
    _decoded = tokenizer.convert_ids_to_tokens(_probe[:5].tolist())
    print(f"\n[tokenizer probe] first 5 tokens of seq[0]: {_decoded}")
    print(f"  AA at position 0 = '{pref_seqs[0][0]}'; "
          f"if it appears at token index 1, --token-offset 1 is correct.\n")

    dpo = DPOInstruct(model, ref_model, tokenizer, device,
                      mbs, epochs, beta, context, lr,
                      fscheduler=True, indices=indices,
                      checkpoint_dir=checkpoint_dir,
                      save_every_n_steps=save_every_n_steps,
                      keep_last_n=keep_last_n)
    losst, rewardt, loss_epoch, reward_epoch = dpo.train(pref_tok, unpref_tok)
    dpo.model.save_pretrained(best_model_path)
    return losst, rewardt, loss_epoch, reward_epoch


def main():
    ap = argparse.ArgumentParser(description="DPO fine-tuning for peptide design")
    ap.add_argument("--pairs-csv",
                    default=str(REPO_ROOT / "outputs" / "dpo_pairs.csv"),
                    help="CSV with preferred_seq and dispreferred_seq columns "
                         "(output of dpo_pairs).")
    ap.add_argument("--output-weights",
                    default=str(REPO_ROOT / "weights" / "dpo_peptide"),
                    help="Path to save the fine-tuned model.")
    ap.add_argument("--mutable-positions",
                    default="5-17,22-24,26-27,29-39,44-46",
                    help="AA positions allowed to mutate. Format: \"all\", "
                         "\"10-25,35-50\", or \"5,7,9,15-20\". 0-indexed. "
                         "Loss is computed only on these positions; fixed "
                         "scaffold residues don't contribute to the gradient. "
                         "Default is the auto-detected mutable region for "
                         "this developable-peptide library (32 of 58 positions): "
                         "fixed scaffold is VDNKF (0-4), LPNL (18-21), Q (25), "
                         "A (28), SANL (40-43), AKKLNDAQAPK (47-57).")
    ap.add_argument("--model-id", default="Bo1015/proteinglm-1b-mlm")
    ap.add_argument("--model-weights", default=None,
                    help="Optional path to .safetensors checkpoint to load "
                         "into the trainable model before fine-tuning.")
    ap.add_argument("--token-offset", type=int, default=1,
                    help="Tokens prepended before the first residue (1 for "
                         "[CLS]/[BOS], 0 if none). The mutable AA positions "
                         "are shifted by this to index into the tokenized "
                         "sequence.")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.1,
                    help="DPO KL coefficient. Standard DPO is 0.1; higher "
                         "(β=0.9) makes loss collapse fast without moving "
                         "the masked-prediction distribution meaningfully.")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--context-length", type=int, default=256)
    ap.add_argument("--max-pairs", type=int, default=None,
                    help="Cap on number of training pairs (after shuffling). "
                         "Useful for quick smoke tests.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint-dir", default=None,
                    help="Directory for intermediate checkpoints. Saves are "
                         "written to {checkpoint_dir}/step_{N}/ every "
                         "--save-every-n-steps optimizer steps and to "
                         "{checkpoint_dir}/epoch_{E}/ at the end of each "
                         "epoch. Defaults to {output_weights}/checkpoints "
                         "if not provided.")
    ap.add_argument("--save-every-n-steps", type=int, default=200,
                    help="Save a checkpoint every N optimizer steps "
                         "(in addition to per-epoch saves). Set to 0 to "
                         "disable step-based checkpointing.")
    ap.add_argument("--keep-last-n", type=int, default=0,
                    help="Retain only the last N step-checkpoints and the "
                         "last N epoch-checkpoints (rotated independently). "
                         "0 = keep all.")
    args = ap.parse_args()

    df = pd.read_csv(args.pairs_csv)
    if "preferred_seq" not in df.columns or "dispreferred_seq" not in df.columns:
        raise ValueError(f"{args.pairs_csv} must have preferred_seq and "
                         f"dispreferred_seq columns. Got: {list(df.columns)}")
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    if args.max_pairs is not None:
        df = df.head(args.max_pairs)
    print(f"Loaded {len(df)} pairs from {args.pairs_csv}")

    pref_seqs = df["preferred_seq"].tolist()
    unpref_seqs = df["dispreferred_seq"].tolist()

    # All sequences in this dataset are fixed-length; derive from first pair.
    seq_len = len(pref_seqs[0])
    bad = [s for s in pref_seqs + unpref_seqs if len(s) != seq_len]
    if bad:
        raise ValueError(f"Mixed sequence lengths; expected {seq_len}, "
                         f"got {len(bad)} differing pairs. "
                         "This DPO setup assumes a fixed-length library.")

    indices = parse_mutable_positions(args.mutable_positions, seq_len,
                                      token_offset=args.token_offset)
    print(f"Mutable positions: {len(indices)} of {seq_len} "
          f"({100*len(indices)/seq_len:.1f}%)")

    checkpoint_dir = args.checkpoint_dir or str(
        Path(args.output_weights) / "checkpoints"
    )

    run(model_id=args.model_id,
        pref_seqs=pref_seqs, unpref_seqs=unpref_seqs,
        lr=args.lr, beta=args.beta,
        mbs=args.batch_size, epochs=args.epochs, context=args.context_length,
        best_model_path=args.output_weights,
        indices=indices, model_weights=args.model_weights,
        checkpoint_dir=checkpoint_dir,
        save_every_n_steps=args.save_every_n_steps,
        keep_last_n=args.keep_last_n)


if __name__ == "__main__":
    main()
