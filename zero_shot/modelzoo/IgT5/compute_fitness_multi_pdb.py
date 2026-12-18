from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "IgBert"))

from paired_input import parse_cli, score_table, apply_changes

if TYPE_CHECKING:
    import torch


class IgT5Engine:
    def __init__(
        self,
        model_path: str,
        cache_dir: str,
        *,
        device: Optional[str] = None,
        use_fp16_infer: bool = False,
    ) -> None:
        from transformers import T5EncoderModel, T5Tokenizer
        from dms_utils import sanitize_sequence, sha256_upper
        import torch

        self.normalize = sanitize_sequence
        self.digest = sha256_upper
        self.device = (
            torch.device(device)
            if device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_fp16_infer = bool(use_fp16_infer and self.device.type == "cuda")

        print(f"Loading model from: {model_path}")
        print(f"Device: {self.device}. FP16 inference: {self.use_fp16_infer}")

        # IgT5 uses T5Tokenizer with do_lower_case=False
        self.tokenizer = T5Tokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            do_lower_case=False
        )

        # IgT5 uses T5EncoderModel
        self.model = (
            T5EncoderModel.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True
            )
            .to(self.device)
            .eval()
        )

        if self.use_fp16_infer:
            self.model = self.model.half()

        self.cache_dir = cache_dir

        os.makedirs(os.path.join(cache_dir, "wt"), exist_ok=True)

    def get_log_probs(self, sequence_heavy: str, sequence_light: str) -> torch.Tensor:
        """
        Get encoder embeddings for paired antibody sequences.

        Args:
            sequence_heavy: Heavy chain sequence string.
            sequence_light: Light chain sequence string.

        Returns:
            CPU tensor of shape [L, D] where L is total sequence length (heavy + light)
            and D is the embedding dimension, stored in float16 for efficiency.
        """
        import torch
        from filelock import FileLock
        seq_heavy = self.normalize(sequence_heavy)
        seq_light = self.normalize(sequence_light)

        # Create a unique hash for the paired sequence
        combined_seq = seq_heavy + "|" + seq_light
        seq_hash = self.digest(combined_seq)

        cache_path = os.path.join(self.cache_dir, "wt", f"{seq_hash}.pt")
        lock_path = cache_path + ".lock"

        with FileLock(lock_path):
            if os.path.exists(cache_path):
                return torch.load(cache_path, map_location="cpu")

            embeddings = self._compute_embeddings(seq_heavy, seq_light)

            # Cache as float16 on CPU
            embeddings_cpu = embeddings.detach().to("cpu").half()
            torch.save(embeddings_cpu, cache_path)
            return embeddings_cpu

    def _compute_embeddings(self, sequence_heavy: str, sequence_light: str) -> torch.Tensor:
        """
        Compute residue embeddings for paired antibody sequences.

        The IgT5 tokenizer expects input of the form: "V Q L ... S S </s> E V V ... I K"
        with space-separated amino acids and </s> separator between heavy and light chains.

        Args:
            sequence_heavy: Heavy chain sequence.
            sequence_light: Light chain sequence.

        Returns:
            Tensor of shape [L, D] where L is the combined sequence length.
        """
        # Format sequences as expected by IgT5: space-separated with </s> separator
        import torch
        paired_sequence = ' '.join(sequence_heavy) + ' </s> ' + ' '.join(sequence_light)

        # Tokenize
        tokens = self.tokenizer.batch_encode_plus(
            [paired_sequence],
            add_special_tokens=True,
            padding=True,
            return_tensors="pt",
            return_special_tokens_mask=True
        )

        # Move to device
        input_ids = tokens['input_ids'].to(self.device)
        attention_mask = tokens['attention_mask'].to(self.device)

        if (input_ids == self.tokenizer.unk_token_id).any().item():
            raise ValueError("IgT5 unrecognized sequence token")
        # Get embeddings from encoder
        with torch.inference_mode():
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            residue_embeddings = output.last_hidden_state[0]  # [T, D]

        # Mask out special tokens (as per IgT5 documentation)
        special_tokens_mask = tokens["special_tokens_mask"][0].to(self.device)
        # Preserve the archived tokenizer mask for the embedding-distance calculation.
        residue_embeddings = residue_embeddings[special_tokens_mask == 0]
        if not len(residue_embeddings):
            raise ValueError("IgT5 tokenizer returned no residue embeddings")

        return residue_embeddings


def compute_pseudolikelihood_score(
    embeddings_wt: torch.Tensor,
    embeddings_mut: torch.Tensor,
) -> float:
    """Negative mean squared difference between aligned encoder representations."""
    if embeddings_wt.shape != embeddings_mut.shape:
        raise ValueError("unaligned IgT5 embeddings")
    return -((embeddings_wt.float() - embeddings_mut.float()) ** 2).mean().item()


def score_mutations(
    global_mut_heavy: str,
    global_mut_light: str,
    *,
    sequence_heavy: str,
    sequence_light: str,
    engine: IgT5Engine,
    offset_idx: int = 1,
    strict_wt_check: bool = True,
    input_csv: Optional[str] = None,
    context: Optional[str] = None
) -> float:
    """
    Score mutations by comparing WT and mutant embeddings.

    Args:
        global_mut_heavy: Mutation string for heavy chain, e.g. "H91Y:K120A".
        global_mut_light: Mutation string for light chain.
        sequence_heavy: WT heavy chain sequence.
        sequence_light: WT light chain sequence.
        engine: IgT5Engine instance.
        offset_idx: Position offset (usually 1).
        strict_wt_check: Whether to verify WT residues match.
        input_csv: Optional input file name for error messages.
        context: Optional context string for error messages.

    Returns:
        A float score.
    """
    if not strict_wt_check:
        raise ValueError("WT validation cannot be disabled")
    mh = apply_changes(sequence_heavy, global_mut_heavy, offset_idx)
    ml = apply_changes(sequence_light, global_mut_light, offset_idx)
    if (mh, ml) == (sequence_heavy, sequence_light):
        return 0.0
    return compute_pseudolikelihood_score(
        engine.get_log_probs(sequence_heavy, sequence_light),
        engine.get_log_probs(mh, ml),
    )


def main():
    args, rows, pairs = parse_cli("IgT5")

    def score(engine, pair):
        return score_mutations(pair.heavy_mut, pair.light_mut, sequence_heavy=pair.heavy,
                               sequence_light=pair.light, engine=engine, offset_idx=args.offset)

    score_table(args, rows, pairs, "igt5_score", "wt", IgT5Engine, score)


if __name__ == "__main__":
    main()
