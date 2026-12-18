from __future__ import annotations

import os
from typing import Optional, TYPE_CHECKING

from paired_input import parse_cli, score_table, substitutions

if TYPE_CHECKING:
    import torch
    from transformers import BertTokenizer


class IgBertEngine:
    def __init__(
        self,
        model_path: str,
        cache_dir: str,
        *,
        device: Optional[str] = None,
        use_fp16_infer: bool = False,
    ) -> None:
        from transformers import BertForMaskedLM, BertTokenizer
        from dms_utils import compute_overlap_weights, sanitize_sequence, sha256_upper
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

        self.tokenizer = BertTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            do_lower_case=False
        )

        self.model = (
            BertForMaskedLM.from_pretrained(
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
        os.makedirs(os.path.join(cache_dir, "masked"), exist_ok=True)

        self.window_size: int = int(getattr(self.model.config, "max_position_embeddings", 1024))
        self.vocab_size: int = int(self.model.config.vocab_size)
        self.mask_token_id: int = int(self.tokenizer.mask_token_id)

        w = compute_overlap_weights(self.window_size)
        self.window_weights = torch.tensor(w, device=self.device, dtype=torch.float32)

    def _format_paired_sequence(self, sequence_heavy: str, sequence_light: str) -> str:
        """
        Format paired sequences following IgBert documentation.

        Example: "V Q L ... S S [SEP] E V V ... I K"

        Args:
            sequence_heavy: Heavy chain sequence.
            sequence_light: Light chain sequence.

        Returns:
            Formatted string with space-separated amino acids and [SEP] separator.
        """
        return ' '.join(sequence_heavy) + ' [SEP] ' + ' '.join(sequence_light)

    def get_log_probs(
        self, sequence_heavy: str, sequence_light: str, mode: str
    ) -> torch.Tensor:
        """
        Get (and cache) per-residue log-probabilities for paired antibody sequences.

        Args:
            sequence_heavy: Heavy chain sequence string.
            sequence_light: Light chain sequence string.
            mode: "wt" or "masked".

        Returns:
            CPU tensor of shape [L, V] in float16 for storage efficiency.
            Special tokens (CLS/SEP at boundaries) have been removed.
        """
        import torch
        from filelock import FileLock
        seq_heavy = self.normalize(sequence_heavy)
        seq_light = self.normalize(sequence_light)

        # Create a unique hash for the paired sequence
        combined_seq = seq_heavy + "|" + seq_light
        seq_hash = self.digest(combined_seq)

        cache_path = os.path.join(self.cache_dir, mode, f"{seq_hash}.pt")
        lock_path = cache_path + ".lock"

        with FileLock(lock_path):
            if os.path.exists(cache_path):
                return torch.load(cache_path, map_location="cpu")

            if mode == "wt":
                log_probs = self._compute_wt(seq_heavy, seq_light)
            elif mode == "masked":
                log_probs = self._compute_masked(seq_heavy, seq_light)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            # Cache as float16 on CPU
            log_probs_cpu = log_probs.detach().to("cpu").half()
            torch.save(log_probs_cpu, cache_path)
            return log_probs_cpu

    def _model_forward_log_probs(self, input_ids_1d: torch.Tensor) -> torch.Tensor:
        """
        Run the model on a 1D token id tensor and return log-probabilities.

        Args:
            input_ids_1d: Tensor of shape [T] on self.device.

        Returns:
            Log-probabilities tensor of shape [T, V] on self.device, float32.
        """
        import torch
        with torch.inference_mode():
            if self.use_fp16_infer:
                # Keep output in float32 for stable log_softmax
                logits = self.model(input_ids_1d.unsqueeze(0)).logits[0].float()
            else:
                logits = self.model(input_ids_1d.unsqueeze(0)).logits[0]
            return torch.log_softmax(logits, dim=-1)

    def _compute_wt(self, sequence_heavy: str, sequence_light: str) -> torch.Tensor:
        """
        WT mode: compute log probs for the full wildtype paired sequence.

        Returns:
            GPU tensor [L, V] in float32, where L = len(heavy) + len(light) + 1 (for middle [SEP]).
        """
        # Format with [SEP] separator as per documentation
        import torch
        paired_sequence = self._format_paired_sequence(sequence_heavy, sequence_light)

        inputs = self.tokenizer(paired_sequence, return_tensors="pt", add_special_tokens=True)
        input_ids = inputs["input_ids"][0].to(self.device)  # [T]
        T = int(input_ids.size(0))

        if T != len(sequence_heavy) + len(sequence_light) + 3:
            raise ValueError("IgBert tokenizer did not preserve H/[SEP]/L offsets")
        # Short sequence
        if T <= self.window_size:
            lprobs = self._model_forward_log_probs(input_ids)
            return lprobs[1:-1, :]  # remove CLS and final SEP

        # Long sequence overlapping aggregation
        token_accum = torch.zeros((T, self.vocab_size), device=self.device, dtype=torch.float32)
        weight_accum = torch.zeros((T,), device=self.device, dtype=torch.float32)

        stride = max(1, (self.window_size // 2) - 1)
        start_left = 0
        end_left = self.window_size - 1

        start_right = (T - 1) - self.window_size + 1
        end_right = T - 1

        while True:
            # Left window
            chunk_left = input_ids[start_left : end_left + 1]
            w_left = self.window_weights[: chunk_left.size(0)]
            lprobs_left = self._model_forward_log_probs(chunk_left)
            token_accum[start_left : end_left + 1] += lprobs_left * w_left.unsqueeze(-1)
            weight_accum[start_left : end_left + 1] += w_left

            # Right window
            chunk_right = input_ids[start_right : end_right + 1]
            w_right = self.window_weights[: chunk_right.size(0)]
            lprobs_right = self._model_forward_log_probs(chunk_right)
            token_accum[start_right : end_right + 1] += lprobs_right * w_right.unsqueeze(-1)
            weight_accum[start_right : end_right + 1] += w_right

            # Overlap check
            if end_left > start_right:
                break

            start_left += stride
            end_left += stride
            start_right -= stride
            end_right -= stride

        # Center patch if needed
        final_overlap = end_left - start_right + 1
        if final_overlap < stride:
            start_center = max(0, (T // 2) - (self.window_size // 2))
            end_center = min(T - 1, start_center + self.window_size - 1)
            chunk_center = input_ids[start_center : end_center + 1]
            w_center = self.window_weights[: chunk_center.size(0)]
            lprobs_center = self._model_forward_log_probs(chunk_center)

            token_accum[start_center : end_center + 1] += lprobs_center * w_center.unsqueeze(-1)
            weight_accum[start_center : end_center + 1] += w_center

        # Normalize
        weight_accum = torch.clamp(weight_accum, min=1e-6)
        final_lprobs = token_accum / weight_accum.unsqueeze(-1)

        return final_lprobs[1:-1, :]  # remove CLS and final SEP

    def _compute_masked(
        self, sequence_heavy: str, sequence_light: str, batch_size: int = 1280
    ) -> torch.Tensor:
        """
        Masked-marginals with optimal window slicing, batched over positions.

        Returns:
            GPU tensor [L, V] in float32, where L = len(heavy) + len(light) + 1 (for middle [SEP]).
        """
        # Format with [SEP] separator
        import torch
        paired_sequence = self._format_paired_sequence(sequence_heavy, sequence_light)

        inputs = self.tokenizer(paired_sequence, return_tensors="pt", add_special_tokens=True)
        input_ids_full = inputs["input_ids"][0].to(self.device)  # [T]
        T = int(input_ids_full.size(0))

        if T != len(sequence_heavy) + len(sequence_light) + 3:
            raise ValueError("IgBert tokenizer did not preserve H/[SEP]/L offsets")
        # L includes the middle [SEP] token and all amino acids
        L = len(sequence_heavy) + len(sequence_light) + 1  # +1 for middle [SEP]
        V = self.vocab_size
        W = self.window_size
        half = W // 2

        final_lprobs = torch.empty((L, V), device=self.device, dtype=torch.float32)

        # Residue token indices: skip [CLS] at position 0, process positions 1 to L
        token_idx_all = torch.arange(1, L + 1, device=self.device, dtype=torch.long)

        # Pre-create arange for window offsets
        win_offsets = torch.arange(W, device=self.device, dtype=torch.long)

        for b0 in range(0, L, batch_size):
            tok = token_idx_all[b0 : b0 + batch_size]  # [B]
            B = int(tok.numel())

            if T <= W:
                # Full-sequence batching
                batch_ids = input_ids_full.unsqueeze(0).expand(B, T).clone()  # [B, T]
                batch_ids[torch.arange(B, device=self.device), tok] = self.mask_token_id

                with torch.inference_mode():
                    logits = self.model(input_ids=batch_ids).logits  # [B, T, V]
                    logits_at_mask = logits[torch.arange(B, device=self.device), tok, :]
                    lprobs = torch.log_softmax(logits_at_mask.float(), dim=-1)  # [B, V]

                final_lprobs[b0 : b0 + B] = lprobs
            else:
                # Optimal-window batching
                starts = torch.clamp(tok - half, min=0, max=T - W)  # [B]
                idx = starts.unsqueeze(1) + win_offsets.unsqueeze(0)  # [B, W]
                batch_ids = input_ids_full[idx].clone()  # [B, W]
                mask_pos = tok - starts  # [B] in [0..W-1]
                batch_ids[torch.arange(B, device=self.device), mask_pos] = self.mask_token_id

                with torch.inference_mode():
                    logits = self.model(input_ids=batch_ids).logits  # [B, W, V]
                    logits_at_mask = logits[
                        torch.arange(B, device=self.device), mask_pos, :
                    ]  # [B, V]
                    lprobs = torch.log_softmax(logits_at_mask.float(), dim=-1)  # [B, V]

                final_lprobs[b0 : b0 + B] = lprobs

        return final_lprobs


def score_mutation_delta_logprob(
    global_mut_heavy: str,
    global_mut_light: str,
    *,
    sequence_heavy: str,
    sequence_light: str,
    log_probs_cpu: torch.Tensor,
    tokenizer: BertTokenizer,
    offset_idx: int = 1,
    strict_wt_check: bool = True,
    input_csv: Optional[str] = None,
    context: Optional[str] = None
) -> float:
    """
    Score mutations by sum of delta log-probabilities.

    Note: log_probs_cpu includes the middle [SEP] token at position len(heavy).

    Returns:
        A Python float score.
    """
    if not strict_wt_check:
        raise ValueError("WT validation cannot be disabled")
    if len(log_probs_cpu) != len(sequence_heavy) + 1 + len(sequence_light):
        raise ValueError("IgBert positional length mismatch")
    lprobs = log_probs_cpu.float()
    total = 0.0
    for seq, annotation, start in ((sequence_heavy, global_mut_heavy, 0),
                                   (sequence_light, global_mut_light, len(sequence_heavy) + 1)):
        for index, wt, alt in substitutions(seq, annotation, offset_idx):
            wt_id = tokenizer.convert_tokens_to_ids(wt)
            alt_id = tokenizer.convert_tokens_to_ids(alt)
            if wt_id == alt_id or any(i is None or i == tokenizer.unk_token_id for i in (wt_id, alt_id)):
                raise ValueError("unrecognized substitution token")
            pos = start + index
            total += (lprobs[pos, alt_id] - lprobs[pos, wt_id]).item()
    return float(total)


def main():
    args, rows, pairs = parse_cli("IgBert")

    def score(engine, pair):
        return score_mutation_delta_logprob(
            pair.heavy_mut, pair.light_mut, sequence_heavy=pair.heavy,
            sequence_light=pair.light, tokenizer=engine.tokenizer, offset_idx=args.offset,
            log_probs_cpu=engine.get_log_probs(pair.heavy, pair.light, args.mode),
        )

    score_table(args, rows, pairs, f"igbert_{args.mode}_score", args.mode, IgBertEngine, score)


if __name__ == "__main__":
    main()
