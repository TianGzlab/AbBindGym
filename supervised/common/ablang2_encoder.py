"""Frozen, offline AbLang2 representations for the three supervised branches."""
from __future__ import annotations

import hashlib
import os
from importlib import metadata
from pathlib import Path

import torch
from torch import nn

# Unmodified members of Zenodo 10185169 / ablang2-weights.tar.gz.
ASSETS = {
    "hparams.json": "33474b76d78e01beb24b3621cd44d42b0813333d21e5b806168580bd836c5c8d",
    "model.pt": "56d6f07862a6f824f88c8707bbc03e4026c9db762be2d3041e9767e2e6f86386",
}


def _checked_directory() -> Path:
    location = os.environ.get("ABLANG2_WEIGHTS_DIR")
    if not location:
        raise FileNotFoundError("Set ABLANG2_WEIGHTS_DIR to the extracted ablang2-paired directory.")
    directory = Path(location).expanduser().resolve()
    for name, expected in ASSETS.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing ablang2-paired asset: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for ablang2-paired asset: {path}")
    return directory


class AbLang2Encoder(nn.Module):
    """Use the upstream single-chain framing for HC/LC and raw residues for Ag."""

    feature_spec = {
        "model": "ablang2-paired",
        "package": "0.2.1",
        "assets": ASSETS,
        "inputs": ["<HC>|", "|<LC>", "Ag"],
        "pool": "AbRep.last_hidden_states/nonpad-mean",
    }

    def __init__(self, max_length=512):
        super().__init__()
        directory = _checked_directory()
        try:
            if metadata.version("ablang2") != self.feature_spec["package"]:
                raise ImportError("Incompatible AbLang2 package version")
            from ablang2.load_model import fetch_ablang2
        except ImportError as exc:
            raise ImportError("Supervised AbLang2 requires ablang2==0.2.1 and rotary-embedding-torch.") from exc
        # An absolute path selects upstream's local-only loader. It loads the
        # full model state strictly, including the head, before we retain AbRep.
        try:
            model, self.tokenizer, config = fetch_ablang2(str(directory), random_init=False, device="cpu")
        except Exception as exc:
            raise RuntimeError(f"Cannot load ablang2-paired from {directory}: {exc}") from exc
        alphabet = "<MRHKDESTNQCGPAVIFYWL->*X|"
        if (self.tokenizer.aa_to_token != {aa: i for i, aa in enumerate(alphabet)}
                or self.tokenizer.pad_token != config.pad_tkn
                or self.tokenizer.mask_token != config.mask_tkn
                or len(alphabet) != config.vocab_size):
            raise ValueError("Incompatible ablang2-paired tokenizer or vocabulary")
        self.backbone = model.AbRep.requires_grad_(False)
        self.hidden_size = config.hidden_embed_size
        self.max_length = max_length
        self.eval()

    def train(self, mode=True):
        # Parent.train() must never turn on dropout in frozen representations.
        return super().train(False)

    @torch.no_grad()
    def encode_branch(self, sequences, max_length, *, branch):
        if branch not in {"hc", "lc", "ag"}:
            raise ValueError("Expected hc, lc or ag")
        framed = branch != "ag"
        budget = max_length - (3 if framed else 0)
        if budget < 1:
            raise ValueError("Token limit cannot accommodate residues and chain markers")
        # Missing antibody vectors are substituted by AffinityRegressor.
        # A missing antigen retains the empty masked mean (zero vector).
        weight = self.backbone.aa_embed_layer.weight
        result = weight.new_zeros((len(sequences), self.hidden_size))
        rows = [i for i, seq in enumerate(sequences) if seq]
        if not rows:
            return result
        inputs = [sequences[i][:budget].replace("J", "X") for i in rows]
        if framed:
            inputs = [(seq, "") if branch == "hc" else ("", seq) for seq in inputs]
        ids = self.tokenizer(inputs, pad=True, w_extra_tkns=framed, device=weight.device)
        states = self.backbone(ids).last_hidden_states
        if states.shape != (*ids.shape, self.hidden_size) or not torch.isfinite(states).all():
            raise ValueError("Invalid AbLang2 final hidden states")
        mask = ids.ne(self.tokenizer.pad_token).unsqueeze(-1)
        result[rows] = (states * mask).sum(1) / mask.sum(1)
        return result
