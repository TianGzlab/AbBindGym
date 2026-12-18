"""Observe the real train/test loop with a toy head and no optimizer updates."""
import sys

import pytest
import torch
from torch import nn


@pytest.mark.parametrize("interval,expected", [
    (1, [True, False, True, False]),
    (2, [True, True, False, True, True, False]),
])
def test_training_resumes_after_validation(tmp_path, monkeypatch, interval, expected):
    monkeypatch.setattr(sys, "argv", ["train.py", "--workers", "0", "--results-root", str(tmp_path)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from supervised.common import train as loop

    flags = []

    class Probe(nn.Module):
        prot_tokenizer = None
        use_hf_api = False
        max_length_ab = max_length_ag = 4

        def __init__(self):
            super().__init__()
            self.prot_model = nn.Linear(1, 1).requires_grad_(False)
            self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(1, 1))

        def forward(self, x, *args):
            flags.append((self.head[0].training, self.prot_model.training))
            return self.head(self.prot_model(x))

    field = {"input_ids": torch.ones(1), "attention_mask": torch.ones(1)}
    row = dict(hc_input=field, lc_input=field, ag_input=field,
               hc_present=True, lc_present=True, affinity=1.0)
    monkeypatch.setattr(loop, "MyDataset", lambda **kwargs: [row])
    monkeypatch.setattr(loop, "save_checkpoint", lambda *args: None)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *args, **kwargs: None)
    loop.train(None, None, Probe(), str(tmp_path / "best.pt"), epochs=2 * interval,
               scheduler="none", eval_interval=interval)
    print("head/backbone", flags)
    assert flags == [(is_training, False) for is_training in expected]
