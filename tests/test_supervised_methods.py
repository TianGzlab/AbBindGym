"""Methods-level regressions with synthetic inputs and small CPU modules."""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from supervised.AbDesign.prepare_abdesign_elisa_splits import build_base_dataframe
from supervised.AbELA.prepare_AbELA_split_by_cluster import add_pkd_column
from supervised.common import base_runner as special
from supervised.common import benchmark_inputs as main


def assay_frame():
    return pd.DataFrame({"HC": ["A", "C", "D"], "LC": ["A"] * 3,
                         "Antigen": ["M"] * 3, "Ag_name": ["toy"] * 3})


@pytest.mark.parametrize("dataset", ["AbDesign", "AbELA"])
def test_elisa_training_label_is_not_measured_kd(tmp_path, dataset):
    df = assay_frame()
    values = np.array([1.0, 2.0, 3.0])
    if dataset == "AbDesign":
        df["affinity(μg/mL)"] = values
        df = build_base_dataframe(df, SimpleNamespace(mw_kda=150., linker="GGG"))
    else:
        df["EC50(ng/ML)"] = values
        df = add_pkd_column(df)
    csv = tmp_path / "renamed.csv"
    df.to_csv(csv, index=False)
    data = main.prepare_inputs(csv)
    other, info = special.standardize_dataframe(df.copy(), "pkd")
    expected = -np.log10(values / 150_000_000)
    np.testing.assert_allclose(data.dataset.affinity, expected)
    np.testing.assert_allclose(other.affinity, expected)
    assert not data.kd_metrics and not info["kd_metrics_enabled"]


@pytest.fixture
def loop(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--workers", "0", "--results-root", str(tmp_path)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from supervised.common import train
    return train


def test_no_score_after_bad_load(loop, tmp_path, monkeypatch):
    model = nn.Linear(1, 1)
    data = pd.DataFrame({"affinity": [4., 5.]})
    monkeypatch.setattr(loop, "predict", lambda *a, **kw: pytest.fail("scored with invalid checkpoint"))
    with pytest.raises(FileNotFoundError):
        loop.model_test(data, model, str(tmp_path), "missing.pt")
    torch.save({"state_dict": {}}, tmp_path / "bad.pt")
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        loop.model_test(data, model, str(tmp_path), "bad.pt")


def test_nonfinite_predictions_are_never_imputed():
    class Bad(nn.Module):
        def forward(self, *args):
            return torch.tensor([1., float("nan")])

    batch = (["A", "C"], ["F", "M"], ["W", "T"], torch.ones(2), torch.ones(2),
             torch.tensor([1., 2.]), [0, 1])
    with pytest.raises(FloatingPointError):
        special.evaluate_with_predictions(Bad(), [batch])


def test_partial_accumulation_uses_every_sample(loop, tmp_path, monkeypatch):
    class Probe(nn.Module):
        prot_tokenizer = None
        use_hf_api = False
        max_length_ab = max_length_ag = 4

        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(()))

        def forward(self, x, *args):
            return self.bias.expand(len(x))

    field = {"input_ids": torch.ones(1), "attention_mask": torch.ones(1)}
    rows = [dict(hc_input=field, lc_input=field, ag_input=field,
                 hc_present=True, lc_present=True, affinity=float(i)) for i in range(1, 6)]
    monkeypatch.setattr(loop, "BATCH_SIZE", 2)
    monkeypatch.setattr(loop, "MyDataset", lambda **kwargs: rows)
    monkeypatch.setattr(loop, "save_checkpoint", lambda *args, **kwargs: None)
    grads = []
    model = Probe()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *args, **kwargs: grads.append(model.bias.grad.item()))
    loop.train(None, None, model, str(tmp_path / "best.pt"), epochs=1,
               scheduler="none", grad_accum=2)
    assert len(grads) == 2
    assert 4 * grads[0] + grads[1] == pytest.approx(-30.0)


def test_log_kd_metrics_without_concentration_floor():
    values = main.kd_fold_metrics([13., 14., 15.], [13., 14.4, 16.])
    assert values["P2_within"] == pytest.approx(1/3)
    assert values["P3_within"] == pytest.approx(2/3)
    assert values["GMFE"] == pytest.approx(10 ** (1.4/3))


def test_cross_device_checkpoint_and_scale(loop, tmp_path, monkeypatch):
    model = nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters())
    model.fold_identity = {"fold": 1, "target": "ddg", "scale": 2.0}
    path = tmp_path / "best.pt"
    expected = model.weight.detach().clone()
    loop.save_checkpoint(nn.DataParallel(model), optimizer, 0, 1.25, path)
    with torch.no_grad():
        model.weight.fill_(10)
    assert loop.load_checkpoint(model, optimizer, path) == (0, 1.25)
    torch.testing.assert_close(model.weight, expected)
    data = pd.DataFrame({"affinity": [0.5, 2.0, 1.5]})
    monkeypatch.setattr(loop, "predict", lambda *a, **kw: pd.Series([0.5, 1.5, 2.5]))
    scaler = loop.StandardScaler().fit(np.array([[2.], [6.]]))
    metrics, true, pred = loop.model_test(data, model, str(tmp_path), "best.pt", scaler=scaler)
    np.testing.assert_allclose(true, [5, 8, 7])
    np.testing.assert_allclose(pred, [5, 7, 9])
    assert metrics["MSE"] == pytest.approx(5/3)
    model.fold_identity["fold"] = 0
    with pytest.raises(ValueError, match="fold context"):
        loop.model_test(data, model, str(tmp_path), "best.pt", scaler=scaler)


def test_seed_is_set_before_special_model_creation(monkeypatch, tmp_path):
    import random

    observed = []
    cfg = special.TrainerConfig("toy", "onehot", "test.csv", "ddg", "test.json", tmp_path)

    class StopProbe(Exception):
        pass

    def probe(*args):
        observed.append((random.random(), np.random.random(), torch.rand(1).item()))
        raise StopProbe

    monkeypatch.setattr(special, "load_special_inputs", probe)
    for seed in (4, 9):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with pytest.raises(StopProbe):
            special.run_training(cfg)
    assert observed[0] == observed[1]
    assert observed[0][0] == random.Random(314).random()


def test_token_cache_isolation_and_lengths(loop, tmp_path):
    class ToyTokenizer:
        def __init__(self, value):
            self.value = value

        def get_vocab(self):
            return {"A": self.value}

        def batch_encode_plus(self, seqs, max_length, **kwargs):
            ids = torch.full((1, max_length), self.value)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    cache = loop.TokenCache(str(tmp_path / "tokens"))
    table = pd.DataFrame({"HC": ["A" * 300], "LC": ["D" * 290],
                          "Antigen": ["W" * 600], "affinity": [1.]})
    for value in (1, 4, 1):
        ds = loop.MyDataset(table, ToyTokenizer(value), 512, 512, token_cache=cache, token_style="raw")
        assert ds[0]["hc_input"]["input_ids"][0, 0].item() == value
    ds = loop.MyDataset(table, None, 512, 512, use_hf_api=False, token_style="raw")
    assert [len(ds[0][name]["input_ids"]) for name in ("hc_input", "lc_input", "ag_input")] == [256, 256, 512]


def test_supervised_forward_requires_hidden_states(loop):
    class LogitsOnly(nn.Module):
        hidden_size = 3

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=torch.zeros(*input_ids.shape, self.hidden_size))

    model = loop.Net01(LogitsOnly(), None, 512, 512, 32)
    with pytest.raises(RuntimeError, match="hidden states"):
        model.seq_forward(torch.ones(2, 1, 4), torch.ones(2, 1, 4))


def test_special_branch_mode_and_original_indices():
    class Frozen(nn.Module):
        hidden_size = 2

        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(1, 2).requires_grad_(False)

    model = special.AffinityRegressor(Frozen()).train()
    assert model.regressor.training and not model.encoder.training
    parts = {"train_idx": [0], "valid_idx": [2], "test_idx": [3, 1]}
    frame = pd.DataFrame({"affinity": [1., 2., 3., 4.]})
    assert special.fold_frames(frame, parts)[2].index.tolist() == [3, 1]


def test_main_fold_reload_and_export(loop, tmp_path, monkeypatch):
    """Run the real CV path with synthetic tokens, a toy model and no optimizer updates."""
    class Tokenizer:
        def get_vocab(self):
            return {"A": 1, "C": 2}

        def batch_encode_plus(self, sequences, max_length, **kwargs):
            tokens = torch.zeros((len(sequences), max_length), dtype=torch.long)
            for row, seq in enumerate(sequences):
                tokens[row, 0] = ord(seq[0]) if seq else 1
            return {"input_ids": tokens, "attention_mask": tokens.ne(0).long()}

    class Backbone(nn.Module):
        hidden_size = 4

        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(128, self.hidden_size)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    def build(_):
        return loop.Net01(Backbone(), Tokenizer(), 512, 512, 32)

    monkeypatch.setattr(loop, "instantiate_model", build)
    monkeypatch.setattr(loop, "CHECKPOINT_ROOT", tmp_path / "checkpoints")
    monkeypatch.setattr(loop.args, "results_root", str(tmp_path))
    monkeypatch.setattr(loop.args, "save_preds", True)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *args, **kwargs: None)
    data = pd.DataFrame({"HC": list("ACDEFGH"), "LC": ["", "A", "", "A", "G", "", "D"],
                         "Antigen": ["M"] * 7, "affinity": [2., 6., 4., 3., 1., 8., 7.]})
    fold = dict(train_idx=[0, 1], valid_idx=[2, 3], test_idx=[6, 4, 5])

    def score():
        return loop.cross_validate_fold(data, "toy", "toy", n_splits=1, epochs=1, fold_splits=[fold])[0]

    initial = score()
    export = pd.read_csv(next((tmp_path / "preds").glob("*/fold0.csv")))
    assert export.idx.tolist() == [6, 4, 5]
    np.testing.assert_allclose(export.affinity_true_label, [7., 1., 8.])
    assert np.isfinite(export.affinity_pred_label).all()
    repeated = score()
    assert repeated["RMSE"] == pytest.approx(initial["RMSE"])
    fold["test_idx"] = [5, 4, 6]
    with pytest.raises(ValueError, match="fold context"):
        score()
