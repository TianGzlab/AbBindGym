"""CPU checks on tiny fixtures. Optimizer updates are replaced by known states."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from supervised.common import base_runner as runner
from supervised.common import evaluate_special_models as independent


@pytest.fixture
def synthetic_fold(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(independent, "DEVICE", torch.device("cpu"))
    csv, split = tmp_path / "toy.csv", tmp_path / "toy.json"
    frame = pd.DataFrame(dict(HC=list("ACDEFGH"), LC=["A"] * 7, Antigen=["G"] * 7,
                              ddG=[2, 6, 8, 9, 5, 8, 7]))
    frame.to_csv(csv, index=False)
    fold = dict(train_idx=[0, 1], valid_idx=[2, 3], test_idx=[4, 5, 6])
    split.write_text(json.dumps({"meta": {"size": 7}, "folds": [fold]}))
    data, folds, info = runner.load_special_inputs(csv, split, "ddg")
    assert not info["kd_metrics_enabled"]
    cfg = runner.TrainerConfig("toy", "onehot", str(csv), "ddg", str(split), tmp_path,
                               max_length=12, epochs=2, save_plots=False)
    return cfg, runner.fold_frames(data, folds[0]), tmp_path / "checkpoints/onehot/fold_0/best.pt"


@pytest.mark.parametrize("disk", [False, True])
def test_best_state_and_independent_scale(synthetic_fold, monkeypatch, disk):
    cfg, frames, path = synthetic_fold
    cfg.save_checkpoints = disk
    steps = []

    # Use the real head bias as a mutable scalar. First epoch is better.
    def step(optimizer, *args, **kwargs):
        steps.append(len(steps))
        bias = optimizer.param_groups[0]["params"][-1]
        with torch.no_grad():
            bias.fill_(0.5 if len(steps) == 1 else 20.0)

    def forward(self, hc, *args):
        return self.regressor[-1].bias + torch.arange(len(hc), dtype=torch.float)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    monkeypatch.setattr(runner.AffinityRegressor, "forward", forward)
    metrics, data = runner.train_fold(cfg, 0, *frames, target="ddg")
    assert len(steps) == 2
    # Training mean=4, population SD=2. Only predictions need inversion.
    np.testing.assert_allclose(data["pred"], [5, 7, 9])
    np.testing.assert_allclose(data["true"], [5, 8, 7])
    assert metrics["MSE"] == pytest.approx(5 / 3)
    assert metrics["R2"] == pytest.approx(-1 / 14, abs=1e-6)
    assert np.isnan(metrics["GMFE"])
    assert path.is_file() == disk
    if not disk:
        return

    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["epoch"] == 0
    assert saved["state_dict"]["regressor.4.bias"].item() == 0.5
    other, pred = independent.evaluate_fold("onehot", 0, *frames, path, "ddg", False, False, max_length=12)
    pd.testing.assert_frame_equal(pred, data)
    for key in metrics:
        np.testing.assert_allclose(other[key], metrics[key], equal_nan=True)
    print("restored predictions", pred["pred"].tolist(), "metrics compared", len(metrics))

    # Resume at the next epoch. No subsequent win can replace the earlier best.
    _, resumed = runner.train_fold(cfg, 0, *frames, target="ddg")
    assert len(steps) == 3
    pd.testing.assert_frame_equal(resumed, data)
    cfg.epochs = 1
    _, complete = runner.train_fold(cfg, 0, *frames, target="ddg")
    assert len(steps) == 3
    pd.testing.assert_frame_equal(complete, data)


def test_real_onehot_and_rejected_states(synthetic_fold, monkeypatch):
    cfg, frames, path = synthetic_fold
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *args, **kwargs: None)
    cfg.epochs = 1
    _, built_in = runner.train_fold(cfg, 0, *frames, target="ddg")
    _, independent_pred = independent.evaluate_fold("onehot", 0, *frames, path, "ddg",
                                                    False, False, max_length=12)
    pd.testing.assert_frame_equal(independent_pred, built_in)
    with pytest.raises(ValueError, match="context"):
        independent.evaluate_fold("onehot", 0, *frames, path, "ddg", False, False, max_length=14)
    with pytest.raises(ValueError, match="context"):
        runner.train_fold(cfg, 0, frames[0].iloc[::-1], *frames[1:], target="ddg")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    key = "regressor.4.bias"
    saved["state_dict"][key].fill_(float("nan"))
    torch.save(saved, path)
    with pytest.raises(ValueError, match="tensor"):
        runner.train_fold(cfg, 0, *frames, target="ddg")
    saved["context"]["scale"] = 999.0
    torch.save(saved, path)
    with pytest.raises(ValueError, match="context"):
        independent.evaluate_fold("onehot", 0, *frames, path, "ddg", False, False, max_length=12)
    torch.save({"state_dict": {}}, path)
    with pytest.raises(ValueError, match="context"):
        runner.train_fold(cfg, 0, *frames, target="ddg")
    with pytest.raises(ValueError, match="context"):
        independent.run_evaluation("toy", "onehot", cfg.data_path, "ddg", cfg.splits_path,
                                   cfg.results_root, cfg.results_root / "checkpoints", max_length=12)
    assert not (cfg.results_root / "csv").exists()


@pytest.mark.parametrize("part", [
    {"test_idx": [1]}, {"train_idx": [1], "test_idx": [1]},
    {"train_idx": [-1], "valid_idx": [0], "test_idx": [1]},
    {"train_idx": [1], "valid_idx": [0], "test_idx": [2]},
    {"train_idx": [0], "valid_idx": [0], "test_idx": [1]},
])
def test_bad_fold_cannot_supply_a_scale(part):
    with pytest.raises(ValueError):
        runner.fold_frames(pd.DataFrame({"affinity": [1, 2]}), part)
