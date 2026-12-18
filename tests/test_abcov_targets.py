"""Synthetic mass concentrations and direct affinities, no benchmark records."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from supervised.AbCoV import prepare_AbCoV_splits as prep
from supervised.common import benchmark_inputs as main
from supervised.common import base_runner as special
from supervised.common.abcov_targets import PAIR_PROFILES, resolve_profile


def raw(name="IC50 [ug/mL]"):
    return pd.DataFrame({"HC": list("ACDE"), "LC": ["A"] * 4, "Antigen": ["H"] * 4,
                         name: [1., 2., 4., 8.], "Affinity_Kd_nM": [10., 20., 30., 40.]})


def write_pair(folder, df, profile=None):
    csv, split = folder / "renamed.csv", folder / "renamed.json"
    df.to_csv(csv, index=False)
    meta = {"size": len(df)}
    if profile:
        meta["target_profile"] = profile
    fold = {"train_idx": [0, 1], "valid_idx": [2], "test_idx": [3]}
    split.write_text(json.dumps({"meta": meta, "folds": [fold]}))
    return csv, split


def check_readers(csv, split, direct):
    a = main.prepare_inputs(csv, "pkd", split, 1)
    b, folds, info = special.load_special_inputs(csv, split, "pkd")
    expected = (np.array([10., 20., 30., 40.]) * 1e-9 if direct
                else np.array([1., 2., 4., 8.]) / 150_000_000)
    for frame in (a.dataset, b):
        np.testing.assert_allclose(frame.affinity, -np.log10(expected))
    assert a.kd_metrics == info["kd_metrics_enabled"] == direct
    assert a.folds == folds
    print("direct KD", direct, "first label", b.affinity.iloc[0])


@pytest.mark.parametrize("col", ["IC50 [ug/mL]", "IC50 [µg/mL]", "IC50 [μg/mL]"])
@pytest.mark.parametrize("profile", ["ic50pkd", "pkd", "directkd"])
def test_profile_overrides_column_counts_and_stale_molar(tmp_path, col, profile):
    df = raw(col)
    df["KD(M)"] = 1e-4
    selected = prep.build_profile_dataset(df, prep.PROFILE_CONFIGS[profile])
    direct = profile != "ic50pkd"
    assert selected.Affinity_Kd_nM.iloc[0] == pytest.approx(10 if direct else 20 / 3)
    assert selected.Affinity_pKd.iloc[0] == pytest.approx(8 if direct else 8.176091259)
    if not direct:
        # An archived derived value must never override raw mass.
        selected["Affinity_Kd_nM"] /= 1000
        selected["Affinity_pKd"] += 3
    check_readers(*write_pair(tmp_path, selected, profile), direct)


@pytest.mark.parametrize("pair,profile", PAIR_PROFILES.items())
def test_renamed_authenticated_pair(monkeypatch, tmp_path, pair, profile):
    csv, split = write_pair(tmp_path, raw())
    monkeypatch.setitem(main.PUBLIC_PAIRS, pair,
                        (hashlib.sha256(split.read_bytes()).hexdigest(),
                         hashlib.sha256(csv.read_bytes()).hexdigest(), "pkd"))
    check_readers(csv, split, profile == "pkd")
    csv.write_bytes(csv.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        special.load_special_inputs(csv, split, "pkd")
    with pytest.raises(ValueError, match="checksum"):
        main.prepare_inputs(csv, "pkd", split)


@pytest.mark.parametrize("case", ["ambiguous", "mixed", "split", "source", "missing_raw", "invalid"])
def test_conflicts_stop_both_readers(tmp_path, case):
    df, profile = raw(), None
    if case != "ambiguous":
        df["Target_Profile"] = "ic50pkd"
    if case == "mixed":
        df.loc[1, "Target_Profile"] = "pkd"
    if case == "split":
        profile = "pkd"
    if case == "source":
        df["Target_Source"] = "direct_KD"
    if case == "missing_raw":
        df = df.drop(columns="IC50 [ug/mL]")
    if case == "invalid":
        df.loc[2, "IC50 [ug/mL]"] = 0
    csv, split = write_pair(tmp_path, df, profile)
    with pytest.raises(ValueError):
        main.prepare_inputs(csv, "pkd", split)
    with pytest.raises(ValueError):
        special.load_special_inputs(csv, split, "pkd")


def test_preparation_filters_inexact_and_nonpositive_values(tmp_path):
    df = raw()
    df["IC50 [ug/mL]"] = ["<1", ">2", "1", "-1"]
    selected = prep.build_profile_dataset(df, prep.PROFILE_CONFIGS["ic50pkd"])
    assert selected.HC.tolist() == ["D"]
    assert selected.Affinity_Kd_nM.iloc[0] == pytest.approx(20 / 3)
    assert resolve_profile(df.drop(columns="Affinity_Kd_nM")) == "ic50pkd"
    profile = prep.PROFILE_CONFIGS["ic50pkd"]
    cfg = prep.ClusterConfig(tmp_path / "raw.csv", tmp_path)
    (tmp_path / "csv").mkdir()
    cache = tmp_path / "csv" / (profile.stem + ".csv")
    selected["Affinity_pKd"] += 3
    selected.to_csv(cache, index=False)
    before = cache.read_bytes()
    with pytest.raises(ValueError, match="stale"):
        prep.build_clustered_dataset(cfg, profile)
    assert cache.read_bytes() == before


@pytest.mark.parametrize("profile", ["ic50pkd", "pkd"])
def test_standalone_summary_and_metric_scope(profile, tmp_path, monkeypatch):
    import torch
    from supervised.common import evaluate_special_models as evaluator

    monkeypatch.setattr(special, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(evaluator, "DEVICE", torch.device("cpu"))
    df = prep.build_profile_dataset(raw(), prep.PROFILE_CONFIGS[profile])
    csv, split = write_pair(tmp_path, df, profile)
    fold = {"train_idx": [0], "valid_idx": [1], "test_idx": [2, 3]}
    split.write_text(json.dumps({"meta": {"size": 4, "target_profile": profile}, "folds": [fold]}))
    dataset, _, info = special.load_special_inputs(csv, split, "pkd")
    frames = special.fold_frames(dataset, fold)
    # A constant training target has StandardScaler.scale_ = 1.
    scaler = special.StandardScaler().fit(frames[0][["affinity"]])
    net = special.AffinityRegressor(special.OneHotEncoder(12), max_length=12)
    context = special.fold_context(net, 0, "pkd", scaler, *frames, False, info["kd_metrics_enabled"])
    path = tmp_path / "checkpoints/onehot/fold_0/best.pt"
    path.parent.mkdir(parents=True)
    special.save_checkpoint(net, torch.optim.Adam(net.parameters()), 0, 1., path, context)
    evaluator.run_evaluation("toy", "onehot", csv, "pkd", split, tmp_path,
                             tmp_path / "checkpoints", max_length=12)
    result = pd.read_csv(tmp_path / "csv/toy_model_summary_evaluated.csv")
    assert len(result) == 1
    assert result.Fold.iloc[0] == 1
    assert np.isfinite(result.RMSE.iloc[0])
    for metric in ("GMFE", "P2_within", "P3_within"):
        assert bool(pd.notna(result[metric].iloc[0])) == (profile == "pkd")


def test_generic_source_is_not_an_abcov_profile():
    df = raw().drop(columns="IC50 [ug/mL]")
    df["Target_Source"] = "unrelated dataset"
    assert resolve_profile(df) is None


@pytest.mark.parametrize("pair", [
    "Engelhart2024_AlphaSeq_random_k5_seed314.json",
    "AlphaSeq_downsample1k_random_k5_seed314.json",
    "HER2_random_k5_seed314.json",
    "SKEMPI_seqcluster_k5_seed314.json",
    "Dunbar2014_SabDab_seqcluster_k5_seed314.json",
])
def test_empty_ic50_in_authenticated_kd_table(monkeypatch, tmp_path, pair):
    assert pair in main.PUBLIC_PAIRS
    frame = raw()
    frame["IC50 [ug/mL]"] = np.nan
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_profile(frame)
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_profile(raw(), pair=pair)
    csv, split = write_pair(tmp_path, frame)
    monkeypatch.setitem(main.PUBLIC_PAIRS, pair,
                        (hashlib.sha256(split.read_bytes()).hexdigest(),
                         hashlib.sha256(csv.read_bytes()).hexdigest(), "pkd"))
    check_readers(csv, split, True)
