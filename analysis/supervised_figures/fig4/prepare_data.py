"""Rebuild the figure tables from revision S5 and supplied summaries."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_reference import check_output, verify


INPUTS = Path(__file__).resolve().parents[1] / "inputs"
PUBLIC = ["HER2", "SAbDab", "PPB", "SKEMPI"]
FOCUS = PUBLIC + ["AbELA-Q"]
# Eight settings for the concordance matrix in Fig. 4a.
SETTINGS = ["AbDesign_cluster", "AlphaSeq_full", "AlphaSeq_1k", "HER2",
            "SAbDab", "PPB", "AbELA-Q", "SKEMPI"]


def read_tsv(path):
    return pd.read_csv(path, sep="\t")


def save(source, frame, filename, index=False):
    frame.to_csv(source / filename, sep="\t", index=index, float_format="%.15g")


def build_model_tables(inputs, source):
    published = inputs.parent / "tables" / "Supplementary_Table_S5_supervised_model_performance.xlsx"
    original_hash = json.loads((inputs / "S5_checksum.json").read_text())["revision_s5_sha256"]
    assert hashlib.sha256(published.read_bytes()).hexdigest() == original_hash
    sheets = pd.read_excel(published, sheet_name=SETTINGS, header=1)
    scores = {}
    source_rows = []
    for name, sheet in sheets.items():
        sheet = sheet.dropna(subset=["Model", "Fold"])
        assert sheet.Model.nunique() == 42 and not sheet.duplicated(["Model", "Fold"]).any()
        summary = sheet.groupby("DisplayName").Spearman.agg(mean_rho="mean", valid_folds="count")
        assert len(summary) == 42 and summary.valid_folds.min() >= 1
        if name in FOCUS:
            assert summary.valid_folds.eq(5).all()
        scores[name] = summary.mean_rho
        source_rows.append(summary.assign(setting=name).rename_axis("display_name").reset_index())
    scores = pd.DataFrame(scores).sort_index()
    assert scores.shape == (42, 8) and scores.notna().all().all()
    scores.index.name = "display_name"
    corr = scores.corr(method="spearman")
    # Use the original heat map's average linkage on 1 minus rank correlation.
    distances = squareform(1 - corr.to_numpy())
    order = corr.index[leaves_list(linkage(distances, method="average"))]
    assert list(scores.columns) == SETTINGS and scores.index.is_unique
    summary = pd.concat(source_rows, ignore_index=True)[["setting", "display_name", "valid_folds", "mean_rho"]]
    assert len(summary) == 336 and summary.groupby("setting").size().eq(42).all()
    matrix = corr.loc[order, order].rename_axis("setting").reset_index()
    verify(inputs, "4a_concordance.tsv", matrix, ["setting"], atol=1e-13)
    verify(inputs, "4a_scores_by_setting.tsv", summary, ["setting", "display_name"])
    save(source, matrix, "4a_concordance.tsv")
    save(source, summary, "4a_scores_by_setting.tsv")


def build_readout_and_split_tables(inputs, source):
    raw = pd.read_csv(inputs / "AbCoV_readout_measurements.tsv", sep="\t")
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    pairs = numeric.loc[(np.isfinite(numeric) & (numeric > 0)).all(axis=1)]
    assert len(raw) == 1578 and len(pairs) == 306
    quantiles = 1 + np.searchsorted([.25,.50,.75], (pairs.rank(method="average") - .5) / len(pairs), side="right")
    counts = np.zeros((4,4),dtype=int)
    np.add.at(counts,(quantiles[:,0]-1,quantiles[:,1]-1),1)
    rows = [(i+1,j+1,counts[i,j]) for i,j in np.ndindex(4,4)]
    save(source, pd.DataFrame(rows, columns=["IC50_quartile","KD_quartile","record_count"]), "4c_readout_quartiles.tsv")
    rho = spearmanr(pairs.iloc[:,0], pairs.iloc[:,1])[0]
    save(source, pd.DataFrame([dict(paired=len(pairs), rho_original_pairs=rho)]), "4c_paired_readouts.tsv")

    folds = read_tsv(inputs / "AbDesign_fold_scores.tsv")
    assert len(folds) == 40 and not folds.duplicated(["configuration","setting","fold"]).any()
    grouped = folds.groupby(["configuration","setting"])
    assert grouped.n_test.sum().eq(658).all()
    n = grouped.size().unstack()
    assert n["antigen"].eq(5).all() and n["cluster"].eq(3).all()
    split = grouped.rho.mean().unstack()[["antigen","cluster"]]
    # The released TSV uses the archived fold means at its original decimal precision.
    # Independently recomputed fold correlations can differ in their last printed digit.
    reported = read_tsv(inputs / "AbDesign_fold_means.tsv")
    assert reported.distinct_test_ids.eq(658).all() and reported.every_record_once.all()
    archived = reported.pivot(index="configuration",columns="setting",values="mean")[["antigen","cluster"]]
    np.testing.assert_allclose(split,archived.loc[split.index,split.columns],atol=1e-12,rtol=0)
    save(source, archived, "4d_split_scores.tsv", index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the calculated TSVs")
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    args = parser.parse_args()
    check_output(args.inputs, args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    build_model_tables(args.inputs, args.output)
    build_readout_and_split_tables(args.inputs, args.output)
