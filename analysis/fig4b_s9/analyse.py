"""Recreate Fig. 4b, Supplementary Fig. S9 and the corresponding S8/S10 checks.

Start from S3/S5 and fixed-prediction summaries for the bootstrap and group
omissions. This step never accesses per-record AbELA-Q measurements.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import statistics
import numpy as np
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
import os
DATA = Path(os.environ.get("ABBINDGYM_REVISION_DATA", HERE.parents[2]/"revision-data")) / "fig4b_s9"
SETTINGS = ["HER2", "SAbDab", "PPB", "SKEMPI", "AbDesign_cluster",
            "AlphaSeq_full", "AlphaSeq_1k", "AbELA-Q"]
SOURCES = SETTINGS[:4] + ["AbDesign", "AlphaSeq"]
IDS = ["four", "six", "pooled", "omit_her2", "omit_sabdab", "omit_ppb", "omit_skempi"]
LABELS = ["Four sources, equal weights", "Six sources, equal weights",
          "PPB and SAbDab, 1/6 each"] + ["Omit " + k for k in SOURCES[:4]]


def rank(x):
    """Rank along the last dimension. Rank 1 is best. Ties get mean rank."""
    x = np.asarray(x)
    assert np.isfinite(x).all() and x.shape[-1] == 42
    rows = x[..., :, None]
    cols = x[..., None, :]
    return 1 + (cols > rows).sum(axis=-1) + ((cols == rows).sum(axis=-1) - 1) / 2


def unit(x):
    x = x - x.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.all(norm > 0)
    return x / norm


def rho(x, y):
    return unit(rank(x)) @ unit(rank(y)).T


def match(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)


def write(file, header, rows):
    with file.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def aggregates(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as src:
        reader = csv.reader(src, delimiter="\t")
        names = next(reader)[1:]
        rows = list(reader)
    assert len(names) == len(set(names)) == 42
    values = np.array([[float(v) if v != "NA" else np.nan for v in r[1:]] for r in rows])
    assert values.shape == (len(rows), 42)
    return names, [r[0] for r in rows], values


def workbook(number):
    path, = (DATA.parent / "tables").glob(f"*_S{number}_*.xlsx")
    return load_workbook(path, read_only=True, data_only=True)


def read_means(names):
    inventory = workbook(3)
    labels = {r[2]: (r[1], r[3]) for r in inventory["S3_model_inventory"].iter_rows(
        min_row=3, values_only=True) if r[9] == "Yes"}
    inventory.close()
    assert set(names) == set(labels)
    keys = [labels[name][0] for name in names]
    assert len(set(keys)) == 42
    scores = workbook(5)
    counts, means = [], []
    for setting in SETTINGS:
        values = {k: {} for k in keys}
        for r in scores[setting].iter_rows(min_row=3, max_col=8, values_only=True):
            if isinstance(r[7], (float, int)) and math.isfinite(r[7]):
                assert r[2] not in values[r[0]]
                values[r[0]][r[2]] = r[7]
        # Some public settings have fewer finite folds. Use only reported values.
        n = [len(values[k]) for k in keys]
        assert min(n) > 0
        if setting in SETTINGS[:4] + ["AbELA-Q"]:
            assert min(n) == max(n) == 5
        counts.append(n)
        means.append([statistics.mean(values[k].values()) for k in keys])
    scores.close()
    return keys, labels, np.array(means), counts


def schemes(x):
    """x contains unscaled (42 - rank) values. Divide only after summation
    so that equal rank sums stay tied. A pooled source shares one weight.
    """
    n = len(x)
    combined = (x[1] + x[2]) / 2
    return np.vstack([x.sum(axis=0) / (41*n),
                      (x.sum(axis=0) - combined) / (41*(n-1)),
                      [(x.sum(axis=0) - v) / (41*(n-1)) for v in x]])


def analyse(out):
    provenance = json.loads((DATA / "provenance.json").read_text())
    for file, expected in provenance["analysis_input"].items():
        if hashlib.sha256(((DATA.parent / "tables" if file.endswith(".xlsx") else DATA) / file).read_bytes()).hexdigest() != expected:
            raise ValueError("Input checksum changed for " + file)
    names, indices, all_draws = aggregates(DATA / "bootstrap_means.tsv.gz")
    groups_names, groups, omitted = aggregates(DATA / "omitted_means.tsv")
    assert groups_names == names and groups == [f"G{i:02d}" for i in range(1, 15)]
    indices = np.array(indices, dtype=int)
    assert np.array_equal(indices, np.arange(1, 2001))
    finite = np.isfinite(all_draws).all(axis=1)
    assert indices[~finite].tolist() == provenance["invalid_draws"]
    draws = all_draws[finite]
    assert draws.shape == (1998, 42)
    keys, labels, means, counts = read_means(names)
    obs = means[-1]
    observed_ranks = rank(obs)
    assert sorted(observed_ranks) == list(range(1, 43))
    ranks = rank(means)
    raw = 42 - ranks
    # AlphaSeq full and 1k form one source. AbDesign uses the joint-cluster split.
    source_scores = np.vstack([raw[:5], raw[5:7].mean(axis=0)])
    primary, extended = schemes(source_scores[:4]), schemes(source_scores)
    scores = np.vstack([primary[0], extended[0], primary[1:]])
    corr = rho(scores, obs)
    draw_ranks = rank(draws)
    assert (draw_ranks.sum(axis=1) == 903).all()
    draw_corr = unit(draw_ranks) @ unit(rank(scores)).T
    limits = np.quantile(draw_corr, [.025, .975], axis=0, method="linear")
    bounds = np.quantile(draw_ranks, [.025, .975], axis=0, method="linear")
    omit_rho = rho(omitted, scores[:2])
    order = sorted(range(42), key=lambda j: (rank(scores[0])[j], keys[j]))
    obs_order = np.argsort(-obs)
    public_rank = rank(scores[:2])
    header = ["display_name", *SOURCES[:4], "AbELA-Q", "category", "public_score",
              "six_source_score", "public_rank", "AbELA_Q_rank", "model_key", "six_source_rank"]
    write(out / "4b_model_scores.tsv", header,
          ([names[j], *means[:4, j], obs[j], labels[names[j]][1], *scores[:2, j],
            public_rank[0, j], observed_ranks[j], keys[j], public_rank[1, j]] for j in order))
    write(out / "4b_settings.tsv",
          ["model_key", "display_name", "setting", "valid_folds", "mean_rho", "rank", "rank_score"],
          ([keys[j], names[j], s, counts[i][j], means[i, j], ranks[i, j],
            raw[i, j] / 41 if i < 7 else ""] for j in order for i, s in enumerate(SETTINGS)))
    write(out / "4b_interval.tsv", ["reference", "n_sources", "rho", "low", "high", "valid", "draws"],
          ([label, n, corr[i], *limits[:, i], len(draws), len(indices)] for i, (label, n) in
           enumerate([("four_sources", 4), ("six_sources_S5", 6)])))
    write(out / "a_public_scores.tsv",
          ["id", "label", "entries", "rho", "p025", "p975", "valid_draws", "reference"],
          ([key, LABELS[i], 42, corr[i], *limits[:, i], len(draws),
            "S8B D9 and S10 row 6" if i == 1 else "S10 Source weighting row " + str(30 if i == 0 else 29+i)]
           for i, key in enumerate(IDS)))
    write(out / "b_antigen_omissions.tsv", ["omitted_group", "retained_groups", "entries", "four_rho", "six_rho"],
          [["None", 14, 42, *corr[:2]]] + [[g, 13, 42, *omit_rho[i]] for i, g in enumerate(groups)])
    write(out / "c_AbELA_Q_ranks.tsv", ["entry", "rank", "mean_test_fold_rho", "p025", "p975", "valid_draws"],
          ([names[j], int(observed_ranks[j]), obs[j], *np.round(bounds[:, j], 6), len(draws)] for j in obs_order))
    write(out / "model_scores_for_R.tsv", ["score", *names],
          [["observed", *obs]] + [[key, *row] for key, row in zip(IDS, scores)])
    write(out / "resampled_correlations.tsv", ["draw", *IDS],
          ([idx, *row] for idx, row in zip(indices[finite], draw_corr)))

    # Validate the two distinct correlations in S10, and both S8 intervals.
    tbl = workbook(10)
    sheet = list(tbl["Source weighting"].values)
    weights = []
    for n, matrix, rows in [(4, primary, [30,31,32,33,34,35]), (6, extended, [6,7,13,9,8,10,11,12])]:
        specs = ["Equal source weights", "Pool PPB and SAbDab"] + ["Omit " + label for label in SOURCES[:n]]
        agreement = rho(matrix, matrix[0])
        change = np.max(np.abs(rank(matrix) - rank(matrix[0])), axis=1)
        comparison = rho(matrix, obs)
        for i, line in enumerate(rows):
            cells = sheet[line-1]
            assert cells[1] == specs[i] and cells[2] == 42
            match([agreement[i], change[i], comparison[i]], cells[4:7])
            ci = limits[:, 0 if i == 0 else i+1] if n == 4 else ["", ""]
            if n == 4:
                match(ci, cells[7:9])
            weights.append([line, n, specs[i], agreement[i], change[i], comparison[i], *ci])
    tbl.close()
    write(out / "S10_source_weights.tsv", ["S10_row", "sources", "weighting", "rho_vs_equal_public",
          "max_rank_change", "rho_vs_AbELA_Q", "p025", "p975"], weights)
    tbl = workbook(8)
    value = tbl["S8B_statistical_index"]["D9"].value
    tbl.close()
    for val in [*corr[:2], *limits[:, :2].ravel()]:
        assert f"{val:+.4f}".replace("-", "−") in value
    diff = draws[:, obs_order[0]] - draws[:, obs_order[1]]
    report = dict(models=len(names), settings=len(SETTINGS), valid_draws=len(draws), total=len(indices),
        skipped=indices[~finite].tolist(), rho=dict(zip(IDS, corr.tolist())),
        omissions={label:[float(v.min()),float(v.max())] for label,v in zip(IDS[:2], omit_rho.T)},
        rank_intervals_including_first=int((bounds[0] == 1).sum()),
        observed_top_two=[names[j] for j in obs_order[:2]],
        observed_gap=float(obs[obs_order[0]]-obs[obs_order[1]]),
        paired_gap_pointwise_95=np.quantile(diff,[.025,.975],method="linear").tolist(),
        S10_rows_checked=len(weights), S8_values_checked=6)
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("Verified S8B and S10. Valid draws:", len(draws), "of", len(indices))
    return report
