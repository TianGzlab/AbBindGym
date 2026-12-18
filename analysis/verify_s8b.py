"""Verify S8B rows 3, 4, 5 and 10 from the released or mirrored figure data."""

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


FOUR = ("HER2", "SAbDab", "PPB", "AbELA-Q")
EIGHT = FOUR + ("AbDesign_cluster", "AlphaSeq_full", "AlphaSeq_1k", "SKEMPI")
CLASSES = ("Structure-Aware", "Masked LM", "Autoregressive", "Antibody-Specific")
PATHS = {
    "checkpoints": "zero_shot_figures/data/supplementary/S2f_checkpoints.tsv",
    "series": "zero_shot_figures/data/supplementary/S2f_series_means.tsv",
    "scores": "reference/01_Main_Figures/Figure_3/data/3a/3a_scores.tsv",
    "classes": "reference/01_Main_Figures/Figure_3/data/3b/3b_class_scores.tsv",
    "weights": "reference/02_Supplementary_Figures/Figure_S4/data/S4b/S4b_class_weighting.tsv",
    "scatter": "reference/01_Main_Figures/Figure_3/data/3e/3e_cross_regime.tsv",
    "ranks": "reference/02_Supplementary_Figures/Figure_S4/data/S4c/S4c_rank_variation.tsv",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def average_ranks(values):
    """Average ranks, ascending, independently along the last axis."""
    values = np.asarray(values)
    other = values[..., None, :]
    current = values[..., :, None]
    return (current > other).sum(axis=-1) + (1 + (current == other).sum(axis=-1)) / 2


def verify_s2f(checkpoints, series):
    groups = defaultdict(list)
    require(len({r["DisplayName"] for r in checkpoints}) == len(checkpoints) == 42, "S2f checkpoint roster")
    for row in checkpoints:
        groups[row["Model_Category"], row["series"]].append(float(row["Mean_Spearman"]))
    require(len(groups) == len(series) == 19, "S2f series count")
    counts = Counter(r["Model_Category"] for r in checkpoints)
    series_counts = Counter(category for category, _ in groups)
    same([counts[c] for c in CLASSES], [6, 17, 12, 7])
    same([series_counts[c] for c in CLASSES], [2, 9, 3, 5])
    for row in series:
        values = groups.pop((row["Model_Category"], row["series"]))
        same([len(values), np.mean(values)], [int(row["n_models"]), float(row["mean"])])
    print("S8B row 3 | S2f: 42 checkpoints, 19 class-series means verified; category counts 6/17/12/7 and 2/9/3/5")


def verify_weights(table, expected_keys, model_info, averages):
    """Rebuild checkpoint and series means within each class for each reported setting."""
    keys = [(r.get("setting"), r["category"]) for r in table]
    require(len(keys) == len(expected_keys) and set(keys) == expected_keys, "Category table entries")
    for key, row in zip(keys, table):
        setting, category = key
        by_series = defaultdict(list)
        for name, (model_class, series) in model_info.items():
            if model_class == category:
                by_series[series].append(averages[setting][name])
        values = [v for group in by_series.values() for v in group]
        same([len(values), len(by_series), np.mean(values), np.mean([np.mean(v) for v in by_series.values()])],
             [int(row["models"]), int(row["series"]), float(row["checkpoint_mean"]), float(row["series_mean"])])


def verify_supervised(data):
    scores = defaultdict(dict)
    model_info = {}
    for row in data["scores"]:
        setting, name = row["setting"], row["model"]
        if setting in EIGHT:
            require(name not in scores[setting], f"Duplicate score: {setting}, {name}")
            scores[setting][name] = float(row["rho"])
            info = row["category"], row["series"]
            require(model_info.setdefault(name, info) == info, f"Inconsistent model identity: {name}")
    names = sorted(model_info)
    require(len(names) == 42 and all(set(scores[s]) == set(names) for s in EIGHT), "Incomplete eight-setting roster")
    matrix = np.array([[scores[s][name] for name in names] for s in EIGHT])
    require(np.isfinite(matrix).all(), "Nonfinite supervised score")
    ranks = average_ranks(-matrix)
    mean_rank = dict(zip(names, ranks.mean(axis=0)))
    rank_sd = dict(zip(names, ranks.std(axis=0, ddof=1)))
    scores[None] = dict(zip(names, matrix.mean(axis=0)))
    counts = [sum(category == c for category, _ in model_info.values()) for c in CLASSES]
    series_counts = [len({s for category, s in model_info.values() if category == c}) for c in CLASSES]
    same(counts, [7, 17, 10, 4])
    same(series_counts, [2, 11, 3, 4])
    verify_weights(data["classes"], {(s, c) for s in FOUR for c in CLASSES}, model_info, scores)
    verify_weights(data["weights"], {(None, c) for c in CLASSES}, model_info, scores)
    print("S8B row 5 | Fig. 3b: 16 class means; S4b: four classes, both weighting schemes; 38 checkpoints, 20 class-series combinations")
    table = data["ranks"]
    require(len(table) == 42 and {r["model"] for r in table} == set(names), "S4c rank table roster")
    for row in table:
        name = row["model"]
        same([mean_rank[name], rank_sd[name]], [float(row["mean_rank"]), float(row["rank_sd"])])
    print("S8B row 10 | S4c: 42 rank means and sample SDs verified from 336 entry-setting scores")
    return mean_rank


def verify_3e(scatter, mean_rank):
    names = [r["model"] for r in scatter]
    require(len(scatter) == len(set(names)) == 23 and len({r["series"] for r in scatter}) == 13, "3e roster")
    x = np.array([float(r["ZS_Score"]) for r in scatter])
    y = np.array([float(r["supervised_score"]) for r in scatter])
    same(y, [(43 - mean_rank[name]) / 42 for name in names])
    rho = np.corrcoef(average_ranks(x), average_ranks(y))[0, 1]
    pearson = np.corrcoef(x, y)[0, 1]
    # Match the panel cutoff and include any ties at third place.
    top_x = x >= np.sort(x)[-3]
    top_y = y >= np.sort(y)[-3]
    same([top_x.sum(), top_y.sum(), (top_x & top_y).sum()], [3, 3, 0])

    rng = np.random.Generator(np.random.PCG64(42))
    draws = []
    for _ in range(100):
        pairs = rng.integers(len(scatter), size=(1000, len(scatter)))
        rx, ry = average_ranks(x[pairs]), average_ranks(y[pairs])
        rx -= rx.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        draws.append((rx * ry).sum(axis=1) / np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1)))
    draws = np.concatenate(draws)
    require(np.isfinite(draws).all(), "Undefined bootstrap correlations")
    lower, upper = np.quantile(draws, [0.025, 0.975], method="linear")
    same([round(rho, 3), round(pearson, 3), round(lower, 3), round(upper, 3)], [-0.088, -0.039, -0.545, 0.403])
    print(f"S8B row 4 | Fig. 3e: 23 entries, 13 series; rho={rho:.10f}, r={pearson:.10f}, top-three overlap=0")
    print(f"  Spearman paired entry bootstrap: 100000 draws, PCG64 seed 42, 95% percentile CI [{lower:.8f}, {upper:.8f}]")
    return rho, pearson, lower, upper


def check_workbook(path, stats, data):
    from openpyxl import load_workbook

    rho, pearson, lower, upper = stats
    labels = {3: ("S2f",), 4: ("3e",), 5: ("3b", "S4b"), 10: ("S4c",)}
    # Rerank the same models after excluding the two AlphaSeq settings.
    settings = [s for s in EIGHT if not s.startswith("AlphaSeq")]
    scores = {(r["setting"], r["model"]): float(r["rho"]) for r in data["scores"] if r["setting"] in settings}
    names = sorted({m for _, m in scores})
    require(len(names) == 42 and len(scores) == 42 * 6, "Six-setting comparison")
    ranks = average_ranks(-np.array([[scores[s, m] for m in names] for s in settings]))
    mean = dict(zip(names, ranks.mean(axis=0)))
    x = [float(r["ZS_Score"]) for r in data["scatter"]]
    y = [-mean[r["model"]] for r in data["scatter"]]
    sensitivity = np.corrcoef(average_ranks(np.asarray(x)), average_ranks(np.asarray(y)))[0, 1]
    same(sensitivity, 0.01383399209486166)
    expected = {3: [42, 19, 6, 17, 12, 7, 2, 9, 3, 5],
                4: [round(rho, 3), 95, round(lower, 2), round(upper, 2), round(pearson, 3)],
                5: [38, 20], 10: [42, 336]}
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = wb["S8B_statistical_index"]
        for row, tokens in labels.items():
            label = str(sheet[f"A{row}"].value)
            require(all(t in label for t in tokens), f"Wrong reference in S8B!A{row}: {label}")
            summary = str(sheet[f"D{row}"].value).replace("−", "-")
            numbers = re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?", summary)
            same(list(map(float, numbers)), expected[row])
        require("top three" in sheet["D4"].value.lower() and "no entry" in sheet["D4"].value.lower(),
                "Unconfirmed top-three statement in S8B!D4")
        require(all("pending" not in str(value).lower() for row in sheet.values for value in row),
                "A Pending label remains in S8B")
    finally:
        wb.close()
    print("Workbook: four revised panel references and numerical summaries verified; zero Pending cells in S8B")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="extracted revision-data directory")
    parser.add_argument("--workbook", type=Path, help="Also verify the four cell summaries in a finished S8 (.xlsx)")
    args = parser.parse_args()
    data = {}
    for key, path in PATHS.items():
        with (args.root / path).open(encoding="utf-8-sig", newline="") as f:
            data[key] = list(csv.DictReader(f, delimiter="\t"))
    verify_s2f(data["checkpoints"], data["series"])
    mean_rank = verify_supervised(data)
    stats = verify_3e(data["scatter"], mean_rank)
    if args.workbook:
        check_workbook(args.workbook, stats, data)


if __name__ == "__main__":
    main()
