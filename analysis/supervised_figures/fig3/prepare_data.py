"""Rebuild aggregate figure tables from the revision tables and supplied summaries."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_reference import check_output, compare, verify


INPUTS = Path(__file__).resolve().parents[1] / "inputs"
SETS = ["HER2", "SAbDab", "PPB", "AbELA-Q", "ABBind", "SKEMPI", "BindingGYM",
        "AbDesign_cluster", "AbDesign_antigen", "AlphaSeq_full", "AlphaSeq_1k"]
PRIMARY = ["AbDesign_cluster", "AlphaSeq_full", "AlphaSeq_1k", "HER2", "PPB", "SAbDab", "AbELA-Q", "SKEMPI"]
FOUR = ["HER2", "SAbDab", "PPB", "AbELA-Q"]
CLASSES = ["Antibody-Specific", "Autoregressive", "Masked LM", "Structure-Aware"]
SET_META = [
    ("HER2", "HER2", "HER2", "pKD", "Random", "Single-antigen interpolation"),
    ("SAbDab", "SAbDab", "SAbDab", "pKD", "Joint cluster", ""),
    ("PPB", "PPB", "PPB", "pKD", "Joint cluster", ""),
    ("AbELA-Q", "AbELA-Q", "AbELA-Q", "EC50-derived surrogate", "Joint cluster", "222 predictions per entry in the original five folds"),
    ("ABBind", "AB-Bind", "AB-Bind", "ΔΔG", "Cluster", "S5 reports 206 of 210 correlations. Stored predictions for the leading pair are incomplete. These counts do not measure prediction coverage."),
    ("SKEMPI", "SKEMPI", "SKEMPI", "pKD", "Cluster", "Incorrect chain order was reported for some original records. The affected rows and relevance to the current scores remain unresolved."),
    ("BindingGYM", "BindingGYM", "BindingGYM", "DMS fitness", "Repeated random", "Incorrect chain inputs were reported for some original records. The affected rows and relevance to the current scores remain unresolved."),
    ("AbDesign_cluster", "AbDesign (cluster)", "AbDesign / cluster", "Transformed ELISA ratio", "Joint cluster", "Original target reverses the order of the measured ratio"),
    ("AbDesign_antigen", "AbDesign (cross-antigen)", "AbDesign / antigen", "Transformed ELISA ratio", "Antigen group", "Same 658 variants as the cluster setting"),
    ("AlphaSeq_full", "AlphaSeq (full)", "AlphaSeq / full", "pKD (reported)", "Random", "S5 reports 121 correlations in 126 positions (42 entries × 3). The archive specifies 210 positions (42 × 5). Some saved predictions map to a different split. Fold correspondence remains unresolved."),
    ("AlphaSeq_1k", "AlphaSeq (downsample1k)", "AlphaSeq / 1k", "pKD (reported)", "Random", "Fixed 1,000-member list. Run membership unresolved"),
]


def read_tsv(path):
    return pd.read_csv(path, sep="\t")


def same(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=0, atol=1e-12)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_zero_shot_sources(root, scores):
    """Check all 520 cells against Fig. 2 source data and reweight the 130 BindingGYM points."""
    from zipfile import ZipFile

    with ZipFile(root / "source_data/Figure_2_Source_Data.zip") as archive:
        grid = pd.read_csv(archive.open("2ab_overview.tsv"), sep="\t")
        assay = pd.read_csv(archive.open("BindingGYM_assay_weights.tsv"), sep="\t")
    keys = ["panel", "model", "protocol"]
    source = grid.pivot(index=keys, columns="dataset", values="spearman").sort_index()
    values = scores.rename(columns=dict(zip(scores.columns[:3], keys))).set_index(keys).sort_index()
    assert source.shape == values.shape == (130, 4) and source.index.equals(values.index)
    same(source, values[source.columns])
    assay = assay.rename(columns={"scoring": "protocol"})
    assert len(assay) == 1040 and not assay.duplicated(keys + ["assay"]).any()
    assert (assay.groupby(keys).size() == 8).all() and (assay.weight >= 0).all()
    used = assay[assay.weight > 0].copy()
    assert np.isfinite(used.rho).all()
    same(used.weight, 1 / used.groupby(keys).rho.transform("size"))
    result = used.assign(wrho=used.rho * used.weight).groupby(keys).wrho.sum().sort_index()
    assert result.index.equals(source.index)
    same(result, source["BindingGYM"])


def prepare(dest, inputs):
    check_output(inputs, dest)
    dest.mkdir(parents=True, exist_ok=True)
    checks = {
        "3a_scores.tsv": ["setting", "model"],
        "3b_class_scores.tsv": ["setting", "category"],
        "3c_input_pairs.tsv": ["dataset", "setting", "native", "control"],
        "Structural_input_scores.tsv": ["Dataset", "Setting", "Model", "Input"],
        "3d_leaders.tsv": ["first", "second"],
        "3d_paired_draws.tsv": ["draw"],
        "3e_cross_regime.tsv": ["model"],
        "S4a_public_scores.tsv": ["panel", "model"],
        "S4a_public_pairs.tsv": ["panel", "setting"],
        "S4b_class_weighting.tsv": ["category"],
        "S4c_rank_variation.tsv": ["model"],
    }

    def save(data, name):
        if name in checks:
            verify(inputs, name, data, checks[name])
        data.to_csv(dest / name, sep="\t", index=False, float_format="%.16g")

    roster = read_tsv(inputs / "supervised_alias_and_series_roster.tsv")[["DisplayName","Type","series"]].drop_duplicates()
    assert len(roster) == roster.DisplayName.nunique() == 42
    workbooks = {
        "S4": inputs / "s4_counts.tsv",
        "S5": inputs.parent / "tables" / "Supplementary_Table_S5_supervised_model_performance.xlsx",
    }
    hashes = {key: sha(path) for key, path in workbooks.items()}
    if hashes["S5"] != json.loads((inputs / "S5_checksum.json").read_text())["revision_s5_sha256"]:
        raise ValueError("Unexpected Supplementary Table S5")
    splits = read_tsv(workbooks["S4"]).set_index("Dataset")
    groups, means = [], []
    # S5 includes two additional AbCoV sheets outside the Fig. 3a comparison.
    settings = SETS + ["AbCoV_IC50", "AbCoV_KD"]
    with pd.ExcelFile(workbooks["S5"], engine="openpyxl") as s5:
        sheets = {key: "AB-Bind" if key == "ABBind" else key for key in settings}
        assert set(s5.sheet_names) == {"Index", *sheets.values()}
        for key, sheet in sheets.items():
            tab = s5.parse(sheet, header=1)
            ids = ["Model", "DisplayName", "Type", "Fold"]
            assert not tab[ids].isna().any().any()
            assert set(tab.DisplayName) == set(roster.DisplayName) and tab.Model.nunique() == 42
            assert not tab.duplicated(["DisplayName", "Fold"]).any()
            # Count workbook positions independently of the registered split plan.
            slots = 3 if key in ("AbDesign_cluster", "AlphaSeq_full") else 5
            assert len(tab) == 42 * slots and set(tab.Fold) == set(range(1, slots + 1))
            tab["value"] = pd.to_numeric(tab.Spearman, errors="raise")
            assert np.isfinite(tab.value.dropna()).all()
            stats = tab.groupby(["Model", "DisplayName"]).value.agg(["mean", "count", "size"]).reset_index()
            assert len(stats) == 42 and stats["size"].eq(slots).all() and stats["count"].gt(0).all()
            means.append(stats.assign(sheet=key))
            if key not in SETS:
                continue
            item = tab.groupby(["DisplayName", "Type"]).value.agg(["mean", "count"]).reset_index()
            item.columns = ["model", "category", "rho", "valid_folds"]
            assert len(item) == 42 and item.rho.notna().all()
            item["setting"] = key
            item["rank"] = item.rho.rank(ascending=False)
            groups.append(item)
    registry = read_tsv(inputs / "S5_fold_means_reference.tsv")
    derived = pd.concat(means, ignore_index=True)
    assert len(derived) == 546 and derived.sheet.isin(SETS).sum() == 462
    compare(derived, registry, ["sheet", "Model", "DisplayName"], label="S5 fold means")
    all_scores = pd.concat(groups, ignore_index=True).merge(
        roster[["DisplayName","Type","series"]], left_on=["model","category"], right_on=["DisplayName","Type"], validate="many_to_one"
    ).drop(columns=["DisplayName","Type"])
    assert len(all_scores) == 462 and all_scores.groupby("model").category.nunique().eq(1).all()
    save(all_scores[["setting","model","category","series","rho","rank","valid_folds"]], "3a_scores.tsv")

    protocol = []
    for key, s4key, label, readout, split, note in SET_META:
        rows = all_scores[all_scores.setting.eq(key)]
        ref = splits.loc[s4key]
        protocol.append([key,label,int(ref["Total records"]),readout,split,int(ref.Folds),
                         int(rows.valid_folds.sum()),42*int(ref.Folds),note])
    pdata = pd.DataFrame(protocol, columns=["setting","label","source_records","readout","registered_split","registered_folds","numeric_fold_scores","registered_fold_slots","qualification"])
    save(pdata, "Supervised_settings.tsv")

    # Compare classes within settings before averaging across settings.
    family = all_scores[all_scores.category.isin(CLASSES)]
    columns = ["category","models","series","checkpoint_mean","series_mean"]
    def weights(frame):
        rows = []
        for label in CLASSES:
            g = frame[frame.category.eq(label)]
            assert g.model.is_unique
            rows.append([label,len(g),g.series.nunique(),g.rho.mean(),g.groupby("series").rho.mean().mean()])
        return pd.DataFrame(rows, columns=columns)
    by_assay = pd.concat([weights(family[family.setting.eq(s)]).assign(setting=s) for s in FOUR], ignore_index=True)
    assert len(by_assay) == 16 and by_assay.models.sum() == 4 * 38
    save(by_assay, "3b_class_scores.tsv")
    per_entry = family[family.setting.isin(PRIMARY)].groupby(["model","category","series"],as_index=False).rho.mean()
    assert len(per_entry)==38
    weighted = weights(per_entry)
    assert len(weighted) == 4 and weighted.series.sum() == 20
    save(weighted, "S4b_class_weighting.tsv")

    pairs = read_tsv(inputs / "structure_pairs.tsv")
    assert len(pairs)==6 and set(zip(pairs.setting,pairs.records))=={("all483",483),("all249",249),("cluster",658),("antigen",658)}
    save(pairs, "3c_input_pairs.tsv")

    baseline = all_scores[all_scores.setting.eq("AbELA-Q")].set_index("model").rho
    with np.load(inputs / "AbELA_Q_bootstrap_model_means.npz", allow_pickle=False) as boot:
        names = boot["display_names"]
        same(baseline.loc[names],boot["base_mean_rho"])
        i,j = np.argsort(-boot["base_mean_rho"])[:2]
        assert (names[i],names[j])==("SaProt-650M (PDB)","ESM2-3B")
        valid = boot["valid_all_models"]
        samples = boot["mean_rho"][valid]
        delta = samples[:,i]-samples[:,j]
        q = np.quantile(delta,[.025,.975])
        point = baseline.at[names[i]]-baseline.at[names[j]]
        assert int(valid.sum())==1998 and len(valid)==2000
        assert int(boot["n_antigen_groups"])==14 and int(boot["n_antibody_clusters"])==121
        save(pd.DataFrame({"draw":boot["replicate_1based"][valid],"paired_delta":delta}),"3d_paired_draws.tsv")
        save(pd.DataFrame([[names[i],names[j],baseline.at[names[i]],baseline.at[names[j]],point,*q,int(valid.sum()),len(valid),222,14,121]],
                          columns=["first","second","rho_first","rho_second","delta","low","high","valid","draws","records","antigen_groups","antibody_clusters"]),"3d_leaders.tsv")

    matrix = all_scores.pivot(index="model",columns="setting",values="rho")
    pair_scores = []; public_details=[]
    for panel, s1, s2 in [("f","SKEMPI","ABBind"),("g","SAbDab","PPB")]:
        wide = matrix[[s1,s2]].copy()
        wide.columns = ["score_x","score_y"]
        wide["two_assay_mean"] = wide.mean(axis=1)
        assert len(wide) == 42 and wide.index.is_unique and wide.notna().all().all()
        leaders = wide.sort_values("two_assay_mean", ascending=False).index[:2].tolist()
        for setting,field in [(s1,"score_x"),(s2,"score_y"),("Mean","two_assay_mean")]:
            v1,v2 = wide.loc[leaders,field]
            public_details.append([panel,setting,*leaders,v1,v2,v1-v2])
        pair_scores.append(wide.reset_index().assign(panel=panel,setting_x=s1,setting_y=s2))
    current_scores = pd.concat(pair_scores, ignore_index=True)
    save(current_scores, "S4a_public_scores.tsv")
    save(pd.DataFrame(public_details,columns=["panel","setting","first","second","rho_first","rho_second","delta"]),"S4a_public_pairs.tsv")

    inventory = read_tsv(inputs / "s3_scope.tsv")
    intersection = inventory.loc[
        inventory["Zero-shot evaluation (all protocols)"].eq("Yes")
        & inventory["Supervised evaluated in S5"].eq("Yes"), "Display Name"]
    s6 = inputs.parent / "tables" / "Supplementary_Table_S6_zero_shot_scores.xlsx"
    with pd.ExcelFile(s6, engine="openpyxl") as wb:
        scores = wb.parse("Fig2_scores", header=1)
    check_zero_shot_sources(inputs.parent, scores)

    metrics = read_tsv(inputs / "s6_wt_full.tsv")
    wt = metrics.loc[metrics["Scoring mode"].eq("WT-marginals")
                     & metrics["Input mode"].eq("Full Sequence")
                     & metrics["Display name"].isin(intersection)]
    means = wt.groupby(["Display name", "Dataset"]).Spearman.mean().unstack()
    eligible = means.dropna().mean(axis=1).sort_values(ascending=False, kind="stable")
    assert len(intersection) == 28 and means.shape[1] == 4 and len(eligible) == 23
    shared = roster.set_index("DisplayName").loc[eligible.index].assign(ZS_Score=eligible)
    ranks = all_scores.pivot(index="model",columns="setting",values="rank")[PRIMARY]
    data = shared[["Type","series","ZS_Score"]].copy()
    data["supervised_score"] = (43-ranks.loc[data.index].mean(axis=1))/42
    rho = data.ZS_Score.rank().corr(data.supervised_score.rank())
    omit = data[data.series.ne("SaProt")]
    r2 = omit.ZS_Score.rank().corr(omit.supervised_score.rank())
    same([rho,data.ZS_Score.corr(data.supervised_score)],[-0.08796639754586107,-0.039252351875305944])
    without_alpha = ranks.loc[data.index, [s for s in PRIMARY if not s.startswith("AlphaSeq")]]
    assert without_alpha.shape == (23, 6)
    sensitivity = data.ZS_Score.rank().corr((-without_alpha.mean(axis=1)).rank())
    same(sensitivity, 0.01383399209486166)
    assert len(data)==23 and len(omit)==20
    save(data.rename_axis("model").reset_index(),"3e_cross_regime.tsv")
    sd = pd.DataFrame({"mean_rank":ranks.mean(axis=1),"rank_sd":ranks.std(axis=1,ddof=1)})
    assert len(sd) == 42 and ranks.shape == (42, 8)
    save(sd.join(roster.set_index("DisplayName").Type).reset_index(),"S4c_rank_variation.tsv")

    cfg = pd.read_csv(inputs / "structural_configurations.csv")
    assert len(cfg)==35 and cfg.groupby("Dataset").size().to_dict()=={"ABBind":5,"AbDesign":10,"BindingGYM":5,"PPB":7,"SAbDab":3,"SKEMPI":5}
    assert set(cfg.loc[cfg.Dataset.eq("SAbDab"),"Setting"])=={"all_249"}
    save(cfg,"Structural_input_scores.tsv")
    sources = {
        "S4_counts_extract": {"file": workbooks["S4"].name, "sha256": hashes["S4"]},
        "revision_S5_workbook": {"file": workbooks["S5"].name, "sha256": hashes["S5"]},
        "S5_reference": {"keys": len(derived), "sha256": sha(inputs / "S5_fold_means_reference.tsv")},
        "bootstrap_bundle":sha(inputs / "AbELA_Q_bootstrap_model_means.npz"),
        "historical_class_scope":PRIMARY, "main_class_scope":FOUR, "zero_shot_score":"S6_zero_shot, Full Sequence, WT-marginals, equal dataset weights", "S6_sha256":sha(s6),
        "overview_cells":len(all_scores), "public_entries_per_pair":42, "structure_pairs":len(pairs),
        "paired_draws_valid":int(valid.sum()), "paired_draws_total":len(valid),
        "cross_regime_rho":rho, "without_AlphaSeq":sensitivity,"without_SaProt":r2, "supplementary_configurations":len(cfg),
        "source_data_sha256":{p.name:sha(p) for p in sorted(dest.glob("*.tsv"))},
    }
    (dest/"verification.json").write_text(json.dumps(sources,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the calculated TSVs")
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    args = parser.parse_args()
    prepare(args.output, args.inputs)
