"""Check the archived public splits and the CPU input loader without training."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supervised.common.benchmark_inputs import prepare_inputs, validate_folds
from supervised.common.public_pairs import PUBLIC_PAIRS
from verify_deposit import fingerprint


def check(data, archive):
    meta = json.loads((data / "registry/public_baseline_and_splits.json").read_text())
    with archive.open("rb") as f:
        assert fingerprint(f) == meta["zenodo"]["archive_sha256"]
    rows = []
    with ZipFile(archive) as z, TemporaryDirectory() as tmp:
        for item in meta["splits"]:
            files = []
            for part in ("split", "csv"):
                p = item[part+"_in_zenodo"]
                assert p.startswith("AbBindGym/supervised/clustered_benchmarks/")
                where = Path(tmp)/Path(p).name
                payload = z.read(p)
                assert hashlib.sha256(payload).hexdigest() == item[part+"_sha256"]
                with where.open("xb") as target:
                    target.write(payload)
                files.append(where)
            split, src = files
            split_hash, csv_hash, target = PUBLIC_PAIRS[split.name]
            assert (split_hash, csv_hash) == (item["split_sha256"],item["csv_sha256"])
            obj = json.loads(split.read_text())
            n = item["csv_rows"]
            folds = validate_folds(obj,n,"",item["n_folds"],archived=True)
            frame = pd.read_csv(src, low_memory=False)
            assert len(frame) == n and frame.entry_id.nunique() == n
            m = obj["meta"]
            group = m.get("group_by",m.get("group_key",m.get("cluster_column")))
            prepared = prepare_inputs(src, target, split, len(folds))
            assert prepared.archived and prepared.folds == folds
            loaded = prepared.dataset
            assert loaded.entry_id.equals(frame.entry_id) and len(loaded) == n
            if split.name in {
                "Engelhart2024_AlphaSeq_random_k5_seed314.json",
                "AlphaSeq_downsample1k_random_k5_seed314.json",
                "HER2_random_k5_seed314.json",
                "SKEMPI_seqcluster_k5_seed314.json",
                "Dunbar2014_SabDab_seqcluster_k5_seed314.json",
            }:
                import numpy as np
                assert frame["IC50 [ug/mL]"].isna().all()
                kd = frame["KD(M)"] if "KD(M)" in frame else frame["Affinity_Kd_nM"] * 1e-9
                assert prepared.kd_metrics and np.isfinite(kd).all() and (kd > 0).all()
                np.testing.assert_allclose(loaded.affinity, -np.log10(kd), atol=1e-10, rtol=0)
            if src.name == "BindingGYM.csv":
                # Independently read the archived fields as strings, preserving literal blanks.
                raw = pd.read_csv(src, keep_default_na=False, low_memory=False)
                assert prepared.use_dms and not prepared.kd_metrics
                assert loaded.affinity.equals(raw.DMS_score)
                for dst, source in [("HC","Ab_heavy_chain_seq"), ("LC","Ab_light_chain_seq"), ("Antigen","Ag_seq")]:
                    assert loaded[dst].equals(raw[source]), source
                assert loaded.source_row_index.equals(raw.source_row_index)
                assert loaded.dataset_id.equals(raw.dataset_id) and raw.dataset_id.nunique() == 8
                no_ag = loaded.Antigen.eq("")
                no_ab = loaded.HC.eq("") & loaded.LC.eq("")
                assert no_ag.sum() == 1218 and no_ab.sum() == 2732 and not (no_ag & no_ab).any()
                assert len(loaded) == 72841
                assert len(folds) == 5
                assert all([len(fold[part]) for part in ("train_idx", "valid_idx", "test_idx")]
                           == [50989, 7284, 14568] for fold in folds)
            for i, fold in enumerate(folds,1):
                idx = [fold[p+"_idx"] for p in ("train","valid","test")]
                assert sorted(sum(idx,[])) == list(range(n))
                if group:
                    assert frame[group].notna().all()
                    groups = [set(frame[group].iloc[part]) for part in idx]
                    assert all(a.isdisjoint(b) for a,b in combinations(groups,2))
                rows.append([src.stem,i,n,*map(len,idx),group or "","PASS"])
    assert len({r[0] for r in rows}) == len(PUBLIC_PAIRS) == 12
    # Compare the first deposited split to the design counts, independently of S5.
    names = {"SKEMPI_with_clusters": "SKEMPI", "SabDab_with_clusters": "SAbDab",
             "PPB_with_clusters": "PPB", "HER2_with_clusters": "HER2",
             "Rawat2022_AbCoV_with_clusters_ic50pkd": "AbCoV (IC50-derived)",
             "Rawat2022_AbCoV_with_clusters_pkd": "AbCoV (measured Kd)",
             "AbDesign_antigen": "AbDesign (cross-antigen)", "AbDesign_with_clusters": "AbDesign (cluster)",
             "AB-Bind_with_clusters": "AB-Bind", "Engelhart2024_AlphaSeq": "AlphaSeq (full)",
             "AlphaSeq_downsample1k": "AlphaSeq (downsample1k)", "BindingGYM": "BindingGYM"}
    counts = pd.read_excel(next((data / "tables").glob("*_S4_*.xlsx")), header=1).set_index("Dataset")
    assert set(names) == {r[0] for r in rows} and len(set(names.values())) == 12
    for row in rows:
        if row[1] == 1:
            fields = ["Total records", "Train", "Validation", "Test"]
            assert row[2:6] == counts.loc[names[row[0]], fields].tolist(), row[0]
    assert len(rows) == 58 and sum(bool(r[-2]) for r in rows) == 38
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    rows = check(args.data,args.archive)
    with args.out.open("x",newline="",encoding="utf-8") as handle:
        tsv = csv.writer(handle,delimiter="\t",lineterminator="\n")
        tsv.writerow(["setting","fold","records","train","validation","test","group_field","loader"])
        tsv.writerows(rows)
    print(f"{len({r[0] for r in rows})} public pairs loaded, {len(rows)} valid partitions, {sum(bool(r[-2]) for r in rows)} group checks.")


if __name__ == "__main__":
    main()
