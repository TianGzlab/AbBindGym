"""Reconcile the table extracts, figures and group summaries offline."""
import argparse
import csv
import hashlib
import json
import math
import re
from itertools import combinations
from statistics import correlation
import shutil
from collections import Counter
from pathlib import Path
from openpyxl import load_workbook


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def match(a, b, where):
    if str(a) == str(b):
        return
    try:
        if math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-12):
            return
    except (TypeError, ValueError):
        pass
    raise ValueError(f"Different values at {where}: {a!r} versus {b!r}")


def book_for(d, n):
    path, = (d / "tables").glob(f"*_S{n}_*.xlsx")
    return load_workbook(path, read_only=True, data_only=True)


def extracts(d):
    checked = {}
    meta = json.loads((d/"statistics/table_extracts.json").read_text())
    for name, m in meta.items():
        path = d / "tables" / m["workbook"]
        assert sha(path) == m["sha256"], path
        b = load_workbook(path, read_only=True, data_only=True)
        stream = iter(b[m["sheet"]].values)
        next(stream)
        header = next(stream)
        columns = [header.index(field) for field in m["columns"]]
        rows = [r for r in stream if r[0] is not None]
        b.close()
        if name == "s3_scope.tsv":
            assert rows[16][4] == "ProGen2", "S3 E19"
            registry = {}
            inventory = {r[1]:r[2] for r in rows}
            assert len(inventory) == len(rows) == 61
            for p in [d/"registry/model_versions.json", Path(__file__).parent/"registry/model_runtime_versions.json"]:
                records = json.loads(p.read_text())["entries"]
                assert len(records) == 61
                assert {r["model_key"]:r["display_name"] for r in records} == inventory
                registry[p.name] = len(records)
        if name == "s6_wt_full.tsv":
            rows = [r for r in rows if r[4:6] == ("WT-marginals", "Full Sequence")]
        tab = read_tsv(d / "statistics" / name)
        assert len(rows) == len(tab) == m["rows"]
        for i, (r, t) in enumerate(zip(rows, tab), 2):
            for col, field in zip(columns, m["columns"]):
                match(r[col], t[field], (name, i, field))
        checked[name] = len(rows)
    return {"table_extract_rows": checked, "registry_key_and_name_counts": registry}


def screening(d):
    b = book_for(d, 9)
    tables = {ws.title: list(ws.values) for ws in b}
    b.close()
    excluded = set()
    n = Counter()
    for name, table in tables.items():
        for i, r in enumerate(table[13:], 14):
            count, k, hits, rate, mean, lo, hi = r[2:9]
            if r[9] == "Excluded":
                assert (name, r[1], count, k) == ("BindingGYM", "HER2", 398, 39)
                assert all(r[j] == "NA" for j in (4, 5, 10, 11))
                match(mean, k/count, (name, i, "random mean"))
                excluded.add((i, r[0]))
                continue
            assert 0 < k <= count and 0 <= lo <= hi <= 1, (name, i)
            assert 0 <= r[10] <= hits + 1e-10 and hits <= r[11]+1e-10 <= k+1e-10, (name, i)
            match(rate, hits/k, (name, i, "hit rate"))
            match(mean, k/count, (name, i, "random mean"))
            n[name] += 1
    screen = read_tsv(d/"zero_shot_figures/data/screening_by_readout.tsv")
    fields = "model label candidates quota hits hit_rate random_mean random_low random_high comparison min_hits max_hits".split()
    seen = set()
    for t in screen:
        name = t["dataset"]
        addr = re.fullmatch(r"A(\d+):L\1", t["S9_rows"])
        assert addr, t["S9_rows"]
        i = int(addr.group(1))
        assert i >= 14 and (name, i) not in seen
        seen.add((name, i))
        for cell, key in zip(tables[name][i-1][:12], fields):
            match(cell, t[key], (name, i, key))
    assert excluded == {(17, "IgT5 Unpaired"), (32, "IgT5"), (50, "IgBERT"),
                        (53, "IgBERT Unpaired"), (71, "AbLang2")}
    assert not any(("BindingGYM", i) in seen for i, _ in excluded)
    assert len(seen) == 72 and sum(n.values()) == 1173
    return {"S9_excluded":len(excluded), "S9_hit_rate_and_random_mean_rows": dict(n), "fig2e_mapped_rows":len(seen)}


def overlap(d):
    """Only the aggregate cells printed in S10 are used. No records are linked here."""
    sizes = {r["Dataset"]:int(r["Total records"]) for r in read_tsv(d/"statistics/s4_counts.tsv")}
    book = book_for(d, 10)
    pairs = list(book["Dataset overlap"].values)
    rows = list(book["Test-set removal"].values)
    book.close()
    names = [r[0] for r in pairs[17:21]]
    assert set(names) == {"PPB","SAbDab","AB-Bind","SKEMPI"}
    assert {tuple(r[:2]) for r in pairs[5:11]} == set(combinations(names, 2))
    for a,b,na,nb,*counts in pairs[5:11]:
        assert (na,nb) == (sizes[a],sizes[b])
        assert all(x >= 0 for x in counts)
    for r in pairs[17:21]:
        assert r[1] == sizes[r[0]] and all(0 <= x <= r[1] for x in r[2:5])
    summary = rows[5:17]
    assert len({r[:3] for r in summary}) == 12
    for r in summary:
        a,b = r[0].split(" / ")
        assert 0 < r[5] <= r[3] <= sizes[a] and 0 < r[6] <= r[4] <= sizes[b]
        assert all(-1 <= x <= 1 for x in r[7:9])
    assert rows[40][0] == "Five-fold mean scores after removing shared published measurements"
    # S10 supplies per-configuration means for this rule and these two cohorts only.
    checks = []
    for i in (6,10):
        result = rows[i-1]
        assert result[1] == "Published measurement" and result[2] in ("—","Including 3BN9")
        ranks = []
        for j,ds in enumerate(result[0].split(" / ")):
            group = [r for r in rows[43:63] if r[:2] == (result[0],ds)]
            assert len(group) == 5 and len({r[2] for r in group}) == 5
            assert all(r[3:5] == (result[3+j], result[5+j]) for r in group)
            ranks.append({})
            for r in group:
                by_time = [1 + sum(q[k] > r[k] for q in group) +
                           (sum(q[k] == r[k] for q in group)-1)/2 for k in (5,6)]
                assert tuple(by_time) == r[7:9]
                ranks[j][r[2]] = by_time
        assert ranks[0].keys() == ranks[1].keys()
        for t in range(2):
            x,y = ([values[key][t] for key in sorted(values)] for values in ranks)
            rho = correlation(x,y)
            match(result[7+t],rho,("S10 Test-set removal", i, t))
            checks.append({"row":i, "stage":["before","after"][t], "rho":rho})
    return {"S10_overlap_summary_pairs":6, "S10_cohort_size_checks":12, "S10_recomputed_ranks":40,
            "S10_published_measurement_correlations":checks, "record_linkage_rerun":False}


def identity(d, current):
    by_group = {r["omitted_group"]:r for r in read_tsv(current/"b_antigen_omissions.tsv")
                if r["omitted_group"] != "None"}
    summaries = read_tsv(d/"identity/group_identity_summary.tsv")
    summary = {(r["group_id"],r["region"]):r for r in summaries}
    assert len(summaries) == len(summary) == 56
    total = pairs = singletons = 0
    with (d/"identity/groups.tsv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f, delimiter="\t"))[1:]
    assert {r[0] for r in rows} == set(by_group) == {f"G{i:02d}" for i in range(1,15)}
    assert len(rows) == 14
    for r in rows:
        group = r[0]
        n = int(r[2])
        npairs = n*(n-1)//2
        assert group == r[1] and n == int(r[3]) and n+int(r[4]) == 222 and int(r[5]) == npairs
        assert int(r[10]) == int(by_group[group]["entries"]) == 42
        for region in ("VH","VL","VH_VL","CDR_H3"):
            agg = summary[group,region]
            assert int(agg["n_records"]) == n and int(agg["n_pairs"]) == npairs
            if region in ("VH_VL","CDR_H3"):
                col = 6 if region == "VH_VL" else 7
                if npairs:
                    assert abs(float(r[col]) - float(agg["median"])*100) < 0.0000051
                else:
                    assert not r[col] and not agg["median"]
        for i, key in [(8,"four_rho"), (9,"six_rho")]:
            match(r[i], by_group[group][key], (group, key))
        total += n
        pairs += npairs
        singletons += int(n==1)
    assert (total,pairs,singletons) == (222,2487,1)
    return {"identity_aggregate_only": {"groups":len(rows), "records":total, "pairs":pairs,
            "singletons":singletons, "omission_rhos":2*len(rows), "sequence_analysis_rerun":False}}


def sources(d, current, out):
    ref = d/"reference"
    panel = ref/"01_Main_Figures/Figure_4/data/4b"
    refs = sorted((ref/"fig4b_s9").glob("*.tsv"))
    refs.extend([panel/"4b_interval.tsv", panel/"4b_model_scores.tsv"])
    assert len(refs) == 6
    for p in refs:
        assert p.read_bytes() == (current/p.name).read_bytes(), p.name
    name = "Figure_4b_S9_source_data.xlsx"
    source = d/"source_data"/name
    assert sha(source) == "37a87a4b94b75598333caed05a6716945e939cd15e599ebe691eb90e9c008aa2", "Source workbook changed"
    checks = {
        "S9a": ("a_public_scores", "label entries rho p025 p975 valid_draws reference"),
        "S9b": ("b_antigen_omissions", "omitted_group retained_groups entries four_rho six_rho"),
        "S9c": ("c_AbELA_Q_ranks", "entry rank mean_test_fold_rho p025 p975 valid_draws"),
        "Fig 4b": ("4b_model_scores", "display_name category public_score public_rank AbELA-Q AbELA_Q_rank six_source_score six_source_rank")}
    book = load_workbook(source, read_only=True, data_only=True)
    assert set(book.sheetnames) == set(checks)
    counts = {}
    for sheet, (stem, spec) in checks.items():
        table = read_tsv(current/(stem+".tsv"))
        rows = list(book[sheet].iter_rows(min_row=6,values_only=True))
        assert len(rows) == len(table)
        for i,(r,t) in enumerate(zip(rows,table),6):
            assert len(r) == len(spec.split())
            for a,field in zip(r, spec.split()):
                match(a,t[field],(sheet,i,field))
        counts[sheet] = len(rows)
    book.close()
    assert sum(counts.values()) == 106
    shutil.copyfile(source, out/name)
    assert sha(out/name) == sha(source)
    return {"matched_source_tables":len(refs),"source_data_rows":counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data","current","out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    d, current, out = args.data, args.current, args.out
    out.mkdir(parents=True, exist_ok=False)
    result = {**extracts(d), **screening(d), **overlap(d), **identity(d,current), **sources(d,current,out)}
    (out/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
