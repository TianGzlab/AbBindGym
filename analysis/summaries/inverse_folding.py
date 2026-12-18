"""Summarize matched predictions, keeping input context, reference rule, and cohort explicit."""
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

NEW=("protein_mpnn","ligand_mpnn","esm_if1","antifold")
OLD=("ProSST-1024","ProSST-2048","ProSST-4096")
CONTEXT=("full","local")


def table(file,rows):
    with file.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader();writer.writerows(rows)


def rank_vector(x):
    v=rankdata(x,method="average")
    v-=v.mean()
    return v/np.linalg.norm(v)


def summarize(root):
    out=root/"results"
    frozen=json.loads((out/"verification.json").read_text())
    new_path=out/"scores.tsv.gz"
    assert hashlib.sha256(new_path.read_bytes()).hexdigest()==frozen["scores_sha256"]
    old_path=root/"historical/historical_scores.tsv.gz"
    with gzip.open(new_path,"rt") as f:
        records={}
        for row in csv.DictReader(f,delimiter="\t"):
            key=row["variant_id"],row["context"]
            assert key not in records
            for m in NEW:row[m]=float(row[m])
            row["label"]=float(row["label"])
            records[key]=row
    with gzip.open(old_path,"rt") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            r=records[row["variant_id"],row["context"]]
            assert r["dataset"]==row["dataset"] and r["original_view_matches"]=="1" and row["model"] not in r
            r[row["model"]]=float(row["score"])
    ids={vid for vid,mode in records}
    common={vid for vid in ids if all(m in records[vid,mode] for m in OLD for mode in CONTEXT)}
    data=defaultdict(list)
    for r in records.values():
        scopes=["four_models"]
        if r["original_view_matches"]=="1":scopes.append("four_models_original_input")
        if r["variant_id"] in common:scopes.append("seven_models_same_records")
        for s in scopes:data[s,r["dataset"],r["context"]].append(r)
    summary=[]; unit_table=[]; by_composite=defaultdict(list)
    for (scope,ds,context),scope_rows in sorted(data.items()):
        models=NEW+OLD if scope=="seven_models_same_records" else NEW
        for rule in ("include_explicit_WT","mutants_only"):
            subset=[r for r in scope_rows if rule=="include_explicit_WT" or r["is_WT"]=="0"]
            groups=defaultdict(list)
            for r in subset:groups[r["unit"]].append(r)
            per_unit={}
            for unit,unit_rows in groups.items():
                values=np.array([[r[k] for k in ("label",*models)] for r in unit_rows])
                if len(values)<2 or any(np.ptp(v)==0 for v in values.T):continue
                truth=rank_vector(values[:,0])
                rho={m:float(truth@rank_vector(values[:,i])) for i,m in enumerate(models,1)}
                for i,m in enumerate(models,1):
                    independent=float(spearmanr(values[:,0],values[:,i]).statistic)
                    assert math.isclose(rho[m],independent,abs_tol=2e-12)
                    unit_table.append(dict(scope=scope,dataset=ds,context=context,reference_rule=rule,
                                           unit=unit,n=len(unit_rows),model=m,spearman=rho[m]))
                per_unit[unit]=rho
            for minimum in (2,3):
                valid=[u for u in per_unit if len(groups[u])>=minimum]
                means={m:math.fsum(per_unit[u][m] for u in valid)/len(valid) if valid else None for m in models}
                if rule=="include_explicit_WT" and minimum==2 and valid:
                    arr=np.array([means[m] for m in models]);sd=arr.std(ddof=1)
                    if sd>0:
                        for m in models:by_composite[scope,m].append((ds,context,means[m],(means[m]-arr.mean())/sd))
                id_hash=hashlib.sha256("\n".join(sorted(r["variant_id"] for r in subset)).encode()).hexdigest()
                for m in models:
                    summary.append(dict(scope=scope,dataset=ds,context=context,reference_rule=rule,min_unit_n=minimum,
                                    mutant_records=sum(r["is_WT"]=="0" for r in subset),
                                    explicit_WT=sum(r["is_WT"]=="1" for r in subset),units_before_metric=len(groups),
                                    units_used=len(valid),records_in_units_used=sum(len(groups[u]) for u in valid),
                                    model=m,mean_within_unit_spearman=means[m],record_ids_sha256=id_hash))
    table(out/"dataset_spearman.tsv",summary)
    table(out/"unit_spearman.tsv",unit_table)
    composite=[]
    for scope in sorted({s for s,m in by_composite}):
        models=NEW+OLD if scope=="seven_models_same_records" else NEW
        cells={(ds,context) for s,ds,context in data if s==scope}
        expected={(d,c) for d in ("ABBind","AbDesign","BindingGYM","SKEMPI") for c in CONTEXT}
        if cells!=expected or any({(d,c) for d,c,r,z in by_composite[scope,m]}!=expected for m in models):continue
        avg={m:math.fsum(t[3] for t in by_composite[scope,m])/len(expected) for m in models}
        ranks=rankdata([-avg[m] for m in models],method="average")
        for i,m in enumerate(models):
            composite.append(dict(scope=scope,model=m,descriptive_rank=float(ranks[i]),mean_row_z=avg[m],dataset_context_cells=8))
    if composite:table(out/"matched_rank.tsv",composite)
    strict=summary and [r for r in summary if r["scope"]=="seven_models_same_records" and r["model"]==NEW[0]
                         and r["context"]=="full" and r["min_unit_n"]==2 and r["reference_rule"]=="include_explicit_WT"]
    same_input=sorted({(r["dataset"],r["mutant_records"],r["explicit_WT"],r["units_used"]) for r in strict})
    check=dict(historical_score_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),historical_models=list(OLD),
               same_record_ids_in_full_and_local=len(common),matched_seven_full_context=same_input,
               checked_against_scipy=len(unit_table),all_original_42_models_joined=False,
               metrics_sha256={s:hashlib.sha256((out/s).read_bytes()).hexdigest() for s in
                               ("dataset_spearman.tsv","unit_spearman.tsv","matched_rank.tsv") if (out/s).is_file()})
    (out/"comparison_verification.json").write_text(json.dumps(check,indent=2)+"\n")
    print(json.dumps(check))


if __name__=="__main__":
    summarize(Path(sys.argv[1]).resolve())
