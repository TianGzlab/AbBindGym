"""Independent CPU replay of every score from per-site frozen log probabilities."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,hashlib,json,math
import numpy as np
from scipy.stats import spearmanr

AA='ACDEFGHIKLMNPQRSTVWY'
EXPECTED={'AbDesign':658,'ABBind':1072,'SKEMPI':538,'BindingGYM':72836}

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify(input_root,run_root):
    inputs=Path(input_root);run=Path(run_root);summaries={};score_manifests=[]
    source_manifest=json.loads((inputs/'INPUT_MANIFEST.json').read_text())
    for item in source_manifest['files']:assert digest(inputs/item['path'])==item['sha256']
    for mode in ['wt','masked']:
        receipt=json.loads((run/mode/'COMPLETION.json').read_text());assert receipt['total_records']==75104
        caches={}
        for item in receipt['cache_files']:
            p=run/item['path'];assert digest(p)==item['sha256']
            with np.load(p,allow_pickle=False) as z:
                assert str(z['contract_sha256'])==receipt['cache_contract_sha256']
                assert str(z['sequence_sha256'])==item['sequence_sha256']
                assert len(z['positions'])==len(set(z['positions'].tolist()))==item['positions']
                assert z['log_probs'].shape==(len(z['positions']),20) and np.isfinite(z['log_probs']).all()
                assert item['sequence_sha256'] not in caches
                caches[item['sequence_sha256']]={int(position):values.astype(float) for position,values in zip(z['positions'],z['log_probs'])}
        streams=receipt.get('shard_call_receipts',[{'event_path':str(Path(mode)/'formal/MODEL_CALLS.jsonl'),'forward_calls':receipt['forward_calls']}])
        calls=0
        for stream in streams:
            events=[json.loads(x) for x in (run/stream['event_path']).read_text().splitlines()]
            starts=[e for e in events if e['event']=='FORWARD_STARTED'];ends=[e for e in events if e['event']=='FORWARD_COMPLETED']
            assert len(starts)==len(ends)==stream['forward_calls']
            assert {e['call'] for e in starts}=={e['call'] for e in ends}==set(range(1,len(starts)+1))
            calls+=len(starts)
        assert calls==receipt['forward_calls']
        summaries[mode]={}
        for dataset,count in EXPECTED.items():
            wildtypes=json.loads((inputs/'datasets'/dataset/'wildtypes.json').read_text())
            variants=json.loads((inputs/'datasets'/dataset/'variants.json').read_text())
            source={v['variant_id']:v for v in variants};path=run/mode/(dataset+'_scores.csv')
            rows=list(csv.DictReader(path.open()));assert len(rows)==len(source)==count
            assert len({r['variant_id'] for r in rows})==count and set(r['variant_id'] for r in rows)==set(source)
            maxdiff=0.;groups=defaultdict(list)
            for row in rows:
                variant=source[row['variant_id']]
                assert row['unit']==variant['unit'] and float(row['dms_score'])==float(variant['dms_score'])
                assert row['mode']==mode and row['category']==variant.get('category','')
                assert row['antifold_eligible']==str(variant.get('antifold_eligible',''))
                assert row['protocol_id']==receipt['protocol_id']
                assert int(row['mutation_count'])==len(variant['mutations'])
                terms=[]
                for mutation in variant['mutations']:
                    seq=wildtypes[variant['unit']][mutation['chain']];p=mutation['position']
                    assert seq[p-1]==mutation['wt']
                    key=hashlib.sha256(seq.encode()).hexdigest();distribution=caches[key][p]
                    terms.append(distribution[AA.index(mutation['mut'])]-distribution[AA.index(mutation['wt'])])
                expected=math.fsum(terms);observed=float(row['score'])
                assert math.isfinite(observed)
                diff=abs(expected-observed);maxdiff=max(maxdiff,diff);assert diff<=1e-10,(row['variant_id'],diff)
                groups[variant['unit']].append((float(variant['dms_score']),observed,variant.get('category','')))
            unit_metrics=[]
            for unit,values in sorted(groups.items()):
                labels=np.array([x[0] for x in values]);scores=np.array([x[1] for x in values]);n=len(values)
                eligible=n>=3 and len(set(labels))>1 and len(set(scores))>1
                rho=float(spearmanr(labels,scores).statistic) if eligible else None
                unit_metrics.append({'unit':unit,'n':n,'category':values[0][2],'spearman':rho,
                                     'reason':None if eligible else 'N_LT_3_OR_CONSTANT_LABEL_OR_SCORE'})
            primary=[x['spearman'] for x in unit_metrics if x['spearman'] is not None and x['category']=='antibody_antigen']
            all_source=[x['spearman'] for x in unit_metrics if x['spearman'] is not None]
            summaries[mode][dataset]={'records':count,'units':len(groups),'per_unit':unit_metrics,
                'mean_Spearman_all_eligible_source_units':float(np.mean(all_source)) if all_source else None,
                'mean_Spearman_antibody_antigen_units':float(np.mean(primary)) if primary else None,
                'primary_eligible_units':len(primary),'CPU_replay_max_abs_difference':maxdiff}
            score_manifests.append({'mode':mode,'dataset':dataset,'path':str(path.relative_to(run)),
                                    'rows':count,'sha256':digest(path)})
    for dataset in EXPECTED:
        w=list(csv.DictReader((run/'wt'/(dataset+'_scores.csv')).open()));m=list(csv.DictReader((run/'masked'/(dataset+'_scores.csv')).open()))
        assert [(r['variant_id'],r['dms_score']) for r in w]==[(r['variant_id'],r['dms_score']) for r in m]
    result={'status':'PASS_ALL_150208_SCORES_AND_INPUT_IDENTITIES_REPLAYED','scores':150208,
        'records_per_mode':75104,'modes':['wt','masked'],'score_tables':score_manifests,
        'input_and_label_alignment':'PASS','scaler_or_fitting':'NONE','training_started':False,
        'scope':'New T5 supplement, not appended to historical leaderboard. Compare only matched IDs/labels/categories.',
        'protocol_boundary':'WT visible reconstruction control and native masked-span use different decoder targets; not a pure masking ablation.'}
    (run/'METRICS.json').write_text(json.dumps(summaries,indent=2,ensure_ascii=False)+'\n')
    (run/'INDEPENDENT_VERIFICATION.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-root',required=True);p.add_argument('--run-root',required=True);a=p.parse_args()
    print(json.dumps(verify(a.input_root,a.run_root)))
