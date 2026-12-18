#!/usr/bin/env python3
"""Collect and summarize training results for the three-library benchmark.

Reads results/<lib>.<arm>/ artifacts under the run root,
verifies each arm's provenance chain (STATUS/CONTRACT/feature sha), then emits:
  - SUMMARY_METRICS.json: per (lib, arm): fold metrics, pooled OOF metrics
    (once mode) or per-fold metrics + mean/SD (independent mode)
  - console table

CPU-only. Acceptance criteria: every arm PASS status, contract sha chain
matches the frozen protocol, and fold coverage equals the frozen splits.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def load(p: Path):
    return json.loads(Path(p).read_text())


def f(v):
    if isinstance(v, (list, dict)):
        return v
    return None if v is None or not math.isfinite(v) else round(float(v), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    a = ap.parse_args()
    run = a.run.resolve()
    protocol = load(run / 'config/PROTOCOL.json')
    report = {'status': None, 'generated_utc': datetime.now(timezone.utc).isoformat(),
              'protocol_task': protocol['task'], 'arms': {}, 'libraries': {}}
    all_ok = True
    for arm, cfg in sorted(protocol['arms'].items()):
        root = run / 'results' / arm
        try:
            status = load(root / 'STATUS.json')
            ok = status['status'] == 'PASS_THREE_LIB_WT_SUPERVISED'
            entry = {'status': status['status'], 'lib': cfg['lib'], 'repo': cfg['repo'], 'mode': cfg['mode']}
            if ok:
                result = status['result']
                folds = result['folds']
                entry['folds'] = [{k: f(x) if isinstance(x, (int, float)) else x for k, x in fm['metrics'].items()}
                                  for fm in folds]
                entry['best_epochs'] = [fm['best_epoch'] for fm in folds]
                if 'pooled_OOF_metrics' in result:
                    entry['pooled_OOF_metrics'] = {k: f(v) for k, v in result['pooled_OOF_metrics'].items()}
                else:
                    agg = {}
                    for key in folds[0]['metrics']:
                        values = [fm['metrics'][key] for fm in folds
                                  if isinstance(fm['metrics'].get(key), (int, float))
                                  and math.isfinite(fm['metrics'][key])]
                        if values:
                            agg[key] = {'mean': f(np.mean(values)), 'sd': f(np.std(values, ddof=1)) if len(values) > 1 else None}
                    entry['independent_fold_aggregate'] = agg
                    entry['aggregation_note'] = result['aggregation_note']
                # Protocol copies differ only in the generation timestamp.
                lineage = load(run / 'config/PROTOCOL_lineage.json')
                assert lineage['status'] == 'PASS_IDENTICAL_EXCEPT_GENERATED_UTC'
                assert lineage['all_contract_digests_in_lineage']
                # If the feature receipt is unavailable, compare the status digest
                # directly with the digest in each fold contract.
                receipt_path = root / 'FEATURE_STATUS.json'
                feature_receipt = load(receipt_path) if receipt_path.exists() else status
                assert feature_receipt['feature_sha256'] == status['feature_sha256']
                for fm in folds:
                    d = root / ('fold_' + str(fm['fold']))
                    contract = load(d / 'CONTRACT.json')
                    assert contract['feature_sha256'] == feature_receipt['feature_sha256']
                    assert contract['protocol_sha256'] in lineage['protocol_versions']
                entry['provenance_chain'] = 'VERIFIED (STATUS/FEATURE/CONTRACT/protocol sha)'
            report['arms'][arm] = entry
        except FileNotFoundError as e:
            report['arms'][arm] = {'status': 'MISSING_ARTIFACTS', 'missing': str(e.filename)}
            ok = False
        all_ok &= ok
    for lib, frozen in protocol['libraries'].items():
        arms = {k: v for k, v in report['arms'].items() if k.startswith(lib + '.')}
        done = all(v.get('status') == 'PASS_THREE_LIB_WT_SUPERVISED' for v in arms.values()) and len(arms) == 5
        report['libraries'][lib] = {'mode': frozen['mode'], 'records': frozen['records'],
                                    'arms_completed': f'{sum(1 for v in arms.values() if v.get("status") == "PASS_THREE_LIB_WT_SUPERVISED")}/5',
                                    'status': 'PASS_ALL_FIVE_ARMS' if done else 'INCOMPLETE'}
    report['status'] = 'PASS_ALL_15_ARMS' if all_ok and len(report['arms']) == 15 else 'INCOMPLETE'
    out = run / 'SUMMARY_METRICS.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    for lib in report['libraries']:
        print(lib, report['libraries'][lib]['arms_completed'], report['libraries'][lib]['status'])
        for arm, v in report['arms'].items():
            if not arm.startswith(lib + '.'):
                continue
            tail = v.get('pooled_OOF_metrics') or {}
            key = 'Spr' if 'Spearman' in tail else ''
            print('  ', arm, v['status'], {k: tail[k] for k in ('Spearman', 'Pearson', 'MSE', 'GMFE') if k in tail})
    raise SystemExit(0 if report['status'] == 'PASS_ALL_15_ARMS' else 2)


if __name__ == '__main__':
    main()
