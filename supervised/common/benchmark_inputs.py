"""Read supervised CSVs and check external fold indices before loading a model."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .abcov_targets import profile_molar, resolve_profile
    from .public_pairs import PUBLIC_PAIRS
else:  # train.py invoked by filename
    from abcov_targets import profile_molar, resolve_profile
    from public_pairs import PUBLIC_PAIRS

logger = logging.getLogger(__name__)
_BINDINGGYM_PAIR = "BindingGYM_random_k5_seed314.json"


@dataclass
class PreparedInputs:
    dataset: pd.DataFrame
    folds: list | None
    fingerprint: str
    archived: bool
    use_dms: bool
    kd_metrics: bool
    is_abcov: bool
    use_group_default: bool


def _dataset_fingerprint(df: pd.DataFrame) -> str:
    """Hash the row order and core fields used by external split indices."""
    columns = [col for col in ("HC", "LC", "Antigen", "Antibody", "affinity") if col in df.columns]
    stable = df.loc[:, columns].fillna("<NA>").astype(str).reset_index(drop=True)
    payload = stable.to_csv(index=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def kd_to_label(kd: float, target: str):
    if target != 'pkd':
        raise ValueError(f"Unsupported KD conversion target '{target}'.")
    return -np.log10(kd)


def label_to_kd(label: np.ndarray, target: str):
    if target != 'pkd':
        raise ValueError(f"Unsupported KD conversion target '{target}'.")
    return 10 ** (-label)


def kd_fold_metrics(true, pred):
    """Use pKD differences directly to avoid clipping small molar concentrations."""
    delta = np.abs(np.asarray(true, dtype=float) - np.asarray(pred, dtype=float))
    if not np.isfinite(delta).all():
        raise FloatingPointError("KD metrics require finite pKD values")
    with np.errstate(over="ignore"):
        gmfe = np.power(10.0, delta.mean())
    return {
        "GMFE": float(gmfe) if np.isfinite(gmfe) else np.nan,
        "P2_within": float(np.mean(delta <= np.log10(2.0))),
        "P3_within": float(np.mean(delta <= np.log10(3.0))),
    }


def supervised_readout(df, meta=None, pair=None):
    """Identify assay-specific training labels from the matched pair or source schema."""
    dataset = str((meta or {}).get("dataset", "")).lower()
    design = (pair in {"AbDesign_cluster_k3_seed314.json", "AbDesign_antigen_k5_seed314.json"}
              or dataset == "abdesign" or "affinity_ug_per_ml" in df
              or ("affinity(μg/mL)" in df and "Ag_name" in df and "Target_Profile" not in df))
    abela = (dataset.startswith("abela") or "EC50(ng/ML)" in df
             or "EC50 [ug/mL]" in df or "EC50(ug/mL)" in df)
    if design or abela:
        if design and abela or "Target_Profile" in df or (meta or {}).get("target_profile"):
            raise ValueError("Conflicting ELISA and target profile declarations")
        # The historical ELISA training transform is stored under KD-like column
        # names. Keep it separate from measured KD and from the post hoc +3 shift.
        if "KD(M)" in df:
            molar = pd.to_numeric(df["KD(M)"], errors="coerce")
        elif "Affinity_Kd_nM" in df or "Affinity_Kd [nM]" in df:
            col = "Affinity_Kd_nM" if "Affinity_Kd_nM" in df else "Affinity_Kd [nM]"
            molar = pd.to_numeric(df[col], errors="coerce") * 1e-9
        else:
            cols = (("affinity_ug_per_ml", "affinity(μg/mL)") if design else
                    ("EC50(ng/ML)", "EC50", "EC50 [ug/mL]", "EC50(ug/mL)"))
            col = next((name for name in cols if name in df), None)
            if not col:
                raise ValueError("Missing transformed ELISA training label or source readout")
            molar = pd.to_numeric(df[col], errors="coerce") * 1e-3 / 150_000
        return molar, "abdesign_elisa" if design else "abela_ec50"
    profile = resolve_profile(df, meta, pair)
    if profile:
        return profile_molar(df, profile)
    return None, "unknown"


def _read_pair(data_path, splits_file, target):
    """Only unmodified, paired public files opt into archive row semantics."""
    if not splits_file:
        return pd.read_csv(data_path), None, None
    split_path = Path(splits_file)
    split_bytes = split_path.read_bytes()
    digest = hashlib.sha256(split_bytes).hexdigest()
    # Select by authenticated contents, never by the supplied path or a dataset hint.
    pair = next((k for k, v in PUBLIC_PAIRS.items() if v[0] == digest), None)
    if pair is None:
        if split_path.name in PUBLIC_PAIRS:
            raise ValueError("Public split checksum mismatch. Use the original JSON or "
                             "give a custom split its own filename.")
        return pd.read_csv(data_path), json.loads(split_bytes), None

    _, csv_digest, required_target = PUBLIC_PAIRS[pair]
    if target != required_target:
        raise ValueError(f"Archived split requires --target {required_target}")
    content = Path(data_path).read_bytes()
    if hashlib.sha256(content).hexdigest() != csv_digest:
        raise ValueError("CSV checksum mismatch for public split. Check the dataset, "
                         "row order and file version. Use the original CSV bytes.")
    # Parse the same bytes that were checked, even if the file changes on disk.
    return pd.read_csv(io.BytesIO(content), low_memory=False), json.loads(split_bytes), pair


def validate_folds(payload, size, fingerprint, expected_folds, archived=False):
    if not isinstance(payload, dict) or not isinstance(payload.get("meta"), dict):
        raise ValueError("splits_file must have a metadata object named meta")
    meta = payload["meta"]
    if str(meta.get("size")) != str(size):
        raise ValueError(f"splits meta.size={meta.get('size')} but loaded dataset has {size} rows")
    if meta.get("fingerprint") is not None:
        if str(meta["fingerprint"]) != fingerprint:
            raise ValueError("splits meta.fingerprint does not match the preprocessed dataset")
    elif not archived:
        logger.warning("Unverified custom split without meta.fingerprint. Row order is not authenticated.")
    folds = payload.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("splits_file has no folds")
    if expected_folds is not None and len(folds) != expected_folds:
        raise ValueError(f"Received {len(folds)} folds. Check --folds {expected_folds}.")
    # Repeated holdouts can legitimately reuse test rows across different folds.
    for number, fold in enumerate(folds, 1):
        if not isinstance(fold, dict):
            raise ValueError(f"Fold {number}: expected an object")
        seen = bytearray(size)
        for part in ("train_idx", "valid_idx", "test_idx"):
            indices = fold.get(part)
            if not isinstance(indices, list) or not indices:
                raise ValueError(f"Fold {number}: missing or empty {part}")
            for i in indices:
                if type(i) is not int or not 0 <= i < size:
                    raise ValueError(f"Fold {number}: invalid index in {part}")
                if seen[i]:
                    raise ValueError(f"Fold {number}: repeated or overlapping index in {part}")
                seen[i] = 1
        if 0 in seen:
            raise ValueError(f"Fold {number}: incomplete partition")
    return folds


def prepare_inputs(data_path, target="pkd", splits_file=None, expected_folds=None):
    """Shared training and CPU audit path. Never create or rewrite split files."""
    data_path_effective = str(data_path)
    TARGET = target.lower()
    dataset, payload, pair = _read_pair(data_path, splits_file, TARGET)
    archived = pair is not None
    bindinggym = pair == _BINDINGGYM_PAIR
    KD_METRICS_ENABLED = False
    _affinity_source_kind = 'unknown'

    rename_map = {}
    cols = set(dataset.columns)
    # Antigen sequence column naming
    if 'Antigen' not in cols:
        if 'antigen_sequence' in cols:
            rename_map['antigen_sequence'] = 'Antigen'
        elif 'Ag_seq' in cols:
            rename_map['Ag_seq'] = 'Antigen'
    if 'HC' not in cols and 'Ab_heavy_chain_seq' in cols:
        rename_map['Ab_heavy_chain_seq'] = 'HC'
    if 'LC' not in cols and 'Ab_light_chain_seq' in cols:
        rename_map['Ab_light_chain_seq'] = 'LC'
    if rename_map:
        dataset = dataset.rename(columns=rename_map)

    _dms_numeric = None
    if 'DMS_score' in dataset.columns:
        _dms_numeric = pd.to_numeric(dataset['DMS_score'], errors='coerce')
        dataset['DMS_score'] = _dms_numeric
        _has_valid_dms = _dms_numeric.notna().sum() > 0
    else:
        _has_valid_dms = False

    _path_hint = (archived and "DMS_score" in dataset.columns) or "bindinggym" in data_path_effective.lower()
    _id_hint = False
    if 'dataset_id' in dataset.columns:
        _id_hint = dataset['dataset_id'].astype(str).str.contains('bindinggym', case=False, na=False).any()
    if 'Ab_name' in dataset.columns and not _id_hint:
        _id_hint = dataset['Ab_name'].astype(str).str.contains('bindinggym', case=False, na=False).any()

    _path_lower = str(data_path_effective).lower()
    _ab_name_series = dataset.get('Ab_name', pd.Series(dtype=str)).astype(str)
    _entry_id_series = dataset.get('entry_id', pd.Series(dtype=str)).astype(str)
    _is_abbind = bool(
        ('ab-bind' in _path_lower) or
        ('abbind' in _path_lower) or
        _ab_name_series.str.contains('ABBind|AB-Bind', case=False, na=False).any() or
        _entry_id_series.str.contains('ABBind-', case=False, na=False).any()
    )

    meta = payload.get("meta") if isinstance(payload, dict) else None
    if TARGET == "pkd" and not bindinggym:
        molar, _affinity_source_kind = supervised_readout(dataset, meta, pair)
        if molar is not None:
            dataset["KD(M)"] = molar
    profile = _affinity_source_kind in {"surrogate_ic50", "molar_direct"}
    USING_DMS_AFFINITY = bool(_affinity_source_kind == "unknown" and _has_valid_dms and (_path_hint or _id_hint))
    if bindinggym and not USING_DMS_AFFINITY:
        raise ValueError("Public BindingGYM requires DMS_score labels.")
    if USING_DMS_AFFINITY:
        logger.info("Detected BindingGYM / DMS_score dataset; using DMS_score directly as affinity target.")

    if not archived and _is_abbind and TARGET != 'ddg':
        logger.warning("AB-Bind-like dataset detected with ddG labels present. Use --target ddg to evaluate the native AB-Bind task.")

    if (not USING_DMS_AFFINITY) and TARGET == 'pkd' and 'KD(M)' not in dataset.columns:
        candidate_columns = {
            'Affinity_Kd [nM]': ('molar_direct', lambda x: x * 1e-9),
            'Affinity_Kd[nM]': ('molar_direct', lambda x: x * 1e-9),
            'Affinity_Kd_nM': ('molar_direct', lambda x: x * 1e-9),  # AlphaSeq format (underscore)
            'Kd_nM': ('molar_direct', lambda x: x * 1e-9),
            'Kd (nM)': ('molar_direct', lambda x: x * 1e-9),
        }

        valid_counts = {}
        for col_name, (col_type, _) in candidate_columns.items():
            if col_name in dataset.columns:
                valid_count = pd.to_numeric(dataset[col_name], errors='coerce').notna().sum()
                valid_counts[col_name] = valid_count

        if valid_counts:
            best_col = max(valid_counts, key=valid_counts.get)
            best_count = valid_counts[best_col]

            if best_count > 0:
                col_type, conversion_func = candidate_columns[best_col]
                dataset['KD(M)'] = pd.to_numeric(dataset[best_col], errors='coerce').apply(conversion_func)
                _affinity_source_kind = col_type
                logger.info(f"Converted {best_col} to KD(M) ({best_count} valid values)")
            else:
                logger.warning("No valid affinity data found in any candidate column")
        else:
            logger.warning("No candidate affinity columns found in dataset")

    dataset['KD(M)'] = pd.to_numeric(dataset.get('KD(M)'), errors='coerce')
    if TARGET == 'pkd' and _affinity_source_kind == 'unknown' and 'KD(M)' in dataset.columns:
        _affinity_source_kind = 'molar_direct'

    dataset = dataset.drop(columns=["Affinity"], errors="ignore")
    dataset = dataset.reset_index(drop=True)

    if USING_DMS_AFFINITY:
        dataset['affinity'] = dataset['DMS_score']
        KD_METRICS_ENABLED = False
    elif TARGET == 'ddg':
        ddg_col = None
        for cand in ['ddG', 'ddG(kcal/mol)', 'ddg', 'DDG', 'DeltaDeltaG']:
            if cand in dataset.columns:
                ddg_col = cand
                break
        if ddg_col is None:
            raise ValueError("--target ddg was requested, but no ddG column was found in the dataset.")
        dataset['affinity'] = pd.to_numeric(dataset[ddg_col], errors='coerce')
        KD_METRICS_ENABLED = False
    else:
        dataset['affinity'] = dataset['KD(M)'].apply(lambda x: kd_to_label(x, TARGET))
        KD_METRICS_ENABLED = (_affinity_source_kind == 'molar_direct')

    _is_skempi = bool(('skempi' in _path_lower) or _ab_name_series.str.contains('SKEMPI', case=False, na=False).any())
    _is_abcov = bool(profile or ('abcov' in _path_lower) or _ab_name_series.str.contains('AbCoV', case=False, na=False).any())
    _is_skempi = _is_skempi or _is_abcov
    if archived:
        # All public JSON indices refer to CSV rows, not unique chain triples.
        # Preserve separately measured records even if their three fields match.
        no_ag = dataset["Antigen"].isna()
        no_ab = dataset["HC"].isna() & dataset["LC"].isna()
        missing_ag = int(no_ag.sum())
        missing_ab = int(no_ab.sum())
        bad_labels = int((~np.isfinite(dataset["affinity"])).sum())
        if bad_labels or (no_ag & no_ab).any() or (not bindinggym and (missing_ag or missing_ab)):
            raise ValueError(
                f"Archived inputs incomplete: missing antigen={missing_ag}, "
                f"both antibody chains absent={missing_ab}, nonfinite target={bad_labels}. "
                "No records removed or imputed. Resolve input handling before training."
            )
        if bindinggym:
            # Same empty-field convention as base_runner.SequenceDataset. Do not
            # tokenize a pandas missing value as the literal string "nan".
            fields = ["HC", "LC", "Antigen"]
            dataset[fields] = dataset[fields].fillna("")
            logger.warning("BindingGYM: retaining archived row order and empty fields "
                           "(antigen absent=%d, both antibody chains absent=%d).",
                           missing_ag, missing_ab)
    else:
        # Local saved splits may refer to the legacy *preprocessed* row order.
        dataset = dataset.dropna(subset=["Antigen", "affinity"]).copy()
        if not _is_skempi:
            dataset = dataset.drop_duplicates(subset=["HC", "LC", "Antigen"], keep="first").copy()
    dataset["Antibody"] = dataset["HC"].fillna("") + "|" + dataset["LC"].fillna("")
    dataset = dataset.reset_index(drop=True)
    fingerprint = _dataset_fingerprint(dataset)
    folds = None
    if splits_file:
        folds = validate_folds(payload, len(dataset), fingerprint, expected_folds, archived)
    return PreparedInputs(dataset, folds, fingerprint, archived, USING_DMS_AFFINITY,
                          KD_METRICS_ENABLED, _is_abcov, _is_skempi)


def main():
    parser = argparse.ArgumentParser(description="Check fixed supervised input pairs without training.")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--splits-file", required=True)
    parser.add_argument("--target", choices=["pkd", "ddg"], default="pkd")
    parser.add_argument("--folds", type=int, required=True)
    args = parser.parse_args()
    try:
        obj = prepare_inputs(args.data_path, args.target, args.splits_file, args.folds)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({"rows": len(obj.dataset), "archive_pair_verified": obj.archived,
                      "folds": [[len(f[p]) for p in ("train_idx", "valid_idx", "test_idx")]
                                for f in obj.folds]}))


if __name__ == "__main__":
    main()
