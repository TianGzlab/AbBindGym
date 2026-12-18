"""Select one AbCoV endpoint consistently before the shared -log10 transform."""
from __future__ import annotations

import numpy as np
import pandas as pd

IGG_MW = 150_000  # g/mol
IC50_COLUMNS = ("IC50 [ug/mL]", "IC50 [µg/mL]", "IC50 [μg/mL]")
KD_NM = ("Affinity_Kd_nM", "Affinity_Kd [nM]", "Affinity_Kd[nM]", "Kd_nM", "Kd (nM)", "Kd")
PAIR_PROFILES = {
    "Rawat2022_AbCoV_with_clusters_ic50pkd_seqcluster_k5_seed314.json": "ic50pkd",
    "Rawat2022_AbCoV_with_clusters_pkd_seqcluster_k5_seed314.json": "pkd",
}


def ic50_molar(values):
    # 1 microgram/mL = 1e-3 g/L. This is an equivalent, not a K_D measurement.
    return pd.to_numeric(values, errors="coerce") * 1e-3 / IGG_MW


def ic50_column(df):
    names = [col for col in IC50_COLUMNS if col in df]
    if len(names) != 1:
        raise ValueError("Expected one raw IC50 [ug/mL] column for the IC50 profile")
    return names[0]


def resolve_profile(df, meta=None, pair=None):
    """pair is the content-verified registry key, never the supplied filename."""
    evidence = []
    if pair in PAIR_PROFILES:
        evidence.append(PAIR_PROFILES[pair])
    if meta and "target_profile" in meta:
        evidence.append(str(meta["target_profile"]).strip().lower())
    for col in ("Target_Profile", "Target_Source"):
        if col in df:
            evidence.extend(df[col].astype(str).str.strip().str.lower().unique())
    aliases = {"ic50_derived": "ic50pkd", "direct_kd": "pkd", "directkd": "pkd"}
    profiles = {aliases.get(item, item) for item in evidence}
    has_ic50 = any(col in df for col in IC50_COLUMNS)
    if not has_ic50 and not profiles.intersection({"ic50pkd", "pkd"}):
        # Generic metadata columns can describe unrelated datasets.
        return None
    if profiles:
        if len(profiles) != 1 or not profiles <= {"ic50pkd", "pkd"}:
            raise ValueError("Inconsistent or unknown AbCoV target profile in CSV, split or public pair")
        return profiles.pop()
    # These authenticated v1 files have an entirely empty IC50 placeholder.
    # Leave their KD columns to the ordinary loader. Custom or conflicting
    # inputs and both AbCoV endpoints retain the existing validation rules.
    if pair in {
        "Engelhart2024_AlphaSeq_random_k5_seed314.json",
        "AlphaSeq_downsample1k_random_k5_seed314.json",
        "HER2_random_k5_seed314.json",
        "SKEMPI_seqcluster_k5_seed314.json",
        "Dunbar2014_SabDab_seqcluster_k5_seed314.json",
    } and has_ic50 and all(df[c].isna().all() for c in IC50_COLUMNS if c in df):
        return None
    if has_ic50:
        if any(col in df for col in (*KD_NM, "KD(M)", "pKd", "Direct_Affinity_Kd_nM")):
            raise ValueError("Ambiguous IC50 and KD columns. Specify Target_Profile (ic50pkd or pkd).")
        return "ic50pkd"
    return None


def direct_kd_nm(df):
    # The preparation script writes the active value to Affinity_Kd_nM.
    for col in KD_NM:
        if col in df:
            return pd.to_numeric(df[col], errors="coerce")
    if "KD(M)" in df:
        return pd.to_numeric(df["KD(M)"], errors="coerce") * 1e9
    return pd.Series(np.nan, index=df.index, dtype=float)


def profile_molar(df, profile):
    """Recompute IC50 from raw mass even if an older derived column exists."""
    if profile == "ic50pkd":
        values = ic50_molar(df[ic50_column(df)])
        kind = "surrogate_ic50"
    elif profile == "pkd":
        values = direct_kd_nm(df) * 1e-9
        kind = "molar_direct"
        if "Direct_Affinity_Kd_nM" in df:
            direct = pd.to_numeric(df["Direct_Affinity_Kd_nM"], errors="coerce") * 1e-9
            if not np.allclose(values, direct, atol=0, rtol=1e-7):
                raise ValueError("Direct KD and active KD columns disagree")
    else:
        raise ValueError("Unknown AbCoV target profile")
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError(f"Missing or invalid {profile} measurements. Use the matched quantitative CSV.")
    return values, kind
