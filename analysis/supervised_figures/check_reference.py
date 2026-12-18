"""Validate recalculated summaries against the companion package by identity."""
from pathlib import Path

import numpy as np
import pandas as pd


def compare(actual, expected, keys, *, label, atol=1e-12):
    """Require the same unique keys, fields, text and finite numeric values."""
    def index(frame):
        if frame.empty or not frame.columns.is_unique or frame.isna().any().any():
            raise ValueError(f"{label}: incomplete table or duplicate columns")
        return frame.set_index(keys, verify_integrity=True).sort_index()

    left, right = index(actual), index(expected)
    pd.testing.assert_index_equal(left.index, right.index, obj=f"{label} keys")
    pd.testing.assert_index_equal(left.columns, right.columns, obj=f"{label} fields")
    for column in right.columns:
        x, y = left[column], right[column]
        if pd.api.types.is_numeric_dtype(y):
            if not pd.api.types.is_numeric_dtype(x) or not np.isfinite(y).all() or not np.isfinite(x).all():
                raise ValueError(f"{label}: invalid numeric field {column}")
            np.testing.assert_allclose(x, y, atol=atol, rtol=0, equal_nan=False,
                                       err_msg=f"{label}: {column}")
        else:
            pd.testing.assert_series_equal(x, y, check_dtype=False, obj=f"{label}: {column}")


def verify(inputs, name, actual, keys, *, atol=1e-12):
    panel = name.split("_", 1)[0]
    if name == "Structural_input_scores.tsv":
        panel = "3c"
    if panel.startswith("S4"):
        folder = "02_Supplementary_Figures/Figure_S4"
    else:
        folder = f"01_Main_Figures/Figure_{panel[0]}"
    table = inputs.parent / "reference" / folder / "data" / panel / name
    expected = pd.read_csv(table, sep="\t", keep_default_na=False)
    compare(actual, expected, keys, label=name, atol=atol)


def check_output(inputs, dest):
    """Do not write derived products into the companion package."""
    root = Path(inputs).resolve().parent
    output = Path(dest).resolve()
    if output == root or root in output.parents:
        raise ValueError("Choose an output directory outside the input package")

