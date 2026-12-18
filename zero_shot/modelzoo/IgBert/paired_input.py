"""Strict fixed-pair input checks shared only by the IgBert and IgT5 runners."""
from __future__ import annotations

import ast
from collections import Counter
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import chain
from pathlib import Path
import re


class UnsupportedPair(ValueError):
    """A table that cannot be used by the fixed-pair scorer."""


@dataclass(frozen=True)
class Pair:
    heavy: str
    light: str
    heavy_mut: str
    light_mut: str
    mutant_h: str
    mutant_l: str


def mapping(text, field):
    try:
        tree = ast.parse(text.strip(), mode="eval").body
        obj = ast.literal_eval(tree)
    except (SyntaxError, ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"invalid literal in {field}") from exc
    if (not isinstance(tree, ast.Dict) or not obj or len(obj) != len(tree.keys)
            or not all(isinstance(k, str) and k.strip() == k and k
                       and isinstance(v, str) for k, v in obj.items())):
        raise ValueError(f"{field} must be a nonempty string dictionary with unique keys")
    return obj


def substitutions(sequence, text, offset=1):
    """Return validated zero-based changes. Only explicit WT or empty means reference."""
    if not isinstance(sequence, str) or not re.fullmatch("[ACDEFGHIKLMNPQRSTVWYX]+", sequence):
        raise ValueError("empty or invalid sequence")
    if not isinstance(text, str):
        raise ValueError("missing substitution string")
    if text in ("", "WT"):
        return []
    changes = []
    seen = {}
    for token in text.split(":"):
        match = re.fullmatch(r"([ACDEFGHIKLMNPQRSTVWY])([0-9]+)([ACDEFGHIKLMNPQRSTVWY])", token)
        if not match:
            raise ValueError("invalid substitution")
        wt, position, alt = match.groups()
        index = int(position) - offset
        if not 0 <= index < len(sequence):
            raise ValueError("substitution out of bounds")
        if seen.get(index) == (wt, alt):
            continue  # Some archived SKEMPI rows repeat an identical annotation.
        if wt != sequence[index] or wt == alt or index in seen:
            raise ValueError("WT mismatch, unchanged residue or repeated position")
        seen[index] = (wt, alt)
        changes.append((index, wt, alt))
    return changes


def apply_changes(sequence, text, offset):
    result = list(sequence)
    for index, _, alt in substitutions(sequence, text, offset):
        result[index] = alt
    return "".join(result)


def parse_pair(row, offset=1):
    wt = mapping(row["wildtype_sequence"], "wildtype_sequence")
    mut = mapping(row["mutant"], "mutant")
    if set(wt) != {"H", "L"} or set(mut) != set(wt):
        raise ValueError("require exactly H and L in both fields, including silent chains")
    if "chain_id" in row and row["chain_id"] != "HL":
        raise ValueError("expected chain_id HL")
    changed = {k: apply_changes(wt[k], mut[k], offset) for k in wt}
    if "mutated_sequence" in row and mapping(row["mutated_sequence"], "mutated_sequence") != changed:
        raise ValueError("mutated_sequence disagrees with substitutions")
    if changed == wt and "mutated_sequence" not in row and not any(v == "WT" for v in mut.values()):
        raise ValueError("empty mutations require explicit WT or unchanged mutated_sequence")
    return Pair(wt["H"], wt["L"], mut["H"], mut["L"], changed["H"], changed["L"])


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t" if Path(path).suffix == ".tsv" else ",")
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {"wildtype_sequence", "mutant"} <= set(fields):
            raise ValueError("invalid or missing paired-table headers")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"malformed row {reader.line_num}")
            yield row


def label(row):
    try:
        value = Decimal(row["DMS_score"])
    except (KeyError, InvalidOperation) as exc:
        raise ValueError("missing or invalid reference DMS_score") from exc
    if not value.is_finite():
        raise ValueError("nonfinite reference DMS_score")
    # Original and derived CSVs occasionally differ in the last decimal place.
    return round(value, 9)


def verify_projection(rows, pairs, source):
    """Check chain identity and each retained record against the source, independent of order."""
    raw = iter(read_csv(source))
    first = next(raw, None)
    if first is None:
        raise ValueError("empty source file")
    wt = mapping(first["wildtype_sequence"], "wildtype_sequence")
    slots = []
    for seq in (pairs[0].heavy, pairs[0].light):
        hits = [k for k, v in wt.items() if v == seq]
        if len(hits) != 1:
            raise UnsupportedPair("no unique complete source sequence for an H/L slot")
        slots.append(hits[0])
    h, l = slots
    if h == l or ("H" in wt and h != "H") or ("L" in wt and l != "L"):
        raise UnsupportedPair("ambiguous or conflicting source chain roles")
    expected = Counter()
    for row in chain([first], raw):
        original = mapping(row["wildtype_sequence"], "wildtype_sequence")
        muts = mapping(row["mutant"], "mutant")
        changed = mapping(row.get("mutated_sequence"), "mutated_sequence")
        if original != wt or set(muts) != set(wt) or set(changed) != set(wt):
            raise UnsupportedPair("inconsistent source chain fields")
        if any(muts[k] not in ("", "WT") or changed[k] != wt[k] for k in wt if k not in slots):
            continue  # Never match a record that would lose a substitution outside the pair.
        expected[(muts[h], muts[l], changed[h], changed[l], label(row))] += 1
    observed = Counter((p.heavy_mut, p.light_mut, p.mutant_h, p.mutant_l, label(r))
                       for p, r in zip(pairs, rows))
    missing = sum((observed - expected).values())
    if missing:
        raise UnsupportedPair(f"H/L <- {h}/{l}: {missing}/{len(rows)} derived rows lack a "
                              "complete source match (including omitted mutations)")
    return h, l


def source_for(path, source_dir=None):
    """Resolve an IG_new filename against its dataset, never by PDB substring alone."""
    path = Path(path)
    if source_dir is None:
        if len(path.parents) < 6 or path.parents[2].name != "IG_new":
            raise ValueError("an archived *_HL.csv requires its IG_new tree or --source-dir")
        dataset = path.parents[1].name
        if dataset == "BindingGYM_antibody":
            dataset = "BindingGYM"
        source_dir = path.parents[5] / dataset / "Binding_substitutions_DMS"
    folder = Path(source_dir)
    if not folder.is_dir():
        raise ValueError(f"missing source directory {folder}")
    key = path.stem.removesuffix("_HL")
    dataset = folder.parent.name
    if dataset == "BindingGYM":
        matches = [folder / (key + "_antibody.csv")]
    else:
        matches = [p for p in folder.glob("*.csv") if p.stem.startswith(f"{dataset}_{key}_")]
    if len(matches) != 1 or not matches[0].is_file():
        raise UnsupportedPair("missing or ambiguous source file")
    return matches[0]


def load_pairs(path, offset=1, source_dir=None):
    path = Path(path)
    rows = list(read_csv(path))
    if not rows:
        raise ValueError("empty input")
    archived = path.stem.endswith("_HL") or source_dir is not None
    if not archived and any(any(tag in row.get("POI", "") or tag in path.name
                                for tag in ("4D5_HER2", "6M17", "6M0J", "7URV")) for row in rows):
        raise UnsupportedPair("use the intact IG_new table and original source for this assay")
    if archived and (not path.stem.endswith("_HL") or offset != 1):
        raise ValueError("archive mode requires an *_HL.csv and one-based positions")
    pairs = []
    for line, row in enumerate(rows, 2):
        try:
            pairs.append(parse_pair(row, offset))
        except ValueError as exc:
            raise UnsupportedPair(f"{path.name}:{line}: {exc}") from exc
    if archived:
        if len({(p.heavy, p.light) for p in pairs}) != 1:
            raise UnsupportedPair("multiple WT pairs in one archive table")
        source = source_for(path, source_dir)
        h, l = verify_projection(rows, pairs, source)
        print(f"{path.name}: {len(rows)} verified records, H/L <- {h}/{l}", flush=True)
        if ((source.parent.parent.name == "BindingGYM" and (h, l) != ("H", "L"))
                or any(tag in path.name for tag in ("6M17", "6M0J", "7URV"))):
            raise UnsupportedPair("archive slots are a partner-chain proxy, not a native H/L pair")
    return rows, pairs


def parse_cli(model):
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=f"{model}: one fixed H/L input condition")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--source-dir", help="Original dataset Binding_substitutions_DMS directory")
    parser.add_argument("--focus", default="paired", choices=["paired"],
                        help="Fixed pair only. Numeric Full/Local modes are unsupported.")
    parser.add_argument("--offset", type=int, default=1)
    parser.add_argument("--check-only", action="store_true", help="Check input without model imports")
    parser.add_argument("--model-path", default=f"Exscientia/{model}")
    parser.add_argument("--output-dir")
    parser.add_argument("--cache-dir", default="./logits_cache")
    parser.add_argument("--device")
    parser.add_argument("--fp16-infer", action="store_true")
    if model == "IgBert":
        parser.add_argument("--mode", choices=["wt", "masked"], default="wt")
    args = parser.parse_args()
    if not args.check_only and not args.output_dir:
        parser.error("--output-dir is required for scoring")
    try:
        rows, pairs = load_pairs(args.input_csv, args.offset, args.source_dir)
    except UnsupportedPair as exc:
        print(f"EXCLUDED {args.input_csv}: {exc}", file=sys.stderr)
        raise SystemExit(3)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    if args.check_only:
        print(f"OK {args.input_csv}: {len(rows)} rows, fixed H/L")
        raise SystemExit(0)
    return args, rows, pairs


def score_table(args, rows, pairs, column, mode, factory, scorer):
    """Do not create a result until the complete validated table has finite scores."""
    import math
    from dms_utils import build_cache_dir, build_output_path

    if len(rows) != len(pairs) or not rows:
        raise ValueError("empty or unaligned scoring table")
    if any(k.endswith("_score") and k != "DMS_score" for k in rows[0]):
        raise ValueError("unexpected prediction column in input")
    cache = build_cache_dir(args.cache_dir, args.model_path, fp16=args.fp16_infer, focus=None)
    target = Path(build_output_path(args.output_dir, args.input_csv, args.model_path,
                                    mode=mode, fp16=args.fp16_infer, focus=None))
    if target.exists():
        raise FileExistsError(f"use a fresh output directory: {target}")
    engine = factory(args.model_path, cache, device=args.device, use_fp16_infer=args.fp16_infer)
    for line, (row, pair) in enumerate(zip(rows, pairs), 2):
        value = float(scorer(engine, pair))
        if not math.isfinite(value):
            raise ValueError(f"nonfinite score on line {line}")
        row[column] = value
        row["ig_input_condition"] = "paired_hl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {target}")
