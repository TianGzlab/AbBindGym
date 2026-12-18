"""Offline regression tests. No model, network, training or historical predictions."""
import csv
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

ZOO = Path(__file__).resolve().parents[1] / "zero_shot" / "modelzoo"
MODELS = ("IgBert", "IgT5")
sys.path.insert(0, str(ZOO / "IgBert"))
import paired_input as pair


def runner(model):
    path = ZOO / model / "compute_fitness_multi_pdb.py"
    spec = importlib.util.spec_from_file_location("test_" + model, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def example(**changes):
    return dict({"wildtype_sequence": "{'H':'AC','L':'DE'}",
                 "mutant": "{'H':'A1C','L':'E2D'}",
                 "mutated_sequence": "{'H':'CC','L':'DD'}",
                 "DMS_score": "1.0", "chain_id": "HL"}, **changes)


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Tensor(np.ndarray):
    def float(self):
        return self


class Stub:
    unk_token_id = -1

    def __init__(self, *args, **kwargs):
        self.tokenizer = self
        self.calls = []

    def convert_tokens_to_ids(self, letter):
        return "ACDE".index(letter)

    def get_log_probs(self, h, l, mode=None):
        self.calls.append((h, l, mode))
        if mode:
            return (np.arange(1, 6)[:, None] * np.arange(4)[None, :]).view(Tensor)
        return np.array([[ord(x)] for x in h + l], dtype=float).view(Tensor)


class PairTests(unittest.TestCase):
    def test_bad_fields(self):
        for row in [
            example(wildtype_sequence="{'H':'AC'}"),
            example(wildtype_sequence="{'H':'AC','H':'AC','L':'DE'}"),
            example(wildtype_sequence="{'H':'','L':'DE'}"),
            example(wildtype_sequence="{'B':'AC','E':'DE'}"),
            example(mutant="{'H':'A1C'}"), example(mutant="{}"),
            example(mutant="{'H':'A1C','L':'E2D','A':'T1C'}"),
            example(mutant="{'H':'','L':''}"),
            example(mutant="dict(H='A1C',L='E2D')"),
            example(chain_id="AB"), example(mutated_sequence="{'H':'AC','L':'DE'}"),
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                pair.parse_pair(row)

    def test_substitutions(self):
        for bad in ("A0C", "A3C", "D1C", "A1C:A1D", "A1A", "A1C:bad", ":", "nan", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pair.substitutions("AC", bad)
        self.assertEqual(pair.substitutions("AC", "A1C:A1C"), [(0, "A", "C")])

    def test_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "original.csv"
            row = example()
            original = example(wildtype_sequence="{'A':'DE','B':'AC','C':'FG'}",
                               mutant="{'A':'E2D','B':'A1C','C':''}",
                               mutated_sequence="{'A':'DD','B':'CC','C':'FG'}", chain_id="ABC")
            save(source, [original])
            p = pair.parse_pair(row)
            self.assertEqual(pair.verify_projection([row], [p], source), ("B", "A"))
            with self.assertRaises(pair.UnsupportedPair):
                pair.verify_projection([row, row], [p, p], source)
            for change in [dict(mutant="{'A':'E2D','B':'A1C','C':'F1G'}"),
                           dict(wildtype_sequence="{'A':'DE','B':'AC','C':'AC'}"),
                           dict(DMS_score="2")]:
                save(source, [{**original, **change}])
                with self.assertRaises(pair.UnsupportedPair):
                    pair.verify_projection([row], [p], source)

    def test_both_clis(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.csv"
            for model in MODELS:
                mod = runner(model)
                cmd = [model, "--input-csv", str(path), "--output-dir", tmp]
                for focus in ("0", "1", "2"):
                    with patch.object(sys, "argv", cmd+["--focus", focus]), \
                            patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as exc:
                        mod.main()
                    self.assertEqual(exc.exception.code, 2)
                save(path, [example(), example(wildtype_sequence="{'H':'AC'}")])
                with patch.object(sys, "argv", cmd), patch.object(mod, model+"Engine") as engine, \
                        patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as exc:
                    mod.main()
                self.assertEqual(exc.exception.code, 3)
                engine.assert_not_called()
                self.assertFalse(list(Path(tmp).glob("*paired_hl.csv")))
            wt = example(mutant="{'H':'','L':''}", mutated_sequence="{'H':'AC','L':'DE'}")
            save(path, [wt, example()])
            for model, mode in [("IgBert", "wt"), ("IgBert", "masked"), ("IgT5", "wt")]:
                mod = runner(model)
                cmd = [model, "--input-csv", str(path), "--output-dir", tmp, "--focus", "paired"]
                if model == "IgBert":
                    cmd += ["--mode", mode]
                stub = Stub()
                with patch.object(mod, model+"Engine", return_value=stub), patch.object(sys, "argv", cmd):
                    mod.main()
                output, = Path(tmp).glob(f"*{model}__*__{mode}__fp32__paired_hl.csv")
                data = list(pair.read_csv(output))
                col = f"igbert_{mode}_score" if model == "IgBert" else "igt5_score"
                self.assertEqual([float(r[col]) for r in data], [0., -4. if model == "IgBert" else -1.25])
                self.assertEqual(data[1]["ig_input_condition"], "paired_hl")
                self.assertEqual(stub.calls[-1], ("AC","DE", mode) if model == "IgBert" else ("CC","DD", None))
            self.assertFalse(list(Path(tmp).glob("*focus*")))

    def test_no_result_on_engine_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.csv"
            save(path, [example()])
            for model in MODELS:
                mod = runner(model)
                with patch.object(sys, "argv", [model, "--input-csv", str(path), "--output-dir", tmp]), \
                        patch.object(mod, model+"Engine", return_value=Stub()), \
                        patch.object(mod, "score_mutation_delta_logprob" if model == "IgBert"
                                     else "score_mutations", return_value=float("nan")), \
                        self.assertRaisesRegex(ValueError, "nonfinite"):
                    mod.main()
            self.assertEqual(list(Path(tmp).glob("*.csv")), [path])

    def test_launchers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = "Binding_substitutions_DMS"
            save(root / "BindingGYM" / sub / "toy_antibody.csv", [example()])
            derived = root / "derived_antibody_references/IG_dataset/IG_new/BindingGYM_antibody" / sub
            save(derived / "toy_HL.csv", [example()])
            save(derived / "bad_HL.csv", [example(mutant="{}")])
            env = dict(os.environ, DATA_ROOT=tmp, PYTHON_BIN=sys.executable,
                       REPO_ROOT=str(ZOO.parents[1]), OUTPUT_ROOT=str(root/"out"), CACHE_ROOT=str(root/"cache"))
            for model in MODELS:
                cmd = ["bash", str(ZOO/model/f"run_{model}_fitness.sh"), "--check-only"]
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("1 successful invocations, 1 excluded tables", proc.stderr)
                self.assertIn("toy_HL.csv", proc.stdout)
                self.assertNotIn("toy_antibody.csv", proc.stdout)
                self.assertFalse((root/"out").exists())
                self.assertFalse((root/"cache").exists())
                for focus in ("0", "1"):
                    proc = subprocess.run(cmd, env=dict(env, FOCUS=focus), capture_output=True)
                    self.assertEqual(proc.returncode, 2)

    def test_device_and_output_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = (root / "derived_antibody_references/IG_dataset/IG_new"
                      / "ABBind/Binding_substitutions_DMS")
            save(folder / "toy_HL.csv", [example()])
            probe = root / "probe.sh"
            probe.write_text(
                '#!/bin/sh\n'
                'while [ "$#" -gt 0 ]; do\n'
                '  if [ "$1" = --output-dir ]; then\n'
                '    echo "$CUDA_VISIBLE_DEVICES|$2"\n'
                '    exit 0\n'
                '  fi\n'
                '  shift\n'
                'done\n'
                'exit 1\n'
            )
            probe.chmod(0o700)
            env = dict(PATH=os.environ["PATH"], DATA_ROOT=tmp, PYTHON_BIN=str(probe),
                       REPO_ROOT=str(ZOO.parents[1]), OUTPUT_ROOT=str(root / "out"),
                       CACHE_ROOT=str(root / "cache"))
            cases = [({}, "0"), ({"CUDA_VISIBLE_DEVICES": "2,3"}, "2,3"),
                     ({"CUDA_VISIBLE_DEVICES": "2,3", "RUN_GPU": "1"}, "1")]
            for model in MODELS:
                cmd = ["bash", str(ZOO / model / f"run_{model}_fitness.sh")]
                for overrides, expected in cases:
                    with self.subTest(model=model, overrides=overrides):
                        proc = subprocess.run(cmd, env={**env, **overrides},
                                              capture_output=True, text=True)
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        paths = [f"{expected}|{root}/out/{model}{suffix}/ABBind"
                                 for suffix in ("", "_unpaired")]
                        self.assertCountEqual(proc.stdout.splitlines(),
                                              paths * (2 if model == "IgBert" else 1))

    @unittest.skipUnless(os.environ.get("ABGYM_ZENODO_ZIP"), "optional original archive not provided")
    def test_zenodo(self):
        # No extracted records, no weights. Exercise both CLI preflights.
        with ZipFile(os.environ["ABGYM_ZENODO_ZIP"]) as z:
            def read_csv(path):
                with io.TextIOWrapper(z.open(str(path)), encoding="utf-8-sig") as stream:
                    yield from csv.DictReader(stream)
            for key, status, message in [
                ("ACE2_SARS2-RBD_enrich_6M17", 3, "1217 verified records, H/L <- B/E"),
                ("4D5_HER2_fitness_1N8Z", 3, "397/398"),
                ("5A12_Ang2_fitness_4ZFG", 0, "110 verified records, H/L <- H/L"),
            ]:
                source = Path("AbBindGym/zero_shot/BindingGYM/Binding_substitutions_DMS") / (key+"_antibody.csv")
                path = next(n for n in z.namelist() if "/IG_new/" in n and n.endswith("/"+key+"_HL.csv"))
                for model in MODELS:
                    mod = runner(model)
                    log = io.StringIO()
                    with patch.object(pair, "read_csv", read_csv), \
                            patch.object(pair, "source_for", return_value=source), \
                            patch.object(sys, "argv", [model, "--input-csv", path, "--check-only"]), \
                            patch("sys.stderr", log), patch("sys.stdout", log), \
                            self.assertRaises(SystemExit) as exc:
                        mod.main()
                    self.assertEqual(exc.exception.code, status, log.getvalue())
                    self.assertIn(message, log.getvalue())
                    if "6M17" in key:
                        self.assertIn("partner-chain proxy", log.getvalue())


if __name__ == "__main__":
    unittest.main()
