"""CPU-only regression checks for training input integrity, with synthetic data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from supervised.common.benchmark_inputs import PUBLIC_PAIRS, prepare_inputs, validate_folds


class FixedInputsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv = Path(tmp.name) / "sample.csv"
        self.split = Path(tmp.name) / "sample.json"
        self.csv.write_text("HC,LC,Antigen,Affinity_Kd_nM\nH,L,A,1\nH,L,A,10\nJ,,A,1\nK,L,B,2\n")
        self.parts = {"train_idx": [0, 1], "valid_idx": [2], "test_idx": [3]}
        self.payload = {"meta": {"size": 4}, "folds": [self.parts]}
        self.split.write_text(json.dumps(self.payload))
        self.pin()

    def pin(self):
        pair = (hashlib.sha256(self.split.read_bytes()).hexdigest(),
                hashlib.sha256(self.csv.read_bytes()).hexdigest(), "pkd")
        ctx = patch.dict(PUBLIC_PAIRS, {self.split.name: pair})
        ctx.start()
        self.addCleanup(ctx.stop)

    def run_pair(self):
        return prepare_inputs(self.csv, "pkd", self.split, 1)

    def test_replicate_measurements_survive_in_order(self):
        data = self.run_pair()
        self.assertTrue(data.archived)
        self.assertEqual(data.dataset.affinity[:2].tolist(), [9., 8.])
        self.assertEqual(data.dataset.Antibody.tolist(), ["H|L", "H|L", "J|", "K|L"])
        self.assertEqual(data.folds, [self.parts])

    def test_unpaired_input_keeps_legacy_preprocessing(self):
        data = prepare_inputs(self.csv)
        self.assertFalse(data.archived)
        self.assertIsNone(data.folds)
        self.assertEqual(len(data.dataset), 3)

    def test_custom_fingerprinted_split_round_trip(self):
        fp = prepare_inputs(self.csv).fingerprint
        path = self.split.with_name("custom.json")
        self.parts["train_idx"] = [0]
        self.parts["valid_idx"] = [1]
        self.parts["test_idx"] = [2]
        self.payload["meta"] = {"size": 3, "fingerprint": fp}
        path.write_text(json.dumps(self.payload))
        self.assertEqual(prepare_inputs(self.csv, "pkd", path, 1).folds, [self.parts])
        self.csv.write_text(self.csv.read_text().replace("J,,A,1", "J,,A,3"))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            prepare_inputs(self.csv, "pkd", path, 1)

    def test_reordered_csv_rejected(self):
        rows = self.csv.read_text().splitlines(keepends=True)
        rows[1], rows[2] = rows[2], rows[1]
        self.csv.write_text("".join(rows))
        with self.assertRaisesRegex(ValueError, "CSV checksum"):
            self.run_pair()

    def test_changed_split_rejected(self):
        self.split.write_text(self.split.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "split checksum"):
            self.run_pair()

    def test_wrong_fold_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "folds"):
            prepare_inputs(self.csv, "pkd", self.split, 2)

    def test_wrong_target_rejected(self):
        with self.assertRaisesRegex(ValueError, "target"):
            prepare_inputs(self.csv, "ddg", self.split, 1)

    def test_missing_antigen_not_silently_deleted(self):
        self.csv.write_text(self.csv.read_text().replace("J,,A,1", "J,,,1"))
        self.pin()
        with self.assertRaisesRegex(ValueError, "missing antigen=1"):
            self.run_pair()

    def test_missing_both_chains_rejected(self):
        self.csv.write_text(self.csv.read_text().replace("J,,A,1", ",,A,1"))
        self.pin()
        with self.assertRaisesRegex(ValueError, "both antibody chains absent=1"):
            self.run_pair()

    def test_missing_target_rejected(self):
        self.csv.write_text(self.csv.read_text().replace("J,,A,1", "J,,A,"))
        self.pin()
        with self.assertRaisesRegex(ValueError, "nonfinite target=1"):
            self.run_pair()

    def bindinggym_pair(self):
        self.split = self.split.with_name("BindingGYM_random_k5_seed314.json")
        self.payload["meta"]["dataset"] = "DMS fixture"
        self.split.write_text(json.dumps(self.payload))
        self.csv.write_text("HC,LC,Antigen,DMS_score,entry_id\nH,L,,0,a\n,,A,2,b\nH,L,A,4,c\nH,L,A,-1,d\n")
        self.pin()

    def test_bindinggym_preserves_empty_fields_and_repeated_rows(self):
        self.bindinggym_pair()
        # Renaming the matched files must not change their interpretation.
        self.split = self.split.rename(self.split.with_name("renamed.json"))
        with self.assertLogs("supervised.common.benchmark_inputs", level="WARNING"):
            data = self.run_pair()
        self.assertTrue(data.archived and data.use_dms)
        self.assertFalse(data.kd_metrics)
        self.assertEqual(data.folds, [self.parts])
        self.assertEqual(data.dataset.entry_id.tolist(), list("abcd"))
        self.assertEqual(data.dataset.affinity.tolist(), [0, 2, 4, -1])
        self.assertEqual(data.dataset.Antigen.tolist(), ["", "A", "A", "A"])
        self.assertEqual(data.dataset.Antibody.tolist(), ["H|L", "|", "H|L", "H|L"])

    def test_bindinggym_rejects_no_input_on_either_side(self):
        self.bindinggym_pair()
        self.csv.write_text(self.csv.read_text().replace("H,L,,0,a", ",,,0,a"))
        self.pin()
        with self.assertRaisesRegex(ValueError, "inputs incomplete"):
            self.run_pair()

    def test_bindinggym_rejects_nonfinite_label(self):
        self.bindinggym_pair()
        self.csv.write_text(self.csv.read_text().replace(",,A,2,b", ",,A,inf,b"))
        self.pin()
        with self.assertRaisesRegex(ValueError, "nonfinite target=1"):
            self.run_pair()

    def test_bindinggym_filename_alone_does_not_relax_checks(self):
        self.csv = self.csv.rename(self.csv.with_name("BindingGYM.csv"))
        self.csv.write_text(self.csv.read_text().replace("J,,A,1", "J,,,1"))
        self.pin()
        with self.assertRaisesRegex(ValueError, "missing antigen=1"):
            self.run_pair()

    def test_bindinggym_does_not_accept_an_edited_table(self):
        self.bindinggym_pair()
        self.csv.write_text(self.csv.read_text().replace("H,L,A,4,c", "H,L,A,5,c"))
        with self.assertRaisesRegex(ValueError, "CSV checksum"):
            self.run_pair()

    def test_size_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "meta.size"):
            validate_folds(self.payload, 5, "", 1, True)

    def test_index_errors_rejected(self):
        for bad in ([0, 0], [0, 2], [], [1], [0, -1], [0, 4], [0, 1.0], [0, True]):
            with self.subTest(indices=bad), self.assertRaises(ValueError):
                self.parts["train_idx"] = bad
                validate_folds(self.payload, 4, "", 1, True)

    def test_malformed_split_cannot_fall_back_to_new_folds(self):
        path = self.split.with_name("broken.json")
        for value in (None, [], {}, {"meta": {"size": 3}, "folds": [None]}):
            path.write_text(json.dumps(value))
            with self.subTest(payload=value), self.assertRaises(ValueError):
                prepare_inputs(self.csv, "pkd", path, 1)

    def test_repeated_holdout_is_valid(self):
        self.payload["folds"].append(self.parts.copy())
        self.assertEqual(len(validate_folds(self.payload, 4, "", 2, True)), 2)


if __name__ == "__main__":
    unittest.main()
