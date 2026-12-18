"""Check the v1 Zenodo archive and its 12 split / processed-table pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def fingerprint(stream):
    result = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="AbBindGym.zip from the original Zenodo version")
    parser.add_argument("--data", type=Path, required=True, help="extracted revision-data folder")
    args = parser.parse_args()
    registry = json.loads((args.data / "registry/public_baseline_and_splits.json").read_text())
    with args.archive.open("rb") as stream:
        if fingerprint(stream) != registry["zenodo"]["archive_sha256"]:
            raise ValueError("Archive differs from the pinned Zenodo version.")
    with zipfile.ZipFile(args.archive) as archive:
        for item in registry["splits"]:
            for path_key, digest_key in (("split_in_zenodo", "split_sha256"), ("csv_in_zenodo", "csv_sha256")):
                with archive.open(item[path_key]) as stream:
                    if fingerprint(stream) != item[digest_key]:
                        raise ValueError(f"Digest differs for {item[path_key]}")
            print(item["split_in_zenodo"], item["n_folds"], "folds,", item["csv_rows"], "CSV rows")
    print(f"Verified {len(registry['splits'])} deposited split/CSV pairs.")


if __name__ == "__main__":
    main()
