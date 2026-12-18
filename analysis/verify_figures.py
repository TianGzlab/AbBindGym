"""Compare PDF text and rendered pixels against the zero-shot or archived artwork references."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
from pypdf import PdfReader
import pypdfium2 as pdfium


def read_image(path):
    with pdfium.PdfDocument(str(path)) as document:
        if len(document) != 1:
            raise ValueError(f"Expected a single page in {path}")
        page = document[0]
        bitmap = page.render(scale=2)
        try:
            return np.array(bitmap.to_pil().convert("RGB"), dtype=np.int16)
        finally:
            bitmap.close()
            page.close()


def read_text(path):
    value = PdfReader(path).pages[0].extract_text()
    return "".join(unicodedata.normalize("NFC", value).split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    parser.add_argument("--artwork", action="store_true", help="compare the five outputs of rebuild_artwork.py")
    args = parser.parse_args()
    report = {}
    names = ("Figure_2", "Figure_S2", "Figure_S3")
    reference = args.data / "zero_shot_reference"
    output = args.rebuilt / "figures"
    if args.artwork:
        names = ("Figure_1", "Figure_S1", "Figure_S6", "Figure_S7", "Figure_S8")
        reference = args.data / "artwork_reference"
        output = args.rebuilt
    for name in names:
        filename = name + ".pdf"
        original = reference / filename
        rebuilt = output / filename
        a, b = read_image(original), read_image(rebuilt)
        same_size = a.shape == b.shape
        same_text = read_text(original) == read_text(rebuilt)
        if not same_size or not same_text:
            raise ValueError(f"Text or page geometry differs for {name}")
        delta = abs(a - b).max(axis=2)
        report[name] = {"text_and_dimensions_match": True, "pixel_exact_at_144_dpi": bool(np.all(delta == 0)),
                        "page_fraction_max_channel_delta_gt_16": float(np.mean(delta > 16)),
                        "reference_sha256": hashlib.sha256(original.read_bytes()).hexdigest()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
