"""Reapply the manuscript's mL capitalization to the original S8 vector layout."""

import argparse
import hashlib
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s1", type=Path, help="Figure S1 PDF with the shared Arial subset")
    parser.add_argument("output", type=Path, help="New output PDF")
    args = parser.parse_args()
    layout = Path(__file__).resolve().parents[1] / "working_source/original_layout.pdf"
    if hashlib.sha256(layout.read_bytes()).hexdigest() != "41fc76f0be9e57a713c3e37c38ec06d9d425cca6d808d016615f75c2bc23a973":
        parser.error("Expected the original S8 layout.")

    writer = PdfWriter(clone_from=layout)
    page = writer.pages[0]
    stream = page.get_contents().get_data()
    before = rb'(l\))Tj'
    after = rb'/ArialUnit 1 Tf (L)Tj /TT1 1 Tf (\))Tj'
    if stream.count(before) != 1:
        parser.error("Expected one lowercase unit suffix.")

    # The original embedded Arial subset omits the uppercase L.
    donor = PdfReader(args.s1).pages[0]["/Resources"]["/Font"].raw_get("/TT0")
    if str(donor.get_object()["/BaseFont"]) != "/MSDXQU+ArialMT":
        parser.error("Expected the Arial subset from the manuscript S1 PDF.")
    page["/Resources"]["/Font"][NameObject("/ArialUnit")] = donor.clone(writer)
    corrected = DecodedStreamObject()
    corrected.set_data(stream.replace(before, after))
    page[NameObject("/Contents")] = writer._add_object(corrected.flate_encode())
    for key in ("/PieceInfo", "/Thumb"):
        page.pop(key, None)
    with args.output.open("xb") as output:
        writer.write(output)


if __name__ == "__main__":
    main()
