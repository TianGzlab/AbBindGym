"""Extract the publication PDF and the three panel views from the native Figure 1 master."""

import argparse
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panels", type=Path)
    args = parser.parse_args()
    source = PdfReader(args.master)
    assert "/Illustrator" in source.pages[0]["/PieceInfo"]
    page = source.pages[0]
    # Edit the label inside its existing form to preserve the native typography.
    label = page["/Resources"]["/XObject"]["/Fm61"]
    previous = br"(3/5 repeats \267seed 314 )Tj"
    updated = br"(5 splits \267 seed 314)Tj"
    content = label.get_data()
    if content.count(previous) != 1:
        raise ValueError("Unexpected Figure 1 split label")
    label.set_data(content.replace(previous, updated.ljust(len(previous))))
    for key in ("/PieceInfo", "/Thumb"):
        if key in page:
            del page[key]
    writer = PdfWriter()
    writer.add_page(page)
    writer.write(args.output)
    if args.panels:
        args.panels.mkdir(exist_ok=True, parents=True)
        w, h = float(page.mediabox.width), float(page.mediabox.height)
        for label, left, right in [("1a", 0, 169), ("1b", 170.9, 291.4), ("1c", 292.3, w)]:
            panel = PdfWriter()
            p = panel.add_page(page)
            bounds = RectangleObject([left, 0, right, h])
            for box in ("mediabox", "cropbox", "trimbox", "bleedbox", "artbox"):
                setattr(p, box, bounds)
            panel.write(args.panels / (label + ".pdf"))


if __name__ == "__main__":
    main()
