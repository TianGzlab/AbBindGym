"""Assemble Supplementary Figure S4 from the a–c layout and the rank example."""
import argparse
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, RectangleObject

from assemble import compose, finish


def draw_abc(panels, output):
    sizes = {}
    for name in ("S4a", "S4b", "S4c"):
        box = PdfReader(panels / (name + ".pdf")).pages[0].mediabox
        sizes[name] = (float(box.width) / 72, float(box.height) / 72)
    writer = PdfWriter()
    compose(writer, sizes, panels, [["S4a"], ["S4b", "S4c"]])
    finish(writer, output)


def form(writer, pdf, width, height):
    """Keep each panel's fonts and graphics in a separate PDF resource dictionary."""
    page = pdf.pages[0]
    bounds = (0, 0, width, height)
    if len(pdf.pages) != 1 or any(
        not isclose(float(x), y, abs_tol=0.001) for x, y in zip(page.mediabox, bounds)
    ):
        raise ValueError(f"Expected one {width} by {height} pt page")
    obj = DecodedStreamObject()
    obj.set_data(page.get_contents().get_data())
    obj.update({
        NameObject("/Type"): NameObject("/XObject"),
        NameObject("/Subtype"): NameObject("/Form"),
        NameObject("/BBox"): RectangleObject(page.mediabox),
        NameObject("/Resources"): page["/Resources"].clone(writer),
    })
    return writer._add_object(obj.flate_encode())


def assemble(abc, panel_d, output):
    writer = PdfWriter()
    page = writer.add_blank_page(width=619.2, height=739.48)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica-Bold"),
        NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/XObject"): DictionaryObject({
            NameObject("/PanelsABC"): form(writer, abc, 619.2, 573.48),
            NameObject("/PanelD"): form(writer, panel_d, 470, 126),
        }),
        NameObject("/Font"): DictionaryObject({NameObject("/LabelFont"): writer._add_object(font)}),
    })
    # Reserve the lower 166 pt for panel d and its label. Coordinates are in points.
    content = DecodedStreamObject()
    content.set_data(
        b"q\n1 0 0 1 0 166 cm\n/PanelsABC Do\nQ\n"
        b"q\n1.265 0 0 1.265 12.325 3.1 cm\n/PanelD Do\nQ\n"
        b"q\n0 0 0 rg\nBT\n/LabelFont 11.3 Tf\n1 0 0 1 11.14 155.6 Tm\n(d) Tj\nET\nQ\n"
    )
    page[NameObject("/Contents")] = writer._add_object(content.flate_encode())
    finish(writer, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--layout", type=Path, help="Use the supplied a–c layout instead of redrawing it")
    args = parser.parse_args()
    panels = args.source / "panels"
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as work:
        abc = args.layout
        if abc is None:
            abc = Path(work) / "S4abc.pdf"
            draw_abc(panels, abc)
        assemble(PdfReader(abc), PdfReader(panels / "S4d.pdf"), args.out / "Figure_S4.pdf")


if __name__ == "__main__":
    main()
