"""Render S1 with the reference layout and current vector screening panels."""

from hashlib import sha256
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject

LAYOUT = "114eab74131fd9c8e45b6be9bd78c40ad5b5c92cfee3e9df6fcc50f1db39f5f0"
ARCHIVE = "e1e309da6eb36e262845f293b8b0ac0d568d2a649e0d99ae5c1da31d4bb933d0"
PANELS = {
    "e": "sfig1e_abela_full_screening_funnel.pdf",
    "g": "sfig1g_abela_q_ec50_retention_bins.pdf",
}


def reference_layout(src, content):
    """Restore the three reference layout corrections when starting from the archive."""
    if sha256(content).hexdigest() == LAYOUT:
        return content
    if sha256(src.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Unknown layout. Verify the reference figure before rebuilding.")
    content = content.replace(b"(AbCov)", b"(AbCoV)")
    content = content.replace(
        b"185.494 327.534 202.053 155.905 re", b"191.494 327.534 196.053 155.905 re"
    )
    left = content.index(b"5.1066 0 0 5.1066 586.3359 34.7275 Tm")
    right = content.index(b"0 5.7339 -5.7339 0 417.0752 107.3945 Tm", left)
    axis_labels = (
        b"5.1066 0 0 5.1066 427.43350 34.7275 Tm\n[(l) 47 (o) 29 (w)] TJ\n"
        b"5.1066 0 0 5.1066 581.77911 34.7275 Tm\n[(h) 30 (i) 46 (g) 30 (h)] TJ\n"
    )
    content = content[:left] + axis_labels + content[right:]
    if sha256(content).hexdigest() != LAYOUT:
        raise ValueError("The archived artwork did not yield the reference page layout.")
    return content


def assemble(src, plots, out):
    """Replace named forms in place, preserving the placement and all other panels."""
    writer = PdfWriter(clone_from=PdfReader(src))
    if len(writer.pages) != 1:
        raise ValueError("Expected a single-page S1 layout")
    page = writer.pages[0]
    page_stream = page["/Contents"]
    content = reference_layout(src, page_stream.get_data())
    page_stream.set_data(content)
    xobjects = page["/Resources"]["/XObject"]
    for panel, filename in PANELS.items():
        key = "/ScreeningPanel" + panel
        if content.count((key + " Do").encode("ascii")) != 1:
            raise ValueError("Missing or repeated placement for " + key)
        target = xobjects[key]
        pdf = PdfReader(plots / filename)
        if len(pdf.pages) != 1:
            raise ValueError("Expected a single-page panel: " + filename)
        piece = pdf.pages[0]
        if list(piece.mediabox) != list(target["/BBox"]) or piece.rotation:
            raise ValueError("Unexpected panel dimensions or orientation: " + filename)
        target.set_data(piece.get_contents().get_data())
        target[NameObject("/Resources")] = piece["/Resources"].clone(writer)
    # Copy reachable objects only. No hidden copy of the superseded labels or chart.
    result = PdfWriter()
    result.add_page(page)
    result.pdf_header = writer.pdf_header
    with out.open("xb") as stream:
        result.write(stream)
