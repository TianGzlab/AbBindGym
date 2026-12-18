"""Compare an isolated supervised-figure rebuild with the maintained release."""
import argparse
import hashlib
import json
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image
from pypdf import PdfReader

FIGURES = ("01_Main_Figures/Figure_3", "02_Supplementary_Figures/Figure_S4", "01_Main_Figures/Figure_4")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels(path):
    with pdfium.PdfDocument(str(path)) as document:
        if len(document) != 1:
            raise ValueError(f"Expected a single-page PDF in {path}")
        page = document[0]
        bitmap = page.render(scale=2)
        try:
            return bitmap.to_pil().convert("RGB")
        finally:
            bitmap.close()
            page.close()


def pixel_comparison(reference, rebuilt):
    original = pixels(reference)
    image = pixels(rebuilt)
    ref_size = original.size
    if original.size != image.size:
        original = original.resize(image.size, Image.Resampling.BICUBIC)
    a = np.asarray(original, dtype=np.int16)
    b = np.asarray(image, dtype=np.int16)
    delta = np.abs(a-b)
    changed_y, changed_x = np.where(delta.max(axis=2)>0)
    return {
        "reference_size_px": ref_size, "rebuilt_size_px": image.size,
        "exact_at_native_size": ref_size == image.size and not len(changed_x),
        "mean_absolute_rgb_0_to_255": round(float(delta.mean()), 5),
        "percent_page_pixels_any_channel_diff_gt_16": round(100*float((delta.max(axis=2)>16).mean()), 4),
        "changed_pixels": len(changed_x),
        "changed_bounds_px": None if not len(changed_x) else [
            int(changed_x.min()), int(changed_y.min()), int(changed_x.max()), int(changed_y.max())],
    }


def ordered_text(path):
    text = PdfReader(path).pages[0].extract_text()
    return "".join(unicodedata.normalize("NFC", text).split())


def heatmap_tiles(path, lower_height, upper_height, n_rows):
    """Recover filled vector tiles from the published 3a panel, in row/column order."""
    with pdfplumber.open(path) as document:
        page = document.pages[0]
        tiles = [r for r in page.rects if r["fill"] and 11 < r["width"] < 13
                 and lower_height < r["height"] < upper_height]
        xs = sorted({round(r["x0"],2) for r in tiles})
        ys = sorted({round(r["top"],2) for r in tiles})
        values = {(ys.index(round(r["top"],2)), xs.index(round(r["x0"],2))): r["non_stroking_color"]
                  for r in tiles}
        if len(xs)!=42 or len(ys)!=n_rows or len(values)!=42*n_rows:
            raise ValueError(f"Unexpected 3a heatmap geometry in {path}")
        colours = np.asarray([values[(i,j)] for i in range(n_rows) for j in range(42)])
        return np.array(xs), np.array(ys), colours


def check_3a(reference, rebuilt):
    result = {}
    for key, low, high, rows in (("score_grid",11,12,12), ("model_category_strip",14,16,1)):
        x,y,ref = heatmap_tiles(reference,low,high,rows)
        bx,by,other = heatmap_tiles(rebuilt,low,high,rows)
        quantized_equal = np.array_equal(np.rint(255*ref),np.rint(255*other))
        if not quantized_equal:
            raise ValueError(f"Changed 3a vector fill colours in {key}")
        result[key] = {"filled_cells":len(ref),"at_8bit_rgb_equal":bool(quantized_equal),
                       "max_float_channel_difference":float(np.abs(ref-other).max()),
                       "max_column_start_shift_points":round(float(abs(x-bx).max()),2),
                       "max_row_start_shift_points":round(float(abs(y-by).max()),2)}
    return result


def compare(release, rebuilt, old_linux):
    result = {"render_dpi":144,"numeric_rtol":1e-12,"numeric_atol":1e-12,
              "raster_size_alignment":"Compare at the rebuilt size. Bicubic-resize a differently sized reference.",
              "tables":{}, "pdfs":{}}
    for relative in FIGURES:
        fig = release/relative
        for ref in sorted(fig.glob("data/*/*.tsv")):
            target = rebuilt/"data"/ref.name
            a,b = [pd.read_csv(file, sep="\t", keep_default_na=False) for file in (ref,target)]
            pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-12,atol=1e-12)
            errors = (a.select_dtypes("number")-b.select_dtypes("number")).abs().max()
            result["tables"][ref.name] = {"rows":len(a), "byte_identical":sha(ref)==sha(target),
                "largest_numeric_difference":float(errors.max()) if len(errors) else 0}
        for ref in sorted([*fig.glob("Figure*.pdf"),*fig.glob("panels/*.pdf")]):
            target = rebuilt/("panels" if ref.parent.name=="panels" else "figures")/ref.name
            record = {"release_sha256":sha(ref),"release_vs_rebuilt":pixel_comparison(ref,target)}
            official, new = ordered_text(ref), ordered_text(target)
            record["ordered_text"] = {"normalization":"Unicode NFC, remove whitespace; preserve order and punctuation",
                                      "nonwhitespace_characters":len(official), "identical":official==new}
            if official!=new:
                raise ValueError(f"PDF text differs from the release: {ref.name}")
            if ref.name=="3a.pdf":
                record["vector_tile_comparison"] = check_3a(ref,target)
            if old_linux:
                old, = old_linux.rglob(ref.name)
                record["same_platform_vs_rebuilt"] = pixel_comparison(old,target)
            result["pdfs"][ref.name] = record
    for name in ("Figure_3", "Figure_S4"):
        with pdfplumber.open(rebuilt/"figures"/(name+".pdf")) as pdf:
            if len(pdf.pages) != 1 or "Supplementary Figure 4." in pdf.pages[0].extract_text():
                raise ValueError(f"Expected one figure-only page in {name}")
    if len(result["tables"])!=20 or len(result["pdfs"])!=16:
        raise ValueError("Expected 20 calculated tables and 16 PDFs (13 panels and 3 assembled figures)")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",required=True,type=Path,help="reference directory in the revision-data archive")
    parser.add_argument("--rebuilt",required=True,type=Path)
    parser.add_argument("--same-platform-baseline",type=Path,
                        help="Outputs of the previous V8 renderer run locally on the same host")
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    result=compare(args.release,args.rebuilt,args.same_platform_baseline)
    report=json.dumps(result,indent=2)+"\n"
    if args.report:
        args.report.write_text(report,encoding="utf-8")
    else:
        print(report,end="")
