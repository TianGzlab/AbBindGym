"""Place the native R and Matplotlib PDFs, add only panel letters, and render the figures."""
import argparse
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
import pypdfium2 as pdfium
from reportlab.pdfgen.canvas import Canvas


def add_panel(writer, extent):
    return writer.add_blank_page(width=extent[0]*72, height=extent[1]*72)


def place(dest, source, box):
    """Fit a PDF page inside an (x, y, width, height) box measured in inches."""
    page = PdfReader(source).pages[0]
    x, y, width, height = [v*72 for v in box]
    scale = min(width / float(page.mediabox.width), height / float(page.mediabox.height))
    tx = x + (width - scale*float(page.mediabox.width))/2
    ty = y + (height - scale*float(page.mediabox.height))/2
    dest.merge_transformed_page(page, Transformation().scale(scale).translate(tx,ty))


def tag(page, label):
    layer = BytesIO()
    w, h = float(page.mediabox.width), float(page.mediabox.height)
    canvas = Canvas(layer, pagesize=(w,h))
    canvas.setFillColorRGB(0,0,0)
    canvas.setFont("Helvetica-Bold", 11.3)
    canvas.drawString(2.5, h-10.4, label)
    canvas.showPage()
    canvas.save()
    layer.seek(0)
    page.merge_page(PdfReader(layer).pages[0])


def finish(writer, path):
    writer.add_metadata({"/Title":path.stem,"/Author":"AbBindGym"})
    writer.compress_identical_objects()
    with path.open("wb") as handle:
        writer.write(handle)


def make_panels(work, out, selected=()):
    sizes = {"3a":(8.36,3.24), "3b":(8.36,1.46), "3c":(3.10,2.26), "3d":(2.20,2.26),
             "3e":(2.86,2.26),
             "S4a":(8.36,4.31), "S4b":(4.22,3.27),
             "S4c":(3.98,3.27)}
    for panel,(width,height) in sizes.items():
        if selected and panel not in selected:
            continue
        writer = PdfWriter()
        page = add_panel(writer,(width,height))
        if panel == "S4a":
            place(page, work/"S4a_structural.pdf", (.07,2.47,8.22,1.815))
            place(page, work/"S4a_mutation.pdf", (.07,.625,8.22,1.815))
            place(page, work/"S4a_table_content.pdf", (0,0,width,.58))
        elif panel in ("3e","S4c"):
            place(page, work/(panel+"_content.pdf"), (.055,.005,width-.085,height-.115))
        else:
            place(page, work/(panel+"_content.pdf"), (0,0,width,height))
        tag(page,panel[-1])
        finish(writer,out/(panel+".pdf"))
    return sizes


def compose(writer, sizes, source, rows):
    """Stack rows at their native size and share the same horizontal margins."""
    width, outer, gap = 8.60, .12, .145
    heights = [max(sizes[name][1] for name in names) for names in rows]
    height = sum(heights) + (len(rows)-1)*gap + 2*outer
    p = add_panel(writer,(width,height))
    top = height-outer
    for names,h in zip(rows,heights):
        x = (width-sizes[names[0]][0])/2 if len(names)==1 else outer
        gutter = (width - 2*outer - sum(sizes[name][0] for name in names))/max(1,len(names)-1)
        for name in names:
            w,sh = sizes[name]
            place(p,source/(name+".pdf"),(x,top-sh,w,sh))
            x += w+gutter
        top -= h+gap


def previews(path):
    with pdfium.PdfDocument(str(path)) as document:
        for i in range(len(document)):
            suffix = "" if len(document)==1 else f"_p{i+1}"
            page = document[i]
            try:
                image = page.render(scale=240/72).to_pil().convert("RGB")
                image.save(path.with_name(path.stem+suffix+".png"), dpi=(240,240))
            finally:
                page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("panels", nargs="*", help="Write only these individual published panels.")
    args = parser.parse_args()
    panels, figures = args.out/"panels", args.out/"figures"
    panels.mkdir(parents=True,exist_ok=True)
    sizes = make_panels(args.work,panels,args.panels)
    if not args.panels:
        figures.mkdir(parents=True,exist_ok=True)
        main = PdfWriter()
        compose(main,sizes,panels,[["3a"],["3b"],["3c","3d","3e"]])
        finish(main,figures/"Figure_3.pdf")
