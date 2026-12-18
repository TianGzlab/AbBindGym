"""Trim the margins of a native vector panel to its published dimensions."""
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject

# These boundaries lie in the gutters of the published cowplot layout.
BOXES = {'4a':(0, .450, .514, 1), '4b':(.514, .450, 1, 1),
         '4c':(0, 0, .511, .450), '4d':(.511, 0, 1, .450)}

def export(source, directory, selected=()):
    directory.mkdir(parents=True, exist_ok=True)
    for panel in selected or BOXES:
        fractions = BOXES[panel]
        reader = PdfReader(source/(panel+'.pdf') if source.is_dir() else source)
        doc = PdfWriter()
        page = doc.add_page(reader.pages[0])
        width, height = float(page.mediabox.width), float(page.mediabox.height)
        x, y, right, top = [v * size for v,size in zip(fractions,(width,height,width,height))]
        page.add_transformation(Transformation().translate(-x,-y))
        bbox = RectangleObject((0,0,right-x,top-y))
        page.mediabox = bbox
        page.cropbox = RectangleObject(bbox)
        doc.add_metadata({'/Title': 'Figure '+panel,'/Author':'AbBindGym'})
        with (directory/(panel+'.pdf')).open('wb') as handle:
            doc.write(handle)

if __name__ == '__main__':
    export(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
