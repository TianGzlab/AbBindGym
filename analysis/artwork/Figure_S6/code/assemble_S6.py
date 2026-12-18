"""Insert the rebuilt S6b into the original vector layout, preserving panel a."""
import argparse
from pathlib import Path
from hashlib import sha256
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, NameObject, FloatObject, DecodedStreamObject

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("panel_b", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
original = Path(__file__).resolve().parents[1] / "working_source/original_layout.pdf"
assert sha256(original.read_bytes()).hexdigest()=="7f3c907e6bb0e9f2fbec2f57338949a8e5c059ecb5f65b340bac7479a948129a"
w=PdfWriter()
p=w.add_page(PdfReader(original).pages[0])
for k in ['/PieceInfo','/Thumb','/LastModified']:
    p.pop(k,None)
panel=PdfReader(args.panel_b).pages[0]
form=DecodedStreamObject()
form.set_data(panel.get_contents().get_data())
assert list(panel.mediabox)==[0,0,391,134]
form.update({NameObject('/Type'):NameObject('/XObject'),NameObject('/Subtype'):NameObject('/Form'),
             NameObject('/BBox'):panel.mediabox.clone(w),NameObject('/Resources'):panel['/Resources'].clone(w),
             NameObject('/Matrix'):ArrayObject([FloatObject(v) for v in (1,0,0,1,26.69,1.61)])})
p['/Resources']['/XObject'][NameObject('/Fm0')]=w._add_object(form.flate_encode())
w.compress_identical_objects(remove_unreferenced=True)
with args.output.open("xb") as output:
    w.write(output)
