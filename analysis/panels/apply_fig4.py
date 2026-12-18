from pathlib import Path
from pypdf import PdfReader,PdfWriter
import sys,hashlib
if not __debug__: raise RuntimeError("Requires assertions")
fig=Path(sys.argv[1])
f=PdfReader(fig).pages[0]
import hashlib,subprocess,re
import numpy as np
from PIL import Image
from pypdf.generic import DecodedStreamObject
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(fig)=='2718ee22f4f2f083608e0105d8e863bd4878a8f341a035518f5cc702f022f2f8'
src=f.get_contents().get_data()
old=b'7 0 0 -7 93.289062 212.860352 Tm'
new=old.replace(b'93.',b'85.')
assert src.count(old)==1
lines=src.replace(old,new).splitlines(True)
# Split the joint Q3/Q4 TJ before its original spacing operand, retaining every glyph and offset.
for i in [489,499,509,519]:
 assert lines[i-3]==b'1 1 1 rg BT\n'
 assert re.fullmatch(rb'\[\(\d\)35\(\d\)-\d+\(\d\)3[56]\(\d\)\]TJ\n',lines[i])
 lines[i]=b'0 0 0 rg\n'+lines[i].replace(b')-',b')]TJ\n1 1 1 rg\n[-')
after=b''.join(lines)
def check(data):
 assert data.count(b']TJ\n1 1 1 rg\n[-')==4
 assert data.replace(new,old).replace(b'1 Tf\n0 0 0 rg\n[',b'1 Tf\n[').replace(b']TJ\n1 1 1 rg\n[-',b'-')==src
check(after)
w=PdfWriter(clone_from=fig)
stream=DecodedStreamObject()
stream.set_data(after)
w.pages[0].replace_contents(stream.flate_encode())
out='Figure_4_layout.pdf'
with open(out,"xb") as target: w.write(target)
rendered=PdfReader(out).pages[0]
check(rendered.get_contents().get_data())
assert f.extract_text()==rendered.extract_text()
assert f.mediabox==rendered.mediabox
print(sha(out))
