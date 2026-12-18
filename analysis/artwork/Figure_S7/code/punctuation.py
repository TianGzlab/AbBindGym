import sys
from io import BytesIO
from hashlib import sha256
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, NameObject, NumberObject, TextStringObject
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

source,output,fontfile=map(Path,sys.argv[1:])
assert sha256(source.read_bytes()).hexdigest()=='2eddf558d127cdfb8e6434e48dadfad048c1837dc287ccc39e2db6e1fefaffec'
buf=BytesIO()
pdfmetrics.registerFont(TTFont('S7Arial',str(fontfile)))
canvas=Canvas(buf)
canvas.setFont('S7Arial',10)
canvas.drawString(0,0,':+')
canvas.save()
font=next(f.get_object() for f in PdfReader(buf).pages[0]['/Resources']['/Font'].values() if '/Widths' in f.get_object())
w=PdfWriter()
page=w.add_page(PdfReader(source).pages[0])
for k in ['/PieceInfo','/LastModified','/Thumb']:
    page.pop(k,None)
newfont=NameObject('/S7Punctuation')
page['/Resources']['/Font'][newfont]=w._add_object(font.clone(w))
originalfont=NameObject('/TT0')
stream=page.get_contents()
ops=[]
current=None
counts={':':0,'+':0,'O':0}
for args,op in stream.operations:
    if op==b'Tf': current=args[0]
    if op==b'Tj' and current=='/C2_0':
        glyph={'beed':':','bede':'+'}[args[0].original_bytes.hex()]
        counts[glyph]+=1
        width=font['/Widths'][ord(glyph)-int(font['/FirstChar'])]
        ops.extend([([newfont,NumberObject(1)],b'Tf'),
                    ([ArrayObject([TextStringObject(glyph),NumberObject(round(float(width)-1000))])],b'TJ')])
    else:
        ops.append((args,op))
        if op==b'Tj' and args==[' O']:
            counts['O']+=1
            ops.extend([([newfont,NumberObject(1)],b'Tf'),([TextStringObject(':')],b'Tj'),
                        ([originalfont,NumberObject(1)],b'Tf')])
assert counts=={':':5,'+':1,'O':1}
stream.operations=ops
page.replace_contents(stream)
page.compress_content_streams()
w.compress_identical_objects(remove_unreferenced=True)
w.write(output)
