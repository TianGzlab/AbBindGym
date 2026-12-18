"""Set figure labels on copies of the reference PDF streams."""
import argparse, hashlib
import shutil
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject
from openpyxl import load_workbook

def fig3(p, s):
    text = p.extract_text()
    assert all(v in text for v in ("23 eligible models", "-0.088", "-0.039", "AbLang2"))
    return s

def fig6(p,a):
    lines=a.splitlines(True)
    pads=[];boxes=[]
    for start,i,n in [(181,184,4),(401,402,4),(619,620,4),(850,851,5)]:
     sx,_,_,sy,x,y=map(float,lines[i].split()[:-1])
     pad=b'q 1 g\n'
     for row in range(8):
      j=i+2*n*row
      glyphs=lines[j+1:j+2*n:2]
      assert all(g.endswith(b')Tj\n') for g in glyphs)
      label=b''.join(g[1:2] for g in glyphs).decode()
      if n==5 and row in (1,6):assert label=={1:'+0.75',6:'-2.88'}[row]
      offset=6.1 if label=='+0.75' else 0
      if offset:
       lines[j+1]=b'1.1591 Ts\n'+lines[j+1]
       lines[j+2*n-1]+=b'0 Ts\n'
      left=x-.45
      for line in lines[j+2:j+2*n:2]:
       dx,dy=map(float,line.split()[:2]);assert dy==0;x+=dx*sx
      right=x+.556*sx+.42
      pad+=f'{left:.3f} {y+offset-.7:.3f} {right-left:.3f} 5.32 re f\n'.encode()
      boxes.append((left,y-.7,right,y+offset+4.62,label))
      if row<7:
       dx,dy=map(float,lines[j+2*n].split()[:2]);x+=dx*sx;y+=dy*sy
     pad+=b'Q\n'
     pads.append(pad);lines[start]=pad+lines[start]
    aa=b''.join(lines)
    tmp=aa
    for pad in pads:tmp=tmp.replace(pad,b'')
    assert tmp.replace(b'1.1591 Ts\n',b'').replace(b')Tj\n0 Ts\n',b')Tj\n')==a
    return aa

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not __debug__: raise RuntimeError("Run without -O")
    args.out.mkdir(parents=True, exist_ok=False)
    book=load_workbook(next((args.data/'tables').glob('*_S3_*.xlsx')),read_only=True,data_only=True)
    rows=list(book['S3_model_inventory'].iter_rows(min_row=3,max_row=63,values_only=True))
    book.close()
    common={i for i,v in enumerate(rows) if v[9]==v[16]=='Yes'}
    eligible={i for i,v in enumerate(rows) if v[12]=='Yes'}
    assert len(common)==28 and len(eligible)==23 and eligible<common
    for src,dst,func,digest in [
        ('Figure_3','Figure_3',fig3,'f52319ea04f59611bb373c5b3b498c8e45b11845b5b141a4f00b7c9fd5d4e128'),
        ('Figure_S6','Figure_S6',fig6,'2f0d1c08362fdddc2d2f0a70b90a99128c0e1c654898151b2f2e53ee3a6e388d')]:
        pdf=args.data/'artwork_reference'/(src+'.pdf')
        assert hashlib.sha256(pdf.read_bytes()).hexdigest()==digest
        if src == "Figure_3":
            page = PdfReader(pdf).pages[0]
            func(page, page.get_contents().get_data())
            shutil.copyfile(pdf, args.out/(dst+".pdf"))
            continue
        writer=PdfWriter(clone_from=pdf)
        page=writer.pages[0]
        replacement=func(page,page.get_contents().get_data())
        obj=DecodedStreamObject()
        obj.set_data(replacement)
        page.replace_contents(obj.flate_encode())
        dest=args.out/(dst+'.pdf')
        with dest.open('xb') as f: writer.write(f)
        assert PdfReader(dest).pages[0].get_contents().get_data()==replacement
if __name__=='__main__': main()
