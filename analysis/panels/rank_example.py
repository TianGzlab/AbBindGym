from pathlib import Path
from collections import defaultdict
import openpyxl,statistics,math,hashlib,json
import argparse,os
if not __debug__: raise RuntimeError("Run without -O")
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--out',required=True,type=Path)
parser.add_argument('--fonts',type=Path,default=Path('/System/Library/Fonts/Supplemental'))
parser.add_argument('--audit-only',action='store_true')
args=parser.parse_args()
root=args.root.resolve()
fonts=args.fonts.resolve()
ref=root/'panels'
args.out.mkdir(parents=True,exist_ok=False)
os.chdir(args.out)
hashes={'tables':'7671a9d03926e7869a1967dc3683d169cb5cda61125b3a267d4bef03409eede9'}
target='progen2_large'
def read(folder):
 path=root/folder/'Supplementary_Table_S5_supervised_model_performance.xlsx'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[folder]
 w=openpyxl.load_workbook(path,read_only=True,data_only=True)
 print(path,hashlib.sha256(path.read_bytes()).hexdigest())
 out={}
 for name in ['SAbDab','PPB']:
  data=defaultdict(list)
  for i,r in enumerate(w[name].iter_rows(min_row=2,max_col=8,values_only=True),2):
   if i==2:
    assert (r[0],r[2],r[7])==('Model','Fold','Spearman')
    continue
   if isinstance(r[7],(float,int)) and math.isfinite(r[7]):
    data[r[0]].append((i,r[2],r[7]))
  assert len(data)==42
  for v in data.values():assert len(set(t[1] for t in v))==len(v)
  means={k:statistics.mean(t[2] for t in v) for k,v in data.items()}
  ranks={k:1+sum(y>x for y in means.values())+(sum(y==x for y in means.values())-1)/2 for k,x in means.items()}
  out[name]={k:dict(mean=means[k],rank=ranks[k],H_rows=[t[0] for t in data[k]],folds=[t[1] for t in data[k]]) for k in means}
  print(name,out[name][target],min(means.values()),max(means.values()),[k for k,v in data.items() if len(v)!=5])
 w.close()
 return out
cur=read('tables')
assert [cur[setting][target]['rank'] for setting in ('SAbDab','PPB')]==[16,3]
json.dump(cur,open('rank_summary.json','w'),indent=2)
assert cur==json.loads((ref/'rank_summary.json').read_text())
assert all(sorted(v['folds'])==[1,2,3,4,5] for d in (cur,) for row in d.values() for v in row.values())
if args.audit_only: raise SystemExit(0)
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from pypdf import PdfReader,PdfWriter
from pypdf.generic import DecodedStreamObject

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
for suffix in ['', ' Bold']:
 pdfmetrics.registerFont(TTFont('Arial'+suffix,str(fonts/('Arial'+suffix+'.ttf'))))
c=Canvas('panel.pdf',pagesize=(470,126),invariant=True,initialFontName="Arial")
ink='#232b33'
def text(x,y,t,size=7,align='left',col=ink,bold=False):
 c.setFont('Arial Bold' if bold else 'Arial',size);c.setFillColor(HexColor(col))
 {'left':c.drawString,'center':c.drawCentredString,'right':c.drawRightString}[align](x,y,t)
def line(x,y,u,v,col='#dae0e5',w=.4):
 c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,y,u,v)
X=lambda rank: 42+(rank-1)*10.12
Y=lambda value: 26+(value+.12)*121
for val in [0,.2,.4,.6]:
 y=Y(val);line(37,y,205 if val==.6 else 462,y);text(33,y-2.4,f'{val:.1f}',align='right')
line(37,120,37,26,ink,.6);line(37,26,462,26,ink,.6)
for i in [1,5,10,15,20,25,30,35,40,42]:
 x=X(i);line(x,26,x,23,ink);text(x,14,str(i),align='center')
text(250,3,'Rank within setting (1 = best)',8,'center')
c.saveState();c.translate(10,73);c.rotate(90);text(0,0,'Mean test-fold Spearman ρ',7.4,'center');c.restoreState()
colors={'SAbDab':'#1B638A','PPB':'#B54616'}
def mark(s,x,y,r):
 c.setFillColor(HexColor(colors[s]))
 if s=="SAbDab":c.setStrokeColor(HexColor(colors[s]));c.setLineWidth(.82);c.circle(x,y,r,fill=int(r>2.5),stroke=1)
 else:
  p=c.beginPath();p.moveTo(x,y+r*1.25);p.lineTo(x+r*1.15,y);p.lineTo(x,y-r*1.25);p.lineTo(x-r*1.15,y);p.close();c.drawPath(p,fill=1,stroke=0)
for s,u in zip(cur,[368,420]):
 mark(s,u,115,2.1);text(u+6,112.5,s,7.5)
 for k,v in cur[s].items():
  x,y=X(v['rank']),Y(v['mean']);mark(s,x,y,2.6 if k==target else (1.95 if s=="SAbDab" else 1.28))
  if k==target:
   c.setStrokeColor(HexColor(colors[s]));c.setLineWidth(.8);c.circle(x,y,4.6)
   t=f"{s}   {v['mean']:.3f}   (rank {v['rank']:g})"
   if s=='PPB':u,h=x+10,67;line(x,y-5,x,h+5,colors[s],.6);line(x,h+5,u-3,h+5,colors[s],.6)
   else:u,h=x+17,100;line(x+3,y+4,u-3,h+1,colors[s],.6)
   text(u,h+9,'ProGen2 Large',7.7,col=colors[s],bold=True);text(u,h,t,7.4,col=colors[s])
c.save()
