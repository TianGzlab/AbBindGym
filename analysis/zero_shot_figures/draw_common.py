"""Native vector artwork and full-width text for Figures 2 and S3."""
import csv,io,os
from pathlib import Path
from reportlab.pdfbase import pdfmetrics as M
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as hx

fontdir=Path(os.environ.get("FIG_FONT_DIR","/System/Library/Fonts/Supplemental"))
for face,file in [('ar','Arial'),('ab','Arial Bold')]:
    M.registerFont(TTFont(face,str(fontdir/(file+'.ttf'))))
W=529
ink='#181E22'
muted='#36464F'
rule='#BEC9CF'
bg='#F1F4F5'
def rows(inputs,path):
    with (inputs/path).open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f, delimiter=',' if path.endswith('.csv') else '\t'))
    if path in ('results/2ab_overview.tsv', 'data/structure_by_dataset.tsv'):
        # Figure palettes and model-order metadata use the internal key.
        for row in records:
            if row['dataset'] == 'AB-Bind':
                row['dataset'] = 'ABBind'
    return records
def width(word,size,bold=False):
    return M.stringWidth(str(word),'ab' if bold else 'ar',size)
def dataset(ds):
    return 'AB-Bind' if ds=='ABBind' else ds

class Page:
    def __init__(self,H,name):
        self.H=H
        self.buf=io.BytesIO()
        self.cv=Canvas(self.buf,pagesize=(W,H),invariant=1,pageCompression=1,initialFontName='ar')
        self.cv.setTitle(name)
        self.cv.setSubject('Single-page, vector artwork using the saved panel-level summaries.')
        self.cv.setAuthor('AbBindGym')
        self.cv.setLineJoin(1)
    def text(self,x,y,s,fs=8.2,a='l',bold=False,c=ink,mw=W,angle=0):
        """Set the text by its vertical centre. Rotate at this anchor without scaling."""
        s=str(s); w=width(s,fs,bold)
        assert w<=mw+1e-4,(s,w,mw)
        cv=self.cv
        cv.saveState()
        cv.translate(x,self.H-y)
        if angle:cv.rotate(angle)
        cv.setFont('ab' if bold else 'ar',fs);cv.setFillColor(hx(c))
        cv.drawString({'r':-w,'c':-w/2,'l':0}[a],-.34*fs,s)
        cv.restoreState()
    def rect(self,x,y,w,h,c):
        self.cv.setFillColor(hx(c));self.cv.rect(x,self.H-y-h,w,h,stroke=0,fill=1)
    def tile(self,x,y,w,h,c,gap=.66):
        self.rect(x+gap/2,y+gap/2,w-gap,h-gap,c)
    def line(self,x1,y1,x2,y2,c=rule,lw=.48):
        self.cv.setStrokeColor(hx(c));self.cv.setLineWidth(lw)
        self.cv.line(x1,self.H-y1,x2,self.H-y2)
    def dot(self,x,y,r,fc,edge,lw=.42):
        cv=self.cv;cv.setFillColor(hx(fc));cv.setStrokeColor(hx(edge));cv.setLineWidth(lw)
        cv.circle(x,self.H-y,r,fill=1,stroke=1)
    def outline(self,x,y,shape,r,edge,lw=.84):
        cv=self.cv;cv.setFillColor(hx('#FFFFFF'));cv.setStrokeColor(hx(edge));cv.setLineWidth(lw)
        coords={'square':[(-1,-1),(-1,1),(1,1),(1,-1)],
                'triangle':[(-1,.83),(0,-1.15),(1,.83)],
                'diamond':[(0,-1),(-1,0),(0,1),(1,0)]}[shape]
        p=cv.beginPath()
        for i,(u,v) in enumerate(coords):
            (p.lineTo if i else p.moveTo)(x+r*u,self.H-y-r*v)
        p.close();cv.drawPath(p,fill=1,stroke=1)
    def ramp(self,x,y,w,stops,h=4.6):
        n=len(stops)
        for i,shade in enumerate(stops):
            self.rect(x+w*i/n,y,w/n+.07,h,shade)
    def tag(self,x,y,s):
        self.text(x,y-.3,s,12,a='l',bold=True,c='#101418')
    def finish(self,path):
        self.cv.showPage();self.cv.save()
        with path.open('xb') as f:f.write(self.buf.getvalue())

