"""Create the standalone PDF and editable SVG from the three summary TSVs.
Usage: python draw_s9.py <output_directory> (requires reportlab and Arial; set ABBINDGYM_FONTS for other paths).
This script never edits a manuscript or a submitted workbook.
"""
from pathlib import Path
import math, os, csv, sys
from html import escape
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent/'build'
data=root
def read(label):return list(csv.DictReader(next(data.glob(label+'_*.tsv')).open(encoding='utf-8'),delimiter='\t'))
A,B,C=(read(n) for n in 'abc'); assert [len(part) for part in (A,B,C)]==[7,15,42]
assert [int(r['rank']) for r in C]==list(range(1,43))
W,H=510,604
def get_fonts():
    for path in [os.getenv('ABBINDGYM_FONTS','.'),'/System/Library/Fonts/Supplemental','C:/Windows/Fonts','/usr/share/fonts/truetype/msttcorefonts']:
        p=Path(path)
        for a,b in [('Arial.ttf','Arial Bold.ttf'),('arial.ttf','arialbd.ttf'),('Arial.ttf','Arial_Bold.ttf')]:
            if (p/a).is_file() and (p/b).is_file():return str(p/a),str(p/b)
    raise RuntimeError('Set ABBINDGYM_FONTS to a folder containing Arial.ttf and Arial Bold.ttf')
for k,f in zip(['AR','AB'],get_fonts()):pdfmetrics.registerFont(TTFont(k,f))
base='Figure_S9'
pdf=canvas.Canvas(str(root/(base+'.pdf')),pagesize=(W,H),pageCompression=1,invariant=1,pdfVersion=(1,4))
pdf.setTitle('Sensitivity of public benchmark scores and uncertainty in AbELA-Q ranks')
pdf.setAuthor('AbBindGym')
pdf.setSubject('Public-source weighting, omission of antigen groups and bootstrap rank intervals.')
pdf.setLineCap(0)
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="179.92mm" height="213.08mm" viewBox="0 0 510 604" role="img" aria-labelledby="suptitle supdesc">',
     '<title id="suptitle">Sensitivity of public benchmark scores and uncertainty in AbELA-Q ranks</title>',
     '<desc id="supdesc">Seven correlations with 95% bootstrap intervals, correlations after omitting each of 14 antigen groups and observed ranks with individual 95% intervals for all 42 entries.</desc>']
INK='#171A1E'; gray='#49515A'; grid='#DDE2E5';axis='#49515A';light='#F1F5F6'
four='#236B83';six='#B55739';muted='#617F8A';rcolor='#263D50';band='#7C939F';WHITE='#FFFFFF'
def group(name,tip=None):
    svg.append(f'<g id="{name}">')
    if tip:svg.append('<title>'+escape(tip)+'</title>')
def close():svg.append('</g>')
def coord(x):return f'{x:.4f}'.rstrip('0').rstrip('.')
def rect(x,y,w,h,fill):
    pdf.setFillColor(HexColor(fill));pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
    svg.append(f'<rect x="{coord(x)}" y="{coord(y)}" width="{coord(w)}" height="{coord(h)}" fill="{fill}"/>')
def line(x1,y1,x2,y2,col=axis,w=.52,dash=None):
    pdf.setLineWidth(w);pdf.setStrokeColor(HexColor(col));pdf.setDash(dash or [])
    pdf.line(x1,H-y1,x2,H-y2);pdf.setDash([])
    da=' stroke-dasharray="{}"'.format(' '.join(map(str,dash))) if dash else ''
    svg.append(f'<line x1="{coord(x1)}" y1="{coord(y1)}" x2="{coord(x2)}" y2="{coord(y2)}" stroke="{col}" stroke-width="{coord(w)}"{da}/>')
def txt(x,y,t,size=7.6,align='left',bold=False,col=INK,angle=0):
    t=str(t); font='AB' if bold else 'AR'; width=pdfmetrics.stringWidth(t,font,size)
    offset={'left':0,'right':-width,'mid':-width/2}[align]; anchor={'left':'start','mid':'middle','right':'end'}[align]
    if angle==0:assert x+offset>0 and x+offset+width<W and 0<y<H,(x,y,t)
    pdf.saveState();pdf.translate(x,H-y);pdf.rotate(-angle);pdf.setFillColor(HexColor(col));pdf.setFont(font,size)
    pdf.drawString(offset,-size*.336,t);pdf.restoreState()
    angle_s=f' transform="rotate({angle} {coord(x)} {coord(y)})"' if angle else ''
    svg.append(f'<text x="{coord(x)}" y="{coord(y+size*.336)}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{col}" text-anchor="{anchor}"{angle_s}>{escape(t)}</text>')
def circle(x,y,r,col,stroke=None,w=.48):
    pdf.setFillColor(HexColor(col));pdf.setStrokeColor(HexColor(stroke or col));pdf.setLineWidth(w)
    pdf.circle(x,H-y,r,stroke=int(bool(stroke)),fill=1)
    svg.append(f'<circle cx="{coord(x)}" cy="{coord(y)}" r="{r}" fill="{col}" stroke="{stroke or "none"}" stroke-width="{w}"/>')
def marker(x,y,kind='four',size=3.05):
    if kind=='six':
        d=size*.92;rect(x-d-.30,y-d-.30,d*2+.6,d*2+.6,WHITE);rect(x-d,y-d,d*2,d*2,six)
    else:circle(x,y,size,four,WHITE,.48)
def whisker(a,b,y,color,cap=2.2,th=.95):
    line(a,y,b,y,color,th);line(a,y-cap,a,y+cap,color,th*.9);line(b,y-cap,b,y+cap,color,th*.9)
def sign(v,k=3):return f'{float(v):+.{k}f}'.replace('-','−')
def panel(letter,y):txt(4.5,y,letter,12.6,bold=True,col='#000000')
def display(x):return ('%.3f'%float(x)).rstrip('0').rstrip('.')
rect(0,0,W,H,WHITE)
# a, correlations and pointwise bootstrap intervals
group('a');panel('a',9.5)
ax0,ax1=162,376
def xA(v):return ax0+(float(v)+.36)/.84*(ax1-ax0)
txt(21,10,'Public score',8,bold=True)
txt((ax0+ax1)/2,10,'Spearman ρ with AbELA-Q',8,'mid',True)
txt(445,10,'ρ [95% bootstrap interval]',8,'mid',True)
line(20,19.1,505,19.1,grid,.6)
ay=[29.3,43.9,70.2,84.7,99.2,113.7,128.2]
for val in [-.3,-.2,-.1,0,.1,.2,.3,.4]:
    x=xA(val)
    if val==0:line(x,21,x,137.1,'#858F98',.78,[2.3,2.1])
    elif val in [-.2,.2,.4]:line(x,21,x,137.1,grid,.44)
    line(x,137.1,x,139.6,axis,.52)
    txt(x,145.8,('%.1f'%val).replace('-','−') if val else '0',7.22,'mid',col=gray)
line(ax0,137.1,ax1,137.1,axis,.58)
txt(21,57.1,'Four-source alternatives',7.24,bold=True,col=gray)
line(114.4,57.1,505,57.1,grid,.55)
for i,row in enumerate(A):
    y=ay[i];kind='six' if i==1 else 'four'
    co=six if i==1 else four
    central,lo,hi=[float(row[k]) for k in ['rho','p025','p975']]
    ci=f'{sign(central)}  [{sign(lo)}, {sign(hi)}]'
    group('a_'+row['id'],row['label']+'   ρ = '+ci)
    txt(21,y,row['label'],7.95,bold=False)
    whisker(xA(lo),xA(hi),y,co if i<2 else '#568694',2.65,1.08 if i<2 else .90)
    marker(xA(central),y,kind,3.23 if i<2 else 2.98)
    txt(445,y,ci,8.02,'mid')
    close()
close()
# b, retained antigen groups. The isolated first column shows the full sample.
group('b');panel('b',167.6)
by0,by1=181.7,280.2
def yB(v):return by1-(float(v)+.065)/.23*(by1-by0)
bx0,bx1=48,503
for x,lab,shape in [(160,'Four sources','four'),(252,'Six sources','six')]:
    marker(x,168.5,shape,3.05);txt(x+7.4,168.5,lab,7.95)
line(335,168.5,346.5,168.5,'#808890',.75,[2.5,2]);txt(351,168.5,'Zero correlation',7.95)
txt(11.4,(by0+by1)/2,'Spearman ρ with AbELA-Q',7.83,'mid',False,INK,-90)
rect(bx0,by0,35.7,by1-by0,light)
for val in [-.05,0,.05,.10,.15]:
    y=yB(val)
    line(bx0,y,bx1,y,'#858F98' if val==0 else grid,.68 if val==0 else .43, [2.5,2] if val==0 else None)
    line(bx0-2.6,y,bx0,y,axis,.52)
    txt(bx0-5.7,y,'0' if val==0 else ('%.2f'%val).replace('-','−'),7.35,'right',col=gray)
line(bx0,by0,bx0,by1,axis,.57);line(bx0,by1,bx1,by1,axis,.57)
for i,row in enumerate(B):
    u=float(row['four_rho']);vv=float(row['six_rho'])
    x=65.75 if i==0 else 101.9+(i-1)*29.785
    lab=row['omitted_group']
    group('b_'+lab,('All 14 groups' if not i else 'Omit '+lab)+'   Four sources '+sign(u)+'   Six sources '+sign(vv))
    line(x,yB(u),x,yB(vv),'#AEBAC1',.88)
    marker(x,yB(u),'four',3.14);marker(x,yB(vv),'six',2.95)
    txt(x,by1+8.1,lab,7.52,'mid',bold=(i==0))
    close()
txt((bx0+bx1)/2,301.25,'Omitted AbELA-Q antigen group',8.22,'mid')
close()
# c, sorted by mean test-fold Spearman rho (descending). Identical rank axes.
group('c');panel('c',320.6)
circle(144,321.4,2.62,rcolor);txt(150.4,321.4,'Observed rank',7.95)
whisker(239,259,321.4,band,2.5,1.05);txt(265.5,321.4,'95% bootstrap rank interval',7.95)
for col in range(2):
    group('c_'+('left' if col==0 else 'right'))
    x0=20.8+col*248.2
    xlo=x0+106.7; xhi=x0+229.6
    def xC(v):return xlo+(float(v)-1)*(xhi-xlo)/41
    ytop=344.8;yend=575.75
    txt(x0+6.1,337.65,'Rank',7.18,'mid',True)
    txt(x0+20.25,337.65,'Model or baseline',7.22,'left',True)
    txt((xlo+xhi)/2,337.65,'AbELA-Q rank',7.22,'mid',True)
    line(x0-2,ytop-1.0,xhi+3,ytop-1.0,grid,.52)
    for vv in [1,10,20,30,42]:
        x=xC(vv)
        line(x,ytop+1.0,x,yend,grid,.45)
        line(x,yend,x,yend+2.4,axis,.48)
        txt(x,yend+8.15,str(vv),7.3,'mid',col=gray)
    for i,row in enumerate(C[col*21:(col+1)*21]):
        j=int(row['rank']);y=351.25+i*10.85
        if i in (7,14):line(x0-1.9,y-5.43,xhi+3,y-5.43,'#E0E5E7',.49)
        lo,hi=row['p025'],row['p975']
        tip=f"{row['entry']}   Rank {j}   95% interval {display(lo)}–{display(hi)}   Mean test-fold ρ = {sign(row['mean_test_fold_rho'])}"
        group('c_rank_'+str(j),tip)
        txt(x0+10.9,y,str(j),7.33,'right',col=gray)
        txt(x0+20.25,y,row['entry'],7.32,col=INK)
        whisker(xC(lo),xC(hi),y,band,1.92,.83)
        circle(xC(j),y,2.27,rcolor,WHITE,.32)
        close()
    line(xlo-3,yend,xhi+3,yend,axis,.54)
    txt((xlo+xhi)/2,596.25,'Rank (1 = best)',7.82,'mid')
    close()
close()
svg.append('</svg>')
pdf.showPage();pdf.save()
(root/(base+'.svg')).write_text('\n'.join(svg)+'\n')
print('PDF and SVG created from',len(A),len(B),len(C),'rows.')

