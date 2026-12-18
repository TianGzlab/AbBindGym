"""Render panel 4b and replace its drawing commands in a separate copy of Figure 4.
The old 4b is removed, not covered. The other panels are retained as vector content.
"""
from pathlib import Path
import csv,io,json,hashlib
import numpy as np
from pypdf import PdfReader,PdfWriter
from pypdf.generic import DecodedStreamObject
import pypdfium2 as pf
from PIL import Image
import pdfplumber
import os,sys
HERE=Path(__file__).resolve().parent
OUT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE/'build'
from analyse import DATA
BASE=DATA/'Figure_4_template.pdf'
def load(filename):
    with (OUT/filename).open(encoding="utf-8") as f:
        return list(csv.DictReader(f,delimiter="\t"))
def sha(data):
    return hashlib.sha256(data).hexdigest()
def figure_4b(records,rho,ci4,ci6, letter=True):
    """Vector figure in the dimensions of the manuscript panel."""
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.colors import HexColor
    fontfiles=[('/System/Library/Fonts/Supplemental/Arial.ttf','/System/Library/Fonts/Supplemental/Arial Bold.ttf'),
        ('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf'),
        ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')]
    for folder in (os.getenv('ABBINDGYM_FONTS'), 'C:/Windows/Fonts', '/usr/share/fonts/truetype/msttcorefonts'):
        if folder:
            fontfiles[:0]=[(str(Path(folder)/a),str(Path(folder)/b)) for a,b in [('Arial.ttf','Arial Bold.ttf'),('arial.ttf','arialbd.ttf'),('Arial.ttf','Arial_Bold.ttf')]]
    f,b=next((f,b) for f,b in fontfiles if Path(f).exists() and Path(b).exists())
    pdfmetrics.registerFont(TTFont('Plot',f))
    pdfmetrics.registerFont(TTFont('Plot-Bold',b))
    W,H=228.,199.
    sink=io.BytesIO()
    p=Canvas(sink,pagesize=(W,H),pageCompression=1,invariant=1)
    p.setTitle('AbBindGym | Figure 4b | Four-source public score and AbELA-Q')
    p.setAuthor('AbBindGym')
    def txt(x,y,t,size=6.4,b=False,align='center',angle=0,color='#17191B'):
        face='Plot-Bold' if b else 'Plot'
        w=pdfmetrics.stringWidth(t,face,size)
        anchor={'center':-.5,'left':0,'right':-1}[align]*w
        if not angle:assert x+anchor>=0 and x+anchor+w<W,(t,x,w)
        p.saveState()
        p.setFont(face,size)
        p.setFillColor(HexColor(color))
        p.translate(x,H-y)
        p.rotate(angle)
        p.drawString(anchor,0,t)
        p.restoreState()
    def line(x1,y1,x2,y2,lw=.5,col='#202326'):
        p.setLineWidth(lw);p.setStrokeColor(HexColor(col));p.line(x1,H-y1,x2,H-y2)
    def project(x,y):
        return 47.05+164.04*x,90.93-275.1*y
    if letter:txt(3.0,10.45,'b',9.9,True,'left')
    line(35.24,90.93,222.9,90.93,.38,'#BEBEBE')
    line(35.24,16.65,35.24,137.71,.68)
    line(35.24,137.71,222.9,137.71,.68)
    for i in range(-1,3):
        y=project(0,i/10)[1]
        line(33.25,y,35.24,y,.54)
        txt(31.5,y+2.2,f'{i/10:.1f}'.replace('-','−'),6.35,align='right')
    for i,t in enumerate(['0','0.25','0.50','0.75','1']):
        x=project(i/4,0)[0]
        line(x,137.71,x,139.7,.54)
        txt(x,146.4,t,6.35)
    txt(16.5,77.55,'AbELA-Q mean fold Spearman ρ',7.05,angle=90)
    txt(129.07,155.8,'Mean rank score on HER2, SAbDab, PPB and SKEMPI',6.90)
    colors={'Antibody-Specific':'#5FAE95','Autoregressive':'#9DBA63','Baseline':'#A6A6A6','Masked LM':'#8E87C6','Other':'#7A7A7A','Structure-Aware':'#D58A72','T5-Based':'#D97CB0'}
    anns={'SaProt-650M (PDB)':(94.,24.3,93.,25.8),'ESM2-3B':(154.,32.3,162.,34.1),
          'ProtT5-XL':(204.4,48.7,201.0,50.2),'ProGen2 BFD90':(192.,109.7,192.,103.8)}
    assert len(records)==42
    for row in sorted(records,key=lambda k:k['model'] in anns):
        x,y=project(row['four_score'],row['AbELA-Q_mean_rho'])
        name=row['model'];key=row['category']
        hot=name in anns
        if hot:
            xt,yt,xe,ye=anns[name]
            line(x,y,xe,ye,.38,'#55585C')
            txt(xt,yt,name,6.26)
        p.saveState()
        p.setStrokeColor(HexColor('#273443' if hot else '#FFFFFF'))
        p.setFillColor(HexColor(colors[key]))
        p.setLineWidth(.5 if hot else .37)
        if not hot:p.setFillAlpha(.89)
        z=2.68 if hot else 2.1
        if key=='Baseline':
            z=2.7
            path=p.beginPath();path.moveTo(x-z,H-y)
            path.lineTo(x,H-y+z);path.lineTo(x+z,H-y);path.lineTo(x,H-y-z);path.close()
            p.drawPath(path,fill=1,stroke=1)
        else:
            p.circle(x,H-y,z,stroke=1,fill=1)
        p.restoreState()
    col1,col2,col3=21.,121.,165.
    for x,t in [(col1,'Public sources'),(col2,'Spearman ρ'),(col3,'95% interval')]:
        txt(x,171.8,t,6.25,True,'left')
    for n,cap,ci,y in [(4,'HER2, SAbDab, PPB, SKEMPI',ci4,182.4),(6,'All six sources',ci6,193.)]:
        txt(col1,y,cap,6.2,False,'left')
        txt(col2,y,f'{rho[n]:+.3f}'.replace('-','−'),6.2,False,'left')
        name=f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'.replace('-','−')
        txt(col3,y,name,6.2,False,'left')
    p.showPage();p.save()
    return sink.getvalue()

def render(data,scale):
    doc=pf.PdfDocument(data)
    assert len(doc)==1
    page=doc[0]
    image=page.render(scale=scale).to_pil().convert('RGB').copy()
    page.close();doc.close()
    return image

def build():
    results=load("4b_model_scores.tsv")
    iv=load("4b_interval.tsv")
    assert len(results)==len({x['model_key'] for x in results})==42
    assert all(int(x['valid'])==1998 for x in iv) and [x['n_sources'] for x in iv]==['4','6']
    rho={int(row['n_sources']):float(row['rho']) for row in iv}
    cis={int(row['n_sources']):[float(row['low']),float(row['high'])] for row in iv}
    records=[dict(model=row['display_name'],category=row['category'],four_score=float(row['public_score']),
                  **{'AbELA-Q_mean_rho':float(row['AbELA-Q'])}) for row in results]
    assert all(0<=p['four_score']<=1 and -.15<=p['AbELA-Q_mean_rho']<=.25 for p in records)
    assert records[0]['model']=='ProtT5-XL'
    standalone=figure_4b(records,rho,cis[4],cis[6])
    panel=figure_4b(records,rho,cis[4],cis[6],letter=False)
    base=BASE.read_bytes()
    if sha(base)!='f9ae4ff7495106c4f8edf4d38cd1f9ec76cc3f37ea39d9a95bba99128f808622':
        raise ValueError('The base figure changed. Recheck panel coordinates before rendering.')
    src=PdfReader(io.BytesIO(base))
    assert len(src.pages)==1
    writer=PdfWriter()
    page=writer.add_page(src.pages[0])
    ops=page.get_contents().get_data()
    # This source writes the panel text/points between the following two clips.
    # Panel letters are already present in the common label layer.
    marker1=b'Q q\n280.371 14.617 243.34 164.43 re W n'
    marker2=b'Q q\n10.578 238.32 243.34 163.211 re W n'
    assert ops.count(marker1)==ops.count(marker2)==1
    first,last=ops.index(marker1),ops.index(marker2)
    assert first<last
    new=DecodedStreamObject()
    new.set_data(ops[:first]+ops[last:])
    page.replace_contents(new)
    scale=211.086/(222.90-35.24)
    dx=308.641-35.24*scale
    dy=406-17.61-(199-16.65)*scale
    inserted=PdfReader(io.BytesIO(panel))
    page.merge_transformed_page(inserted.pages[0],(scale,0,0,scale,dx,dy),expand=False)
    page.compress_content_streams()
    writer.add_metadata({'/Title':'AbBindGym | Figure 4 | Four-source public ranking','/Author':'AbBindGym'})
    merged_target=io.BytesIO()
    writer.write(merged_target)
    merged=merged_target.getvalue()
    with pdfplumber.open(io.BytesIO(merged)) as doc:
        p=doc.pages[0]
        area=p.crop((278,11,529,222))
        t=area.extract_text()
        assert p.width==529 and p.height==406
        assert all(k in t for k in ('SKEMPI','ProtT5-XL','ESM2-3B','ProGen2 BFD90','SaProt-650M (PDB)','+0.068','−0.249','+0.407','+0.009','−0.281','+0.390')),t
        assert all(k not in t for k in ('+0.032','−0.291','+0.433','Pending'))
        shapes=[x for x in area.curves if x['fill'] and x['stroke']]
        assert len(shapes)==42,len(shapes)
        n_diamonds=sum(1 for x in shapes if any(op[0]=='l' for op in x.get('path',[])))
        assert n_diamonds==2,n_diamonds
        assert len([z for z in shapes if z['width']>5.7 and not any(op[0]=='l' for op in z.get('path',[]))])==4
        observed=np.array([[(s['x0']+s['x1'])/2,(s['top']+s['bottom'])/2] for s in shapes])
        expected=np.array([[dx+scale*(47.05+164.04*z['four_score']),
                        406-dy-scale*(199-90.93+275.1*z['AbELA-Q_mean_rho'])] for z in records])
        dists=np.linalg.norm(observed[:,None,:]-expected[None,:,:],axis=2)
        assert len(set(dists.argmin(axis=0)))==42 and dists.min(axis=0).max()<.001
    px=5
    orig=render(base,px)
    image=render(merged,px)
    diff=np.any(np.asarray(orig)!=np.asarray(image),axis=2)
    ry,rx=np.where(diff)
    diffbox=[float(rx.min()/px),float(ry.min()/px),float(rx.max()/px),float(ry.max()/px)]
    diff[11*px:222*px,278*px:]=False
    extra=int(diff.sum())
    assert extra==0,(extra,diffbox)
    (OUT/'Figure_4b.pdf').write_bytes(standalone)
    (OUT/'Figure_4.pdf').write_bytes(merged)
    render(standalone,5).save(OUT/'Figure_4b_preview.png',dpi=(360,360))
    checks=dict(input_pdf_sha256=sha(base),figure_sha256=sha(merged),panel_sha256=sha(standalone),
                points=len(shapes),diamonds=n_diamonds,labels=4,max_point_error_pt=float(dists.min(axis=0).max()),
                render_dpi=72*px,changed_region_xyxy_from_top_left_pt=diffbox,changed_pixels_outside_4b=extra,
                original_4b_content_removed=True)
    (OUT/'figure_check.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(checks)
if __name__=='__main__':
    build()
