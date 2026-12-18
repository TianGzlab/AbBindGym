"""Single-page Supplementary Figure S2. All labels are set at the final aspect ratio.
a,b,e,f,g,h use saved summaries. For c,d only the marks from the archived PDFs
are used, at uniform scale with the original tick positions. No results are recomputed.
Usage: python -B code/s2.py NEW_FILE.pdf
"""
import csv, json, os, math, re, sys
from io import BytesIO
from pathlib import Path
from hashlib import sha256
from pypdf import PdfReader,PdfWriter
from pypdf.generic import NameObject,DictionaryObject,NumberObject,DecodedStreamObject
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as M
from reportlab.pdfbase.ttfonts import TTFont

def codes(inputs):
    here=inputs/'data/supplementary'
    def read(name):
        with (here/name).open(encoding='utf-8-sig',newline='')as f:
            return list(csv.DictReader(f,delimiter='\t'))
    grid={}
    def add(panel,k,r,n):
        mode={'mode0_dms':0,'mode1_dms':1}[panel]
        assert (mode,k)not in grid and int(float(n))==float(n)
        grid[mode,k]=(format(float(r),'.3f'),str(int(float(n))))
    for row in read('S2e_coverage_change.tsv'):
        assert int(row['models'])==37
        add(row['panel'],'A0',row['rho'],row['max_move'])
    for row in read('S2e_weighting.tsv'):
        if row['panel'] in ['mode0_dms','mode1_dms'] and int(row['n_models'])==37:
            add(row['panel'],row['scheme'],row['rank_spearman'],row['max_rank_move'])
    assert len(grid)==8
    return {k:grid[0,k]+grid[1,k] for k in ['A0','B','C','D']}


def draw(inputs,path):
    W,H=529,629
    fontdir=Path(os.environ.get('FIG_FONT_DIR','/System/Library/Fonts/Supplemental'))
    for name,f in [('ax','Arial'),('strong','Arial Bold')]:
        M.registerFont(TTFont(name,str(fontdir/(f+'.ttf'))))
    buf=BytesIO()
    c=Canvas(buf,pagesize=(W,H),invariant=1,pageCompression=1)
    ink='#18242C';grey='#324451';faint='#D8E2E6';axis='#6D7F89'
    left,right=4.5,269.0
    cm='#000000'
    def t(x,y,s,pt=8.55,align='L',bold=False,col=ink,maxw=W):
        ft='strong'if bold else 'ax'
        assert M.stringWidth(s,ft,pt) <= maxw+.001,(s,maxw,M.stringWidth(s,ft,pt))
        c.setFillColor(HexColor(col));c.setFont(ft,pt)
        {'L':c.drawString,'C':c.drawCentredString,'R':c.drawRightString}[align](x,H-y,s)
    def line(x,y,u,v,col=faint,lw=.42):
        c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.line(x,H-y,u,H-v)
    def box(x,y,w,h,col):
        c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
    def circle(x,y,r,co,edge=None):
        c.setFillColor(HexColor(co))
        if edge:c.setStrokeColor(HexColor(edge));c.setLineWidth(.35)
        c.circle(x,H-y,r,stroke=int(edge is not None),fill=1)
    def diamond(x,y,r,edge):
        p=c.beginPath();p.moveTo(x-r,H-y);p.lineTo(x,H-y-r)
        p.lineTo(x+r,H-y);p.lineTo(x,H-y+r);p.close()
        c.setFillColor(HexColor('#FFFFFF'));c.setStrokeColor(HexColor(edge))
        c.setLineWidth(.85);c.setLineJoin(1);c.drawPath(p,stroke=1,fill=1)
    def tag(x,y,label):t(x,y,label,12,bold=True,col=cm)
    def tick(x,y,s):
        line(x,y,x,y+2.35,axis,.5)
        t(x,y+11.55,str(s).replace('-','−'),8.2,'C')
    def file(name,sep='\t'):
        with (inputs/'data'/name).open(encoding='utf-8-sig',newline='')as fp:
            return list(csv.DictReader(fp,delimiter=sep))
    ds=['BindingGYM','ABBind','AbDesign','SKEMPI']
    labels=['BindingGYM','AB-Bind','AbDesign','SKEMPI']
    colors={r['label']:r['hex'] for r in file('palette.tsv') if r['role']=='dataset'}
    def pretty(x):
        return f'{int(x):,}'
    # a/b retain a linear axis and a logarithmic axis respectively.
    counts={r['Dataset']:r for r in file('supplementary/fig2a_dataset_statistics.csv',',')}
    for tagtxt,origin,title in [('a',left,'Experimental units'),('b',right,'Mutation-level records')]:
        x0=origin+55;axend=origin+249
        tag(origin,13.5,tagtxt)
        t((x0+axend)/2,13.1,title,9.4,'C',True)
        for j,name in enumerate(ds):
            y=26+14*j
            t(x0-4.2,y+2.94,labels[j],8.6,'R',maxw=50)
            if tagtxt=='a':
                n=int(counts[name]['N_complexes'])
                x=x0+(axend-x0)*n/60
                box(x0,y-4.15,x-x0,8.3,colors[name]);gap=3.1
            else:
                n=int(counts[name]['N_rows'])
                x=x0+54*(math.log10(n)-2)
                line(x0,y,x,y,colors[name],.98);circle(x,y,3.45,colors[name]);gap=5
            t(x+gap,y+2.95,pretty(n),8.6)
        line(x0,19.8,x0,77,axis,.56);line(x0,77,axend,77,axis,.56)
        if tagtxt=='a':
            for v in [0,20,40,60]:tick(x0+(axend-x0)*v/60,77,str(v))
        else:
            # Written as full counts to avoid tiny superscript glyphs.
            for k in range(4):tick(x0+54*k,77,pretty(10**(2+k)))

    # Archived vectors contain the entire curves, lines, markers and clipping arrow.
    # No old PDF text is imported. Text is set in regular-width Arial using the
    # tick coordinates from the original plots. All transforms have sx == sy.
    forms=[]
    def raw(name,digest):
        f=inputs/'submitted'/name
        assert sha256(f.read_bytes()).hexdigest()==digest
        pg=PdfReader(f).pages[0]
        return pg,pg.get_contents().get_data().splitlines(True)
    def place(tag_name,pg,stream,s,tx,ty):
        assert stream.split().count(b'q')==stream.split().count(b'Q') and b'BT'not in stream
        forms.append((tag_name,pg,stream,s,tx,ty))
    def get_x(l):return float(l.split()[0])/10
    tag(left,107,'c');tag(right,107,'d')
    pc,lines=raw('fig2a_raw_score_distributions.pdf','71c573d1340d8116ce37873c17a283077d25fdf7f6c28c76efa66b3acc043d51')
    bounds=[12,780,1551,2356,3127]
    ticks=[l for l in lines[3127:]if re.match(rb'^[\d.]+ [\d.]+ m\s*$',l)]
    tc=[ticks[15:18],ticks[10:15],ticks[5:10],ticks[0:5]]
    assert [len(k)for k in tc]==[3,5,5,5]
    s=.99;dx=4.8
    for j,name in enumerate(labels):
        base=146.0+49*j
        a,b=bounds[j:j+2]
        stream=b''.join([lines[0],b'1 1 1 rg 1 J 1 j\n',*lines[a:b],b'Q\n'])
        edge_y=float(lines[a+1].split()[1])/10
        place('/C'+str(j+1),pc,stream,s,dx,H-base-s*edge_y)
        t(9.0,base-25.4,name,8.6)
        for tickline,n in zip(tc[j],[0,5,10]if j==0 else [-6,-4,-2,0,2]):
            tick(dx+s*get_x(tickline),base,n)
    t(124,320.4,'Raw score',9.0,'C')
    pd,lines=raw('fig2a_within_dataset_heterogeneity.pdf','8e80fa56fa9fbfa489348c151e76f7f92aee067bef285d0f5285d2ca1d0e44d9')
    s=.925;dx=253.9;baseline=293.
    stream=b''.join([lines[0],lines[1],*lines[6:81],*lines[90:966],b'Q\n'])
    place('/D',pd,stream,s,dx,H-baseline-s*63.5512)
    def X(x):return dx+s*x
    groups=[(977,981,[0,1,2,3]),(1001,1005,[-6,-4,-2,0]),(1025,1029,[-2,0,2]),(1046,1050,[-4,-2,0,2])]
    for j,(i,k,values)in enumerate(groups):
        x1=X(get_x(lines[i]));x2=X(get_x(lines[i+1]))
        line(x1,baseline,x2,baseline,axis,.58)
        t((x1+x2)/2,120.6,labels[j],8.6,'C',maxw=x2-x1-2)
        for m,n in enumerate(values):
            tick(X(get_x(lines[k+m*3])),baseline,n)
    # The annotated point retains its original position above the axis limit.
    # Move its label into empty space so it does not hide a mark or cross an axis.
    bx=X(75.227); by=baseline-(96.3551-63.5512)*s
    inkblue='#22536A'
    box(271,by-36.4,56.0,20.4,'#FFFFFF')
    t(299.3,by-28.4,'CD19-FMC63*',8.2,'C',col=inkblue)
    t(299.3,by-18.2,'(7.8)',8.2,'C',col=inkblue)
    line(304.,by-14.4,bx-2.1,by-3.8,inkblue,.45)
    c.saveState();c.translate(259.4,H-210.0);c.rotate(90)
    c.setFont('ax',8.9);c.setFillColor(HexColor(ink));c.drawCentredString(0,0,'Complexes');c.restoreState()
    t(397,320.4,'DMS score (raw)',9,'C')
    t(352,107,'N mutations',8.3)
    for x,dia,n in zip([407,434,466,493],[3.43,4.5,5.316,6.008],['10','100','1k','10k']):
        circle(x,104.23,.5*s*dia,'#35434C');t(x+5.7,107,n,8.25)

    # e: two group headers and four rows. The table is independent of f.
    tag(left,342,'e');tag(right,342,'f')
    x,y,cw,rh=101,362,39.3,26.5
    t(6,357,'Ranking vs A',8.35,bold=True,col=grey)
    for j,name in enumerate(('Full Sequence','Local Mutation')):
        t(x+(2*j+1)*cw,342,name,8.5,'C',True,grey,2*cw-2)
        line(x+2*j*cw+1,345.1,x+(2*j+2)*cw-1,345.1,axis,.5)
    for i,name in enumerate(['Rank ρ','Max. shift']*2):
        t(x+(i+.5)*cw,357,name,8.2,'C',False,grey,cw-.2)
    row_text=[('Model-specific vs','shared units'),('Dataset mean,','unit-count weight'),
              ('Unit z-score,','equal datasets'),('Unit z-score,','equal units')]
    for row,((key,items),(l1,l2)) in enumerate(zip(codes(inputs).items(),row_text)):
        top=y+rh*row;mid=top+rh*.5
        line(5,top,x-1,top,faint if row else axis,.43)
        t(5.5,mid+2.58,key,8.4,bold=True)
        t(22,mid-2.1,l1,8.25,maxw=x-23)
        t(22,mid+7.45,l2,8.25,maxw=x-23)
        for i,value in enumerate(items):
            xa=x+cw*i+(.85 if i==2 else .5)
            xb=x+cw*(i+1)-(.85 if i==1 else .5)
            box(xa,top,xb-xa,rh-.9,'#E7EDEE'if not row else '#F4F6F6')
            t(x+(i+.5)*cw,mid+2.8,value,8.85,'C')
    line(5,y+4*rh-1,x-1,y+4*rh-1)

    # f: use the saved horizontal values exactly. Stagger marks only vertically
    # within each class to make tied or very similar values legible.
    classes={'Antibody-Specific':'#5FAE95','Autoregressive':'#9DBA63',
             'Masked LM':'#7E7ACB','Structure-Aware':'#D58A72'}
    cmps=file('supplementary/S2f_checkpoints.tsv')
    series=file('supplementary/S2f_series_means.tsv')
    assert len(cmps)==42 and len(series)==19
    bx=340;ex=523
    def at(v):return bx+(ex-bx)*(float(v)+.027)/.244
    circle(369,339.15,1.9,axis,'#293B45');t(375,342,'Model',8.25)
    diamond(444,339.15,2.8,'#334754');t(451,342,'Series mean',8.25)
    for k in range(5):
        u=at(k*.05)
        line(u,349,u,442,axis if k==0 else faint,.55 if k==0 else .35)
        tick(u,442,f'{k*.05:.2f}')
    for j in (1,2,3,4):line(bx,349+23.25*j,ex,349+23.25*j)
    for j,(category,tint)in enumerate(classes.items()):
        y=349+23.25*(j+.5)
        t(bx-4,y+2.8,category,8.25,'R',maxw=bx-4-right)
        def spread(data,field,distance,locs):
            sol=[]
            for v in sorted(at(row[field]) for row in data if row['Model_Category']==category):
                for dy in locs:
                    if all((v-other)**2+(dy-off)**2>=distance**2 for other,off in sol):break
                else:raise ValueError('No room for marker')
                sol.append((v,dy))
            return sol
        pts=spread(cmps,'Mean_Spearman',3.95,[0,-4.0,4.0])
        marks=spread(series,'mean',5.65,[-2.8,2.9])
        for u,shift in pts:circle(u,y-5.0+shift,1.69,tint,'#34404A')
        for u,shift in marks:diamond(u,y+5.35+shift,2.43,tint)
    t((ex+bx)/2,467,'Mean Spearman ρ',8.85,'C')

    # g/h use regular-width type at native size. The two tables are sorted
    # as in the saved figure. Rotate the header baseline to give long names room.
    shading=json.loads((inputs/'data/S2gh_colours.json').read_text())
    stats=file('S2gh_seven_models.tsv')
    cols=('AbDesign','ABBind','SKEMPI','BindingGYM','mean_rho','rank_sd')
    for name,ctx,origin,title in [('g','full',left,'Full Sequence / Full complex'),
                                  ('h','local',right,'Local Mutation / Mutated chains only')]:
        tag(origin,489,name)
        t(origin+134.5,488.65,title,9.25,'C',True)
        x0=origin+54.9
        widths=[33.25,33.25,33.25,33.25,36.25,31.0]
        edges=[x0+sum(widths[:i])for i in range(7)]
        centers=[(a+b)*.5 for a,b in zip(edges,edges[1:])]
        line(origin+1,493,edges[-1]-.25,493,axis,.58)
        for j,lab in enumerate(['AbDesign','AB-Bind','SKEMPI','BindingGYM','Mean','Rank SD']):
            c.saveState()
            c.translate(centers[j]-12.1,H-526)
            c.rotate(31)
            c.setFillColor(HexColor(ink))
            c.setFont('ax',8.45)
            c.drawString(0,0,lab)
            c.restoreState()
        ys=529;rh=13.6
        order=sorted((r for r in stats if r['context']==ctx),key=lambda r:-float(r['mean_rho']))
        assert len(order)==7
        for i,row in enumerate(order):
            key=row['model'];top=ys+i*rh;mid=top+rh*.5
            t(x0-4.45,mid+2.8,key,8.25,'R',maxw=x0-4.45-origin+.5)
            shade='#D58A72' if key.startswith('ProSST') else '#5F84B8'
            box(x0-2.6,top+.42,1.9,rh-.84,shade)
            for j,col in enumerate(cols):
                val=float(row[col]);digits=3 if j==4 else 2
                value=(f'{val:.2f}' if j==5 else f'{(0 if abs(val)<0.5*10**(-digits) else val):+.{digits}f}')
                box(edges[j]+.47,top+.42,widths[j]-.94,rh-.84,shading[ctx][key][col])
                t(centers[j],mid+2.9,value.replace('-','−'),8.4,'C',maxw=widths[j]-2)
        line(edges[4],ys,edges[4],ys+7*rh,axis,.45)

    c.showPage();c.save()
    writer=PdfWriter()
    page=writer.add_page(PdfReader(BytesIO(buf.getvalue())).pages[0])
    xo=DictionaryObject()
    page['/Resources'][NameObject('/XObject')]=xo
    commands=[]
    for name,source,data,s,u,v in forms:
        obj=DecodedStreamObject();obj.set_data(data)
        resources=DictionaryObject()
        resources[NameObject('/ExtGState')]=source['/Resources']['/ExtGState'].clone(writer)
        obj.update({NameObject('/Type'):NameObject('/XObject'),NameObject('/Subtype'):NameObject('/Form'),
                    NameObject('/FormType'):NumberObject(1),NameObject('/BBox'):source.mediabox,
                    NameObject('/Group'):source['/Group'].clone(writer),NameObject('/Resources'):resources})
        xo[NameObject(name)]=writer._add_object(obj.flate_encode())
        commands.append(f'q {s:.6f} 0 0 {s:.6f} {u:.7f} {v:.7f} cm {name} Do Q\n'.encode())
    out=DecodedStreamObject()
    out.set_data(b''.join(commands)+page.get_contents().get_data())
    page[NameObject('/Contents')]=writer._add_object(out.flate_encode())
    writer.compress_identical_objects(remove_duplicates=True,remove_unreferenced=True)
    writer.add_metadata({'/Title':'Supplementary Figure S2 | a-h'})
    with path.open('xb') as fp:writer.write(fp)
