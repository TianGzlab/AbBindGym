"""Figure 2. Render all five panels or one selected panel.
Coordinates and sizes are PDF points. The same drawing routines and saved
summaries are used for both the full figure and the individual files.
"""
from draw_common import Page, dataset, ink, muted, width, rows as read
import json
from collections import defaultdict
from statistics import mean

# 2c. Divide the original heatmap width equally among the five metrics.
METRICS = ('Spearman', 'AUC', 'MCC', 'NDCG', 'AP')
C_LEFT, C_RIGHT = 74, 264
C_COL_WIDTH = (C_RIGHT - C_LEFT) / len(METRICS)
C_ROW_HEIGHT = 10.31
CD_BODY_BOTTOM = 539.84

# 2e. Set the cell width independently of the row spacing and text sizes.
# Keep the parent grid centred at its previous position. Labels and totals
# follow the edges, so all eleven headers remain aligned with their values.
E_COL_WIDTH = 26.4
E_GRID_CENTRE = 283.05
E_ROW_HEIGHT = 9.40
E_TOP = 616.5
E_KEY = E_TOP + 4 * E_ROW_HEIGHT + 9.8
HEIGHT = E_KEY + 8.5

# Origin and size of each sheet, measured from the top left. Panels a
# and b each get a copy of the common colour keys, placed directly below.
SHEETS = {
    None: (0, 0, 529, HEIGHT),
    'a': (0, 0, 529, 217), 'b': (0, 0, 529, 217),
    'c': (0, 384, 271, 194), 'd': (272, 384, 257, 194),
    'e': (0, 578, 529, HEIGHT - 578),
}

def draw_ab(p,inputs,ids=('2a','2b')):
    # This JSON preserves every original fill, including the Lab ramp, and both
    # original model orders. Check the orders and masks against the score export.
    spec=json.loads((inputs/'data/2ab_artwork.json').read_text())
    scores=read(inputs,'results/2ab_overview.tsv')
    cats={r['model']:r['category']for r in read(inputs,'data/model_order.tsv')}
    ds=spec['datasets']
    pal=spec['palette']
    for index, id in enumerate(ids):
        y = 10 + 167 * index
        group=defaultdict(lambda:defaultdict(list)); have=set()
        for r in scores:
            if r['panel']!=id:continue
            group[r['model']][r['dataset']].append(float(r['spearman']))
            have.add((r['model'],ds.index(r['dataset'])*2+int(r['protocol']=='masked')))
        key={m:mean(mean(v) for v in sets.values())for m,sets in group.items()}
        names=spec[id]['models']
        assert names==sorted(cats,key=lambda m:(-key.get(m,-100),m))
        assert all(len(sets)==4 for sets in group.values())
        assert len(have)==(256 if id=='2a' else 264)
        p.tag(5,y,id[-1])
        left,step=91,432/45
        p.text(left,y,'Full Sequence' if id=='2a' else 'Local Mutation',9.1,bold=True)
        from draw_common import hx
        p.cv.setStrokeColor(hx('#B2BDC4'))
        p.cv.setLineWidth(.7)
        p.text(474,y,'×',10.1,'c',c='#7D8C93')
        p.text(482,y,'No score',8.25)
        ys=[y+16+i*20.3+k*9.3 for i in range(4) for k in range(2)]
        for i,name in enumerate(ds):
            p.text(51,(ys[2*i]+ys[2*i+1])/2,dataset(name),8.1,'r',mw=47)
            for k,lab in enumerate(['WT / IF','Masked']):
                p.text(85.7,ys[2*i+k],lab,8.05,'r',c=muted,mw=31)
            if i<3:
                gy=(ys[2*i+1]+ys[2*i+2])/2
                p.line(6,gy,523,gy,'#DDE3E5',.44)
        for col,m in enumerate(names):
            x=left+step*(col+.5)
            p.rect(x-step/2+.35,y+7.9,step-.70,2.7,pal[cats[m]])
            p.text(x,ys[-1]+7.15,spec['model_labels'][m],8.05,'r',angle=73)
            for row,yy in enumerate(ys):
                color=spec[id]['fill'][row][col]
                assert (color is not None)==((m,row)in have)
                if color:p.dot(x,yy,3.18,color,'#9EA9B0',.43)
                else:p.text(x,yy,'×',8.5,'c',c='#97A2A8')
    # Keep the six class labels and the common scale separate from both axes.
    p.cv.saveState()
    p.cv.translate(0, 167 * (2 - len(ids)))
    p.line(6,337,523,337,'#CCD6DB')
    p.text(95,347,'Mean Spearman ρ',8.55,'c',True)
    p.ramp(21,356,148,spec['ribbon'],6.3)
    for x,s in zip((21,95,169),('−0.4','0','+0.4')):p.text(x,372,s,8.1,'c')
    p.line(191,343,191,378,'#D2DADE')
    p.text(356.7,347,'Model category',8.55,'c',True)
    for i,(word,col) in enumerate(pal.items()):
        xx=[221,333,439][i%3];yy=359.2+12.8*(i//3)
        p.rect(xx,yy-3.4,6.8,6.8,col)
        p.text(xx+10.5,yy,word,8.23)
    if len(ids)==2: p.line(6,384,523,384,'#CCD6DB')
    p.cv.restoreState()

def heat_key(p,centre,title,grad,ticks,w=78):
    p.text(centre,550,title,8.28,'c')
    p.ramp(centre-w/2,556.8,w,grad,4.4)
    for k,v in enumerate(ticks):p.text(centre+w*(k-1)/2,568.6,v,8.05,'c')

def draw_c(p, inputs):
    models = read(inputs,'data/2c_metric_means.csv')
    assert [int(r['rank'])for r in models]==[1,2,3,4,5,6,7,39,40,41,42]
    def colour(t,stops):
        assert -1e-12<=t<=1+1e-12
        v=t*(len(stops)-1);i=min(int(v),len(stops)-2);u=v-i
        a,b=stops[i:i+2]
        return '#'+''.join('%02X'%round((1-u)*int(a[k:k+2],16)+u*int(b[k:k+2],16))for k in (1,3,5))
    metrics = METRICS
    classes=json.loads((inputs/'data/2ab_artwork.json').read_text())['palette']
    div=['#7093C0','#B6CADF','#F4F5F3','#E7BDA7','#D18468']
    seq=['#F5F5F3','#F0DBD0','#E8C1AC','#DA9D82','#CA795F']
    p.tag(5,397,'c')
    xs = [C_LEFT + j * C_COL_WIDTH for j in range(len(metrics) + 1)]
    ct = [x + C_COL_WIDTH / 2 for x in xs[:-1]]
    top, high = 404, C_ROW_HEIGHT
    for x,k in zip(ct,['ρ',*metrics[1:]]):p.text(x,397,k,8.45,'c')
    for i,row in enumerate(models):
        yc=top+(i+.5)*high
        p.text(xs[0]-6.05,yc,row['short'],8.12,'r',mw=63.1)
        p.rect(xs[0]-3.5,top+i*high+.32,2.5,high-.64,classes[row['category']])
        for j,m in enumerate(metrics):
            val=float(row[m]);shade=colour((val+.2)/.4,div)if j in (0,2)else colour(val,seq)
            p.tile(xs[j],top+i*high,xs[j+1]-xs[j],high,shade)
            p.text(ct[j],yc,f'{val:.2f}'.replace('-','−'),8.4,'c',mw=xs[j+1]-xs[j]-2.1)
    # One reference row. Only the long ranges need two lines. The first
    # line ends with the en dash, so the second cannot read as a negative.
    ry = top + len(models) * high + 1.55
    rh = CD_BODY_BOTTOM - ry
    p.rect(6,ry,xs[-1]-.28-6,rh,'#EBF0F3')
    p.line(6,ry,xs[-1]-.28,ry,'#B7C6CD',.54)
    for x in xs[:-1]:p.line(x,ry+.38,x,ry+rh,'#FFFFFF',.7)
    p.text(xs[0]-6.05,ry+.5*rh,'Random',8.16,'r',True)
    for j,m in enumerate(metrics):
        v=[float(row['random_'+m])for row in models]
        low,highval=min(v),max(v)
        centre = ry + rh / 2
        if low == highval:
            p.text(ct[j], centre, f'{low:.2f}', 8.4, 'c')
        else:
            fs = 8.17
            dash = width('–', fs)
            x = ct[j] - dash / 4
            p.text(x + dash / 2, centre - 4.83, f'{low:.4f}–', fs, 'c', mw=C_COL_WIDTH-5)
            p.text(x, centre + 4.83, f'{highval:.4f}', fs, 'c', mw=C_COL_WIDTH-5)
    heat_key(p,70,'ρ and MCC',[colour(i/89,div) for i in range(90)],['−0.2','0','0.2'])
    heat_key(p,198,'AUC, NDCG and AP',[colour(i/89,seq) for i in range(90)],['0','0.5','1'])

def draw_d(p, inputs):
    p.tag(277,397,'d')
    key=json.loads((inputs/'data/2d_colour_key.json').read_text())
    tiles=key['tile']
    colnames=list(next(iter(tiles.values())))
    delta={(r['dataset'],r['model']):float(r['delta_full_minus_local'])
           for r in read(inputs,'data/structure_by_dataset.tsv')}
    assert len(delta)==28 and len(colnames)==7
    def signed(x):
        # Retain the current figure's two-decimal display convention for rounded zero.
        return f'{(0.0 if abs(x)<0.005 else x):+.2f}'
    drows=[['AB-Bind' if ds=='ABBind' else ds]+[signed(delta[ds,name]) for name in colnames] for ds in tiles]
    dshades=[[tiles[ds][name] for name in colnames] for ds in tiles]
    dcats=['#D58A72']*3+['#5F84B8']*4
    dkey=key['legend']
    
    # d occupies a separate column. Each header has its own full-width label.
    dx=334;dw=27;dy=449;dh=(CD_BODY_BOTTOM-dy)/4
    for j,name in enumerate(colnames):
        x=dx+(j+.5)*dw
        p.text(x-5.7,439.8,name,8.35,angle=60)
        p.rect(dx+j*dw+.36,445.2,dw-.72,2.7,dcats[j])
    for i,(ds,*scores)in enumerate(drows):
        yy=dy+dh*(i+.5)
        p.text(dx-5,yy,ds,8.35,'r',mw=52)
        for j,value in enumerate(scores):
            p.tile(dx+j*dw,dy+i*dh,dw,dh,dshades[i][j])
            fs=8.83
            if ds=='BindingGYM' and colnames[j] in ('ProSST-2048','ESM-IF1'):
                value=f'{delta[ds,colnames[j]]:+.3f}'
                fs=7.95
            p.text(dx+(j+.5)*dw,yy,value.replace('-','−'),fs,'c',mw=dw-2.4)
    heat_key(p,dx+3.5*dw,'Δρ (full − local)',dkey,['−0.25','0.00','0.25'],108)

def draw_e(p, inputs):
    # 2e: preserve the 44 counts and the recorded random-comparison categories.
    names=['ProGen2 Large','IgT5','AntiFold','SaProt-1.3B (AF2)']
    screen=read(inputs,'data/screening_by_readout.tsv')
    def table(model):
        return sorted([r for r in screen if r['dataset']=='AbDesign' and r['model']==model],
                      key=lambda r:int(r['readout_order']))
    parents=[r['label']for r in table(names[0])]
    nparents=[r['candidates'] for r in table(names[0])]
    ekeys=['#F5F5F5','#F2D8CF','#CC7B61']
    shades=dict(zip(['Below mean','Above mean','Above upper limit'],ekeys))
    ecats=['#9DBA63','#5FAE95','#5F84B8','#D58A72']
    erows=[];eshades=[]
    for name in names:
        cells=table(name)
        assert len(cells)==11 and [r['label'] for r in cells]==parents
        assert [r['candidates'] for r in cells]==nparents
        hits=[int(r['hits']) for r in cells]
        quota=[int(r['quota']) for r in cells]
        erows.append([name]+[f'{k}/{n}' for k,n in zip(hits,quota)]+[f'{sum(hits)}/{sum(quota)}'])
        eshades.append([shades[r['comparison']]for r in cells])
    assert [r[-1]for r in erows]==['8/45','6/45','5/45','4/45']
    p.tag(5,589,'e')
    ew, eh, ey = E_COL_WIDTH, E_ROW_HEIGHT, E_TOP
    ex = E_GRID_CENTRE - len(parents) * ew / 2
    ee = ex + len(parents) * ew
    et = ee + 25.9
    p.text((ex+ee)/2,587.9,'AbDesign parents',8.7,'c',True)
    p.rect(ex,594.05,ee-ex,1.18,'#E2B4AB')
    for j,(name,np)in enumerate(zip(parents,nparents)):
        x=ex+(j+.5)*ew
        p.text(x,600.8,name,8.23,'c',mw=ew-2)
        p.text(x,611,np,8.1,'c',c=muted)
    p.text(ex-6.2,611,'Candidates (N)',8.1,'r',c=muted)
    p.text(et,606,'Total hits',8.4,'c')
    for i,row in enumerate(erows):
        yy=ey+eh*(i+.5)
        p.text(ex-6.2,yy,row[0],8.38,'r',mw=ex-12)
        p.rect(ex-3.5,ey+i*eh+.32,2.5,eh-.64,ecats[i])
        for j,v in enumerate(row[1:12]):
            shade=eshades[i][j]
            p.tile(ex+j*ew,ey+i*eh,ew,eh,shade)
            p.text(ex+(j+.5)*ew,yy,v,8.53,'c',bold=(shade==ekeys[2]),c=ink)
        p.text(et,yy,row[12],8.66,'c')
    # Space the three keys evenly across the visible table, including the
    # model labels and total hits. Keep all labels at their original size.
    start = ex - 6.2 - max(width(m, 8.38) for m in names)
    end = et + width('Total hits',8.4) / 2
    title = 'Random reference'
    labels = ['At or below mean','Above mean, within range','Above 95% upper bound']
    lengths = [10.5 + width(l,8.12) for l in labels]
    gap = (end - start - width(title,8.36,True) - sum(lengths)) / len(labels)
    assert gap >= 9
    p.text(start,E_KEY,title,8.36,bold=True)
    x = start + width(title,8.36,True) + gap
    for shade,lab,size in zip(ekeys,labels,lengths):
        p.rect(x,E_KEY-3.4,6.8,6.8,'#A8B5BC')
        p.rect(x+.38,E_KEY-3.02,6.04,6.04,shade)
        p.text(x+10.5,E_KEY,lab,8.12)
        x += size + gap

def draw(inputs, path, panel=None):
    x, y, w, h = SHEETS[panel]
    label = 'Figure 2' + (panel or '')
    p = Page(h, label)
    p.cv.setPageSize((w,h))
    # Translate only. The single-panel pages have no off-page artwork.
    p.cv.translate(-x, y)
    if panel is None:
        draw_ab(p, inputs)
        draw_c(p, inputs)
        draw_d(p, inputs)
        p.line(6,578,523,578,'#CCD6DB')
        draw_e(p, inputs)
    elif panel in ('a', 'b'):
        draw_ab(p, inputs, ['2' + panel])
    else:
        {'c':draw_c, 'd':draw_d, 'e':draw_e}[panel](p,inputs)
    p.finish(path)

