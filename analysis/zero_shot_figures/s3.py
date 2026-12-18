"""Single-page S3 using the panel summaries and the saved S9 hit rates.
All coordinates are linear. Reference markers share their observed point's row.
No per-variant scores or experiments are loaded by this module.
"""
from collections import defaultdict
from statistics import mean
from draw_common import Page, rows, width, dataset, ink, muted, rule, bg
from openpyxl import load_workbook

DS=['AbDesign','ABBind','SKEMPI','BindingGYM']
PRO=['ProSST-'+i for i in ('1024','2048','4096')]
IF=['ProteinMPNN','LigandMPNN','ESM-IF1','AntiFold']
SEVEN=PRO+IF
PAIR=[(m,k) for m in PRO for k in ('full','local')]
# The tuple gives the fill and outline of a marker.
clay=('#D58A72','#934E38')
blue=('#5F84B8','#345D8B')
neutral=('#354852','#293E48')
grey='#809199'
white='#FFFFFF'
light='#E2E8EB'
left=121
gap=16
span=(522-left-3*gap)/4
colx=[left+j*(span+gap) for j in range(4)]
mid=[x+span/2 for x in colx]

def key(p,x,y,shape,label,color=neutral,fs=8.17):
    fc,stroke=color
    if shape=='dot':p.dot(x,y,2.38,fc,stroke,.49)
    elif shape=='line':
        p.line(x-6,y,x+6,y,'#647781',1.18)
    else:p.outline(x,y,shape,2.5,stroke,.91)
    p.text(x+(9.3 if shape=='line' else 6.9),y,label,fs)

def pair(p,x1,x2,y,shape,color,compact=False):
    fc,stroke=color
    p.line(min(x1,x2),y,max(x1,x2),y,grey,.90 if not compact else .74)
    size=(2.0 if compact else {'triangle':2.82,'diamond':3.00,'square':2.31}[shape])
    p.outline(x2,y,shape,size,stroke,.67 if compact else .86)
    p.dot(x1,y,1.25 if compact else 1.86,fc,stroke,.44)

def banner(p,tag,y,title):
    if tag:
        p.tag(5,y,tag)
    p.text(21.6,y,title,8.97,bold=True)

def groups(p,y,first='Model'):
    ss=[first]+list(map(dataset,DS))
    for x,txt in zip([114]+mid,ss):
        p.text(x,y,txt,8.3,'r' if x==114 else 'c',c=muted)

def axis(p,left,w,top,bottom,low,high,ticks,subrows=()):
    def x(v):
        v=float(v)
        assert low-1e-8<=v<=high+1e-8,(low,high,v)
        return left+(v-low)*w/(high-low)
    for a in subrows:p.line(left,a,left+w,a,light,.53)
    for v in ticks:
        p.line(x(v),top,x(v),bottom,'#A5B3BD' if v==0 else '#E3E9ED',.63 if v==0 else .43)
        p.line(x(v),bottom,x(v),bottom+1.6,'#526371',.54)
        p.text(x(v),bottom+7.2,('{:g}'.format(v)).replace('-','−'),8.17,'c',c=muted)
    p.line(left,bottom,left+w,bottom,'#697B87',.61)
    return x

def ids(p,ys,labels):
    for y,lab in zip(ys,labels):p.text(114,y,lab,8.17,'r',mw=110)
def row_pairs(p,ys):
    for i,(m,k)in enumerate(PAIR):
        p.text(52,ys[i],m[-4:],8.17,'r')
        p.text(114,ys[i],'Full Sequence' if k=='full' else 'Local Mutation',8.17,'r')
def s3a(p,inputs):
    banner(p,'a',9.4,'Mean Spearman ρ')
    key(p,278,9.4,'dot','WT-Marginals',clay)
    key(p,396,9.4,'triangle','Masked-Marginals',clay)
    groups(p,21,'Input');p.text(52,21,'ProSST',8.3,'r',c=muted)
    ys=[31+9.16*i for i in range(6)]
    row_pairs(p,ys)
    dd={(r['dataset'],r['model'],r['context']):r for r in rows(inputs,'data/supplementary/S3a_paired_means.tsv')}
    assert len(dd)==24
    for left,ds in zip(colx,DS):
        x=axis(p,left,span,26.55,81.5,-.19,.24,[-.15,0,.15],[ys[1]+4.58,ys[3]+4.58])
        for yc,(m,k)in zip(ys,PAIR):
            r=dd[ds,m,k];pair(p,x(r['wt']),x(r['masked']),yc,'triangle',clay)

def s3b(p,inputs):
    banner(p,'b',104.1,'Mean Spearman ρ')
    key(p,278,104.1,'dot','Full input')
    key(p,396,104.1,'square','Local input')
    groups(p,115.5)
    dd={(r['dataset'],r['model']):r for r in rows(inputs,'data/structure_by_dataset.tsv')}
    assert len(dd)==28
    ys=[125.4+i*9.06 for i in range(7)]
    ids(p,ys,SEVEN)
    for left,ds in zip(colx,DS):
        x=axis(p,left,span,121,184.4,-.16,.39,[-.1,0,.1,.2,.3],[ys[2]+4.5])
        for i,m in enumerate(SEVEN):
            r=dd[ds,m];color=clay if i<3 else blue
            pair(p,x(r['full_mean_spearman']),x(r['local_mean_spearman']),ys[i],'square',color)

    banner(p,None,204.7,'Δρ (full − local)')
    key(p,278,204.7,'line','Range when one assay is omitted at a time')
    ys=[215.3+i*9.06 for i in range(7)]
    ids(p,ys,SEVEN)
    for left,ds in zip(colx,DS):
        x=axis(p,left,span,210.8,274.2,-.18,.27,[-.1,0,.1,.2],[ys[2]+4.5])
        for i,m in enumerate(SEVEN):
            r=dd[ds,m];yy=ys[i]
            fc,stroke=clay if i<3 else blue
            p.line(x(r['leave_one_unit_min']),yy,x(r['leave_one_unit_max']),yy,'#6E818B',1.13)
            p.dot(x(r['delta_full_minus_local']),yy,2.0,fc,stroke,.47)

    banner(p,None,294.1,'Mean Spearman ρ across models')
    p.text(181,294.1,'Upper ≥2 / lower ≥3 records',8.17)
    key(p,302,294.1,'dot','WT excluded')
    key(p,396,294.1,'square','WT included where available')
    vals=defaultdict(list)
    for r in rows(inputs,'results/S3b_full_sensitivities.tsv'):
        group=tuple(r[k] for k in ('scope','dataset','context','min_unit_n','reference_rule'))
        vals[group].append(float(r['mean_within_unit_spearman']))
    assert len(vals)==64 and all(len(v)==(4 if k[0]=='four_models' else 7) for k,v in vals.items())
    # The figure uses the existing model-level means, as in the source S3b.
    avg={k:mean(v) for k,v in vals.items()}
    items=[(s,k) for s in ('four_models','seven_models_same_records')for k in ('full','local')]
    ys=[306.8,318.9,331,343.1]
    for y,txt in zip(ys,['4 models  Full complex','4 models  Mutated chains only','7 models  Full input','7 models  Local input']):
        p.text(114,y,txt,8.17,'r',mw=111)
    for left,ds in zip(colx,DS):
        x=axis(p,left,span,300.7,349.3,-.015,.19,[0,.05,.1,.15],[312.85,324.95,337.05])
        for y,(s,k) in zip(ys,items):
            for n,d in [('2',-2.78),('3',2.78)]:
                v=lambda ref:x(avg[s,ds,k,n,ref])
                pair(p,v('mutants_only'),v('include_explicit_WT'),y+d,'square',neutral,True)
def s3c(p,inputs):
    banner(p,'c',372.4,'ProSST WT scores')
    # Both metrics already had a common 0-1 scale. Each has an observed
    # value and its own expectation. No value is displaced along the x-axis.
    for x,lab,color in [(178,'AP',clay),(233,'NDCG',blue)]:
        p.rect(x-3.4,369,6.8,6.8,color[0]);p.text(x+6.7,372.4,lab,8.32)
    key(p,308,372.4,'dot','Observed')
    key(p,396,372.4,'diamond','Random expectation')
    groups(p,383.8,'Input');p.text(52,383.8,'ProSST',8.3,'r',c=muted)
    ys=[393.9+9.16*i for i in range(6)]
    row_pairs(p,ys)
    dd={(r['dataset'],r['model'],r['context']):r for r in rows(inputs,'data/supplementary/S3c_metric_pairs.tsv')}
    assert len(dd)==24
    for left,ds in zip(colx,DS):
        x=axis(p,left,span,389.3,444.4,0,1,[0,.25,.5,.75,1],[ys[1]+4.58,ys[3]+4.58])
        for yc,(m,k) in zip(ys,PAIR):
            r=dd[ds,m,k]
            assert min(x(r[k])for k in ['NDCG','NDCG_random'])-max(x(r[k])for k in ['AP','AP_random'])>8
            for name,c in [('AP',clay),('NDCG',blue)]:
                pair(p,x(r[name]),x(r[name+'_random']),yc,'diamond',c)

MODELS=['ProGen2 Large','IgT5','AntiFold','SaProt-1.3B (AF2)','ProteinMPNN','LigandMPNN',
        'ESM-IF1','ESM2-650M',*PRO,'ProGen2 Base']
def table_d(inputs):
    rr=rows(inputs,'data/screening_by_readout.tsv')
    ref=sorted((r for r in rr if r['model_order']=='1'), key=lambda r:int(r['readout_order']))
    cols=[(r['dataset'],r['label']) for r in ref]
    assert len(set(cols))==18 and len({r['parent_group']for r in ref})==16
    wb=load_workbook(inputs.parent/'tables/Supplementary_Table_S9_zero_shot_screening.xlsx',read_only=True,data_only=True)
    cells={}
    for name in dict.fromkeys(ds for ds,_ in cols):
        for r in wb[name].iter_rows(min_row=14, max_col=12,values_only=True):
            m,tag=r[:2]
            if m in MODELS and (name,tag) in cols:
                k=(m,name,tag)
                assert k not in cells and r[9]in ('Above upper limit','Above mean','Below mean','Below lower limit')
                cells[k]=(f'{100*r[5]:.1f}',r[9]=='Above upper limit')
    wb.close()
    assert len(cells)==216
    return cols,cells
def s3d(p,inputs):
    banner(p,'d',467.3,'Hit rate (%)')
    p.rect(245,463.95,6.7,6.7,'#CC7B61')
    p.text(256,467.3,'Above the 95% random upper bound for every resolution of cutoff ties',8.17)
    cols,cells=table_d(inputs)
    # Allow additional width for five-character values and wide readout IDs.
    fs=9.1;top=495.1;high=11.36
    left=78;right=523;space=3.5
    need=[max(width(id,8.17)+2.2, max(width(cells[m,ds,id][0],fs)for m in MODELS)+2.3,
              25.55 if ds=='BindingGYM' else 20)for ds,id in cols]
    surplus=(right-left-3*space-sum(need))/len(cols)
    assert surplus>=0,surplus
    a=left;groups={}
    labels=[]
    for (ds,id),w in zip(cols,need):
        w+=surplus
        if ds not in groups:
            if groups:a+=space
            groups[ds]=[a,None]
        labels.append((a,w,ds,id))
        a+=w;groups[ds][-1]=a
    assert abs(a-right)<.00001
    for ds,(x,b)in groups.items():
        p.text((x+b)/2,478.8,ds,8.35,'c',True,mw=b-x)
        p.line(x+.5,484.1,b-.5,484.1,'#A6B7C1',.73)
    for i,m in enumerate(MODELS):
        p.text(left-4.1,top+(i+.5)*high,m,8.2,'r',mw=left-8.7)
    for x,w,ds,id in labels:
        p.text(x+.5*w,490,id,8.17,'c',mw=w-2)
        for i,m in enumerate(MODELS):
            val,yes=cells[m,ds,id]
            c='#CC7B61' if yes else '#F5F5F5'
            p.tile(x,top+i*high,w,high,c,.66)
            p.text(x+w/2,top+(i+.5)*high,val,fs,'c',c='#11191E',mw=w-1.7)
def s3e(p,inputs):
    banner(p,'e',643.2,'Mean Spearman ρ')
    key(p,244,643.2,'dot','All AbDesign mutants',blue)
    key(p,386,643.2,'diamond','Original ELISA measurements',blue)
    modelid=dict(zip(['protein_mpnn','ligand_mpnn','esm_if1','antifold'],IF))
    dd={(r['context'],modelid[r['model']],r['scope']):float(r['score'])
        for r in rows(inputs,'data/supplementary/S3e_source_sensitivity.tsv')}
    assert len(dd)==16
    ys=[664.1+j*9.25 for j in range(4)]
    ids(p,ys,IF)
    for i,context in enumerate(['full','local']):
        w=2*span+gap;x0=colx[2*i]
        p.text(x0+w/2,654.2,('Full complex','Mutated chains only')[i],8.35,'c',c=muted)
        x=axis(p,x0,w,659.5,696.6,-.049,.171,[0,.05,.1,.15])
        for y,m in zip(ys,IF):
            pair(p,x(dd[context,m,'all_mutants']),x(dd[context,m,'AbDesign_new658_only']),y,'diamond',blue)
def draw(inputs,path):
    p=Page(711,'Supplementary Figure S3')
    for y in (95.8,363.9,458.9,635.2):p.line(5,y,523,y,'#CBD6DB',.51)
    for fn in (s3a,s3b,s3c,s3d,s3e):fn(p,inputs)
    p.finish(path)

