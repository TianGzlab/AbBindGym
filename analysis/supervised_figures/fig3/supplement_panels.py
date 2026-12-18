import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from plot_style import CMAP, COLORS, GRID, INK, MUTED, PALE, SHORT, TEAL, num, sign, table, tidy


def protocols(p):
    data = table("Supervised_settings")
    columns = [
        (.05,"Setting","left"), (.325,"Records","right"), (.38,"Training target","left"),
        (.64,"Reported split","left"), (.828,"Folds","right"), (.974,"Scores / slots","right"),
    ]
    for x, name, align in columns:
        p.text(x,.934,name,7.6,ha=align,weight="bold")
    top, step = .837,.075
    for i,row in data.iterrows():
        y = top - i*step
        if i%2 == 0:
            p.rect(.045,y-step/2,.938,step,PALE)
        values = [row.label,f"{row.source_records:,}",row.readout,row.registered_split,
                  str(row.registered_folds),f"{row.numeric_fold_scores}/{row.registered_fold_slots}"]
        for (x,_,align), value in zip(columns,values):
            p.text(x,y,value,7.25,ha=align)


def public_pair_table(p):
    pairs = table("S4a_public_pairs")
    columns = [(.045,"Settings","left"),(.312,"Model A","left"),(.512,"Model B","left"),
               (.773,"Mean ρ (A)","right"),(.881,"Mean ρ (B)","right"),(.979,"A − B","right")]
    for x,name,align in columns:
        p.text(x,.85,name,7.25,weight="bold",ha=align)
    for y,(key,name) in zip([.54,.19],[("g","SAbDab / PPB"),("f","AB-Bind / SKEMPI")]):
        row = pairs[pairs.panel.eq(key) & pairs.setting.eq("Mean")].iloc[0]
        values = [name,row["first"],row["second"],num(row.rho_first),num(row.rho_second),sign(row.delta,4)]
        for (x,_,align), value in zip(columns,values):
            p.text(x,y,value,7.25,ha=align)


def class_weights(p):
    aggregate = table("S4b_class_weighting").set_index("category")
    her = table("3b_class_scores").query("setting=='HER2'").set_index("category")
    cats = ["Masked LM","Autoregressive","Antibody-Specific","Structure-Aware"]
    height = .255
    for i,(scores,name) in enumerate([(aggregate,"Eight settings"),(her,"HER2")]):
        base = .560 - i*.440
        start = .045
        p.text(start,base+.355,name,8.15)
        ax = p.ax(.410,base,.300,height)
        ax.set(xlim=(.18,.605),ylim=(3.55,-.55))
        p.text(.365,base+.280,"N / S",6.65,MUTED,ha="right")
        p.text(.985,base+.280,"Model / series",6.7,MUTED,ha="right")
        for k,cat in enumerate(cats):
            row = scores.loc[cat]
            y = base+height*(1-(k+.55)/4.1)
            p.text(start,y,SHORT[cat],7)
            p.text(.365,y,f"{int(row.models)}/{int(row.series)}",6.8,ha="right")
            ax.hlines(k,row.checkpoint_mean,row.series_mean,color=COLORS[cat],lw=2.2)
            ax.plot(row.checkpoint_mean,k,"o",mfc="white",mec=INK,mew=.8,ms=5.3)
            ax.plot(row.series_mean,k,"o",mfc=COLORS[cat],mec=INK,mew=.4,ms=3.5)
            p.text(.985,y,num(row.checkpoint_mean)+" / "+num(row.series_mean),7,ha="right")
        ax.set_yticks([])
        ax.set_xticks([.2,.4,.6],["0.2","0.4","0.6"])
        tidy(ax)
        ax.spines["left"].set_visible(False)
    p.text(.56,.028,"Class mean Spearman ρ",7.45,ha="center")


def structural_coverage(p):
    data = table("Structural_input_scores")
    ppb = data[data.Dataset.eq("PPB")].reset_index(drop=True)
    base,height = .214,.59
    ax = p.ax(.173,base,.136,height)
    ax.scatter(ppb.Spearman,np.arange(len(ppb)),color=TEAL,s=20,edgecolor="white",linewidth=.45,zorder=3)
    ax.set(ylim=(6.5,-.5),xlim=(ppb.Spearman.min()-.012,ppb.Spearman.max()+.012),xlabel="Mean fold ρ")
    ax.set_xticks([.38,.42,.46])
    ax.set_yticks(np.arange(len(ppb)),ppb.Model,fontsize=7.1)
    tidy(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=3)
    p.text(.045,.902,"PPB",7.75)
    for j,row in ppb.iterrows():
        p.text(.376,base+height*(1-(j+.5)/7),num(row.Spearman),7.2,ha="right")
    p.line(.399,.19,.399,.89)
    groups = [("SAbDab","all_249","SAbDab"),("AbDesign","cluster","AbDesign / cluster"),
              ("AbDesign","antigen","AbDesign / antigen"),("ABBind","original_5fold","AB-Bind"),
              ("SKEMPI","original_5fold","SKEMPI"),("BindingGYM","independent_partitions","BindingGYM")]
    inputs = ["sequence + 3Di","3Di masked","sequence + structure tokens","structure attention off","sequence only"]
    headers = ["SaProt\n3Di on","SaProt\nmasked","ProSST\nattn on","ProSST\nattn off","ESM2\nsequence"]
    values = np.full((6,5),np.nan)
    for i,(dataset,split,_) in enumerate(groups):
        selected = data[data.Dataset.eq(dataset) & data.Setting.eq(split)].set_index("Input")
        assert selected.index.is_unique
        values[i] = selected.Spearman.reindex(inputs)
    assert np.isfinite(values).sum() == 28 and len(ppb) == 7
    grid = p.ax(.552,base,.426,height)
    scale = Normalize(-.9,.9)
    for i,j in np.ndindex(values.shape):
        val = values[i,j]
        face = CMAP(scale(val)) if np.isfinite(val) else "#F1F2F1"
        grid.add_patch(Rectangle((j-.5,i-.5),1,1,fc=face,ec="white",lw=.65))
        grid.text(j,i,num(val) if np.isfinite(val) else "—",ha="center",va="center",fontsize=7.4)
    grid.set(xlim=(-.5,4.5),ylim=(5.5,-.5))
    grid.set_yticks(range(6),[g[2] for g in groups],fontsize=7.0)
    grid.set_xticks(range(5),headers,fontsize=7.1)
    grid.xaxis.tick_top()
    grid.tick_params(length=0,pad=3)
    for spine in grid.spines.values():
        spine.set_visible(False)
