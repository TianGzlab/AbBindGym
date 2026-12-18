import numpy as np
from matplotlib.ticker import MaxNLocator

from plot_style import COLORS, GRID, INK, MUTED, RUST, SHORT, TEAL, num, sign, table, tidy


def model_classes(p):
    data = table("3b_class_scores")
    classes = ["Antibody-Specific", "Autoregressive", "Masked LM", "Structure-Aware"]
    for i, setting in enumerate(["HER2", "SAbDab", "PPB", "AbELA-Q"]):
        scores = data[data.setting.eq(setting)].set_index("category").loc[classes]
        x = .148 + i * .212
        ax = p.ax(x, .277, .182, .520)
        ax.set(xlim=(-.04,.745), ylim=(3.5,-.5))
        for j, group in enumerate(classes):
            value = scores.loc[group, "series_mean"]
            ax.plot(value, j, "o", mec=INK, mew=.35, ms=4.6, mfc=COLORS[group])
            ax.annotate(num(value), (value,j), xytext=(4,0), textcoords="offset points",
                        va="center", fontsize=7.1)
        p.text(x + .085, .914, setting, 8.3, ha="center")
        ax.set_yticks(range(4), [SHORT[c] for c in classes] if i==0 else [""]*4)
        ax.set_xticks([0,.3,.6], ["0","0.3","0.6"])
        tidy(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
    p.text(.561, .048, "Mean Spearman ρ", 7.7, ha="center")


def structural_inputs(p):
    d = table("3c_input_pairs").copy()
    group_labels = {"all483":"PPB", "all249":"SAbDab", "cluster":"AbDesign / cluster", "antigen":"AbDesign / antigen"}
    d["order"] = d.setting.map({key:i for i,key in enumerate(group_labels)})
    d["checkpoint"] = np.where(d.native.str.startswith("prosst"), "ProSST", "SaProt")
    d = d.sort_values(["order","checkpoint"], ascending=[True,False]).reset_index(drop=True)
    base, height = .205, .595
    ax = p.ax(.703, base, .267, height)
    ax.set(xlim=(-.33,.33), ylim=(5.5,-.5))
    for i, row in d.iterrows():
        y = base + height * (1 - (i+.5)/6)
        first_row = i == 0 or row.setting != d.iloc[i-1].setting
        if first_row:
            p.text(.045, y, group_labels[row.setting], 7.15)
            if i:
                p.line(.043, y+height/12, .985, y+height/12, GRID, .45)
        p.text(.314, y, row.checkpoint, 7.05)
        p.text(.526, y, num(row.native_mean_fold_Spearman), 7.15, ha="right")
        p.text(.663, y, num(row.control_mean_fold_Spearman), 7.15, ha="right")
        ax.hlines(i, row.CI95_low, row.CI95_high, color=RUST, lw=1.6)
        ax.plot(row.delta, i, "o", ms=4.8, color=RUST, mec="white", mew=.4)
    for x,label,align in [(.045,"Setting","left"),(.314,"Model","left"),(.526,"Native ρ","right"),
                          (.663,"Control ρ","right"),(.837,"Δρ (95% CI)","center")]:
        p.text(x, .875, label, 7.05, ha=align)
    ax.axvline(0, color=MUTED, lw=.75, ls="--", zorder=0)
    ax.set_xticks([-.3,0,.3], ["−0.3","0","+0.3"])
    ax.set_yticks([])
    tidy(ax, None)
    ax.spines["left"].set_visible(False)


def assay_leaders(p):
    stats = table("3d_leaders").iloc[0]
    draws = table("3d_paired_draws").paired_delta.to_numpy()
    p.text(.114,.903,"AbELA-Q",7.6)
    p.text(.958,.903,"Mean fold ρ",7.2,ha="right")
    for y,name,value in [(.798,stats["first"],stats.rho_first),(.704,stats["second"],stats.rho_second)]:
        p.text(.114,y,name,7.6)
        p.text(.958,y,num(value),7.6,ha="right")
    p.line(.114,.643,.958,.643)
    p.text(.114,.567,"Δρ  "+sign(stats.delta),7.75,TEAL,weight="bold")
    p.text(.958,.567,f"95% CI  [{sign(stats.low)}, {sign(stats.high)}]",7.35,ha="right")
    ax = p.ax(.189,.213,.766,.287)
    bins = np.arange(np.floor(draws.min()/.04)*.04, np.ceil(draws.max()/.04)*.04+.02, .04)
    ax.hist(draws,bins=bins,weights=np.full(len(draws),100/len(draws)),color="#87ABA4",edgecolor="white",lw=.3)
    top = ax.get_ylim()[1]
    ax.set(ylim=(-.17*top,top*1.04),xlim=(bins[0],bins[-1]))
    ax.axvline(0,color=MUTED,lw=.7,ls=(0,(2,2)))
    ax.axvline(stats.delta,color=TEAL,lw=1.3)
    ax.hlines(-.10*top,stats.low,stats.high,color=INK,lw=1.2)
    ax.vlines([stats.low,stats.high],-.145*top,-.055*top,color=INK,lw=.8)
    ax.set_xticks([-.6,-.3,0,.3],["−0.6","−0.3","0","+0.3"])
    ax.set_yticks([v for v in MaxNLocator(nbins=3, integer=True).tick_values(0,top) if 0<=v<=top])
    ax.set_ylabel("Draws (%)",fontsize=7.15,labelpad=1.5)
    tidy(ax,"y")
    p.text(.565,.045,"Difference in mean fold ρ (SaProt − ESM2)",7.35,ha="center")
