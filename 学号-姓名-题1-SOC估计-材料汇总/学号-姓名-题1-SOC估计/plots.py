"""从汇总表和逐点预测重绘图件。中文字体不可用时，坐标轴自动改用英文。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from prepare import ROOT, TESTS

FONTS = {f.name for f in font_manager.fontManager.ttflist}
CN = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                        "Source Han Sans SC", "PingFang SC", "Noto Sans CJK JP",
                        "WenQuanYi Zen Hei") if f in FONTS), None)


def label(ch, en):
    return ch if CN else en


DARK, BLUE, TEAL, RUST, PLUM = "#202B36", "#295787", "#007A73", "#B84B22", "#744889"
PAL = [BLUE, RUST, TEAL, PLUM]
STYLES = {
    "ref": ("#111820", "-", 1.45, label("参考值", "Reference")),
    "LR": ("#75618A", (0, (2, 1.4)), 1., "LR"),
    "RF": ("#BF6825", (0, (5, 1.7)), 1., "RF"),
    "BP": ("#32669A", (0, (5, 1.6, 1.4, 1.6)), 1.05, "BP"),
    "Hybrid": ("#00746D", "-", 1.25, label("混合模型", "Hybrid")),
}


def axes_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE3E7", lw=.55)
    ax.tick_params(direction="out", width=.65, length=2.4, pad=2)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, folder, name):
    fig.savefig(folder / (name+".png"), dpi=360, facecolor="white",
                bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def make_figures(folder):
    plt.rcParams.update({"font.family": ["DejaVu Sans"] + ([CN] if CN else []),
                         "font.size": 8, "axes.linewidth": .65, "axes.labelpad": 2,
                         "axes.labelcolor": DARK, "axes.edgecolor": "#687480",
                         "text.color": DARK, "xtick.color": DARK, "ytick.color": DARK,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.unicode_minus": False, "legend.frameon": False})
    figs = folder/"figures"
    figs.mkdir(exist_ok=True)
    pred = pd.read_csv(folder/"predictions.csv.gz")
    cycles = pd.read_csv(folder/"cycles.csv")
    band = pd.read_csv(folder/"soc_bands.csv")
    per = pd.read_csv(folder/"per_cycle.csv")
    events = pd.read_csv(folder/"threshold_summary.csv")
    val = pd.read_csv(folder/"learning.csv")

    # 图1 标定分母随放电序号的变化
    fig, ax = plt.subplots(figsize=(3.16, 1.87))
    axes_style(ax)
    for j, (name, g) in enumerate(cycles.groupby("cell", sort=True)):
        ax.plot(g.cycle, g.Q_Ah, label=name, c=PAL[j], lw=1.1,
                linestyle=["-","--","-.",":"][j], marker=["o","s","^","D"][j],
                markersize=2.4, markevery=16)
    ax.set(xlabel=label("放电序号 / 次", "Discharge number"), xlim=(0,170),
           ylabel=label("带载放电量 / Ah", "Discharged capacity / Ah"), ylim=(1.1,2.09),
           xticks=[0,40,80,120,160], yticks=[1.2,1.4,1.6,1.8,2.0])
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.015), ncol=4,
              handlelength=1.7, fontsize=6.65, handletextpad=.28, columnspacing=.65, borderaxespad=0)
    save(fig, figs, "01_capacity")

    # 图2 使用两个预先固定的时间中点循环（偶数个循环取中间两次中的后者）
    fig, axs = plt.subplots(2, 2, figsize=(6.7, 3.32), sharex="col",
                            gridspec_kw={"height_ratios":[1.22,1],"hspace":.12,"wspace":.22})
    for col, (cell, idx) in enumerate([("B0005", 152), ("B0006", 85)]):
        g = pred[(pred.cell == cell) & (pred.cycle == idx)]
        for m, (clr, ls, lw, name) in STYLES.items():
            axs[0,col].plot(g.t_s, g[m], label=name, color=clr, ls=ls, lw=lw)
            if m != "ref":
                axs[1,col].plot(g.t_s, g[m]-g.ref, color=clr, ls=ls, lw=lw)
        for ax in axs[:,col]:
            axes_style(ax)
            ax.set_xlim(0, max(g.t_s)*1.01)
        axs[0,col].set(ylim=(-3,103),yticks=[0,25,50,75,100])
        axs[0,col].set_title(f"({'ab'[col]})  {cell}   "+label(f"第 {idx} 次放电", f"cycle {idx}"),
                             fontsize=8.4, pad=4)
        axs[1,col].axhline(0, lw=.65, color=DARK, zorder=1)
        axs[1,col].set(ylim=(-24,23), yticks=[-20,-10,0,10,20],
                       xlabel=label("带载时间 / s", "Time under load / s"))
        axs[1,col].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axs[0,0].set_ylabel("SOC / %")
    axs[1,0].set_ylabel(label("估计误差 / 百分点", "Error / pp"))
    handles, names = axs[0,0].get_legend_handles_labels()
    fig.legend(handles,names,ncol=5,loc="upper center",bbox_to_anchor=(.51,1.08),
               columnspacing=1.5,handletextpad=.45,handlelength=2.65,fontsize=8)
    save(fig, figs, "02_curves")

    # 图3 四只测试电池在五个区间内的平均绝对误差
    fig, ax = plt.subplots(figsize=(6.23,1.75))
    z = band[band.model == "Hybrid"].pivot(index="split",columns="band",values="MAE")
    z = z.loc[TESTS, ["0-20","20-40","40-60","60-80","80-100"]]
    cm = LinearSegmentedColormap.from_list("ink",["#F5F8FA","#BADBD9","#529A9D","#155776","#102F4E"])
    im = ax.imshow(z.to_numpy(), aspect="auto", cmap=cm, vmin=0, vmax=11)
    for (r,c), v in np.ndenumerate(z.to_numpy()):
        ax.text(c,r,f"{v:.2f}",ha="center",va="center",
                color="white" if v>=6.25 else "#122D3B", fontsize=8.8)
    ax.set_xticks(range(5),["[0, 20)","[20, 40)","[40, 60)","[60, 80)","[80, 100]"])
    ax.set_yticks(range(4),TESTS)
    ax.set_xlabel(label("参考 SOC 区间 / %", "Reference SOC interval / %"))
    ax.set_ylabel(label("测试电池", "Test cell"))
    ax.set_xticks(np.arange(.5,4.5), minor=True)
    ax.set_yticks(np.arange(.5,3.5), minor=True)
    ax.grid(which="minor",color="white",lw=1.15)
    ax.tick_params(which="both",length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, aspect=16, pad=.027, ticks=np.arange(0,11,2))
    cb.set_label(label("MAE / 百分点", "MAE / pp"),size=7.6)
    cb.outline.set_visible(False)
    save(fig, figs, "03_intervals")

    # 图4 周期误差与首次越过20%阈值的时间偏差，区间为第10到90百分位
    fig, (left,right) = plt.subplots(1,2,figsize=(6.68,2.25),
                                     gridspec_kw={"wspace":.35,"width_ratios":[1.16,1]})
    axes_style(left)
    for j, cell in enumerate(TESTS):
        g = per[(per.split==cell)&(per.model=="Hybrid")]
        left.plot(g.cycle,g.MAE,c=PAL[j],ls=["-","--","-.",":"][j],lw=1.0,
                  label=cell, marker=["o","s","^","D"][j], ms=2., markevery=13)
    left.set(xlabel=label("放电序号 / 次","Discharge number"),
             ylabel=label("每次放电 MAE / 百分点", "Cycle MAE / pp"), xlim=(0,170),
             xticks=[0,40,80,120,160], ylim=(0,8.6),yticks=[0,2,4,6,8])
    left.legend(loc="upper left", ncol=2, fontsize=6.4, columnspacing=.65,
                handletextpad=.33, borderaxespad=.05, handlelength=1.7)
    left.set_title(label("(a)  各次放电的估计误差", "(a)  Error by cycle"),fontsize=8.4)
    axes_style(right)
    right.axvline(0,c="#495461",lw=.8,ls="--")
    for j, cell in enumerate(TESTS):
        rec = events[(events.model=="Hybrid") & (events.cell==cell)].iloc[0]
        right.plot([rec.p10_s,rec.p90_s],[j,j],c=PAL[j],lw=1.6,marker="|",ms=6)
        right.scatter(rec.median_s,j,s=26,c=PAL[j],zorder=4,edgecolor="white",lw=.5)
        right.text(rec.median_s,j-.24,f"{rec.median_s:.1f}",fontsize=7.1,ha="center",color=PAL[j],bbox=dict(facecolor="white",edgecolor="none",pad=.25))
    right.set(yticks=range(4), yticklabels=TESTS, ylim=(3.55,-.64),xlim=(-260,405),
              xlabel=label("首次过阈时间差 / s","First crossing delay / s"),xticks=[-200,0,200,400])
    right.set_title(label("(b)  20% 阈值的时间偏差", "(b)  Timing error at 20% SOC"),fontsize=8.4)
    save(fig, figs, "04_threshold")

    # 代码包补充图：主种子的验证轨迹、所有外部电池的中间循环
    fig, ax = plt.subplots(figsize=(4.1,2.35))
    axes_style(ax)
    for j, name in enumerate(["BP","BP_rel"]):
        g = val[(val.seed==42)&(val.model==name)]
        ax.plot(g.epoch,g.val_RMSE,c=[BLUE,TEAL][j],label=name,lw=1.1)
        row = g.loc[g.val_RMSE.idxmin()]
        ax.scatter(row.epoch,row.val_RMSE,c=[BLUE,TEAL][j],s=22)
    ax.set(xlabel=label("训练轮次 / 轮","Epoch"),ylabel=label("验证集 RMSE / 百分点","Validation RMSE / pp"))
    ax.legend()
    save(fig,figs,"S1_validation")
    for cell in TESTS:
        z = pred[pred.cell==cell]
        ids = z.cycle.unique()
        idx = ids[len(ids)//2]
        g = z[z.cycle == idx]
        fig, a = plt.subplots(2,1,figsize=(6.5,3.9),sharex=True,gridspec_kw={"hspace":.09})
        for ax in a:
            axes_style(ax)
        for key, (c, ls, lw, txt) in STYLES.items():
            a[0].plot(g.t_s,g[key],label=txt,c=c,ls=ls,lw=lw)
            if key!="ref":
                a[1].plot(g.t_s,g[key]-g.ref,c=c,ls=ls,lw=lw)
        a[0].set(ylabel="SOC / %",title=f"{cell}   "+label(f"第 {idx} 次放电",f"cycle {idx}"))
        a[0].legend(loc="upper right",ncol=3,fontsize=7)
        a[1].axhline(0,c=DARK,lw=.6)
        a[1].set(xlabel=label("带载时间 / s","Time under load / s"),
                 ylabel=label("估计误差 / 百分点","Error / pp"))
        save(fig,figs,"S2_"+cell)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    make_figures(cli.parse_args().out)
