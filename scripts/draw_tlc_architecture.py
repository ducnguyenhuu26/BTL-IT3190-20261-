"""Create a paper-style architecture figure for the frozen Green Taxi model."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle


OUT = Path(__file__).resolve().parents[1] / "reports/figures/tlc_green_architecture.png"


def panel(ax, x, y, w, h, title, lines, color, number=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="white", edgecolor=color, linewidth=1.45, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y+h-.058), w, .058,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=color, edgecolor=color, linewidth=0, zorder=3))
    if number is not None:
        ax.text(x+.018, y+h-.029, str(number), ha="left", va="center",
                color="white", fontsize=9, fontweight="bold", zorder=4)
        tx=x+.045
    else:
        tx=x+.018
    ax.text(tx, y+h-.029, title, ha="left", va="center", color="white",
            fontsize=9.2, fontweight="bold", zorder=4)
    ax.text(x+.018, y+h-.083, "\n".join(lines), ha="left", va="top",
            color="#243447", fontsize=8.1, linespacing=1.55, zorder=4)


def arrow(ax, start, end, color="#63758A", lw=1.45, rad=0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
        mutation_scale=11, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=1))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "#FFFFFF"})
    fig, ax = plt.subplots(figsize=(13.4, 6.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    navy="#17324D"; blue="#3976A8"; violet="#7656A6"; green="#31836B"; amber="#C47A25"
    ax.text(.045,.955,"NEXT-DAY GREEN TAXI PICKUP FORECAST",
            fontsize=16,fontweight="bold",color=navy,va="top")
    ax.text(.045,.905,"Causal features → boosted trees → online bias correction → seasonal blend",
            fontsize=9.5,color="#5B6B7A",va="top")

    y=.60; h=.235
    boxes=[
        (.045,.185,"INPUT FEATURES",[
            "Zone and calendar",
            "Lag 1 / 7 / 28 days",
            "Past rolling means (7 / 28)",
            "All values available before t"],blue,1),
        (.285,.205,"LIGHTGBM",[
            "300 trees, built sequentially",
            "Each tree corrects remaining error",
            "Target: z = log(1 + pickups)"],"#326D9D",2),
        (.545,.195,"EWMA BIAS UPDATE",[
            "Recent errors update zone bias",
            "Corrected forecast: f + b",
            "α = 0.02; b starts at zero"],violet,3),
        (.795,.16,"FINAL FORECAST",[
            "75% corrected model",
            "+ 25% weekly lag",
            "ŷ = exp(ẑ) − 1 pickups"],green,4),
    ]
    for x,w,title,lines,color,n in boxes:
        panel(ax,x,y,w,h,title,lines,color,n)
    for a,b in ((.23,.285),(.49,.545),(.74,.795)):
        arrow(ax,(a,.862),(b,.862))

    # A separate, explicit skip path for the seasonal lag feature.
    ax.plot([.137,.137,.875,.875],[.60,.515,.515,.60],color=amber,lw=1.35,zorder=1)
    arrow(ax,(.875,.515),(.875,.60),color=amber,lw=1.35)
    ax.add_patch(FancyBboxPatch((.315,.477),.39,.065,
        boxstyle="round,pad=.009,rounding_size=.018",facecolor="#FFF8EF",
        edgecolor="#D69A52",linewidth=1.0,zorder=2))
    ax.text(.51,.509,"SEASONAL INPUT   s(g,t) = log(1 + y(g,t−7))",
            ha="center",va="center",fontsize=8.2,fontweight="bold",color="#955716",zorder=3)

    # Training objective and causal online update are explanatory callouts.
    panel(ax,.075,.17,.39,.22,"TRAINING OBJECTIVE · L2 LOSS",[
        "Minimize Σ [ z(g,t) − F(x(g,t)) ]²",
        "300 trees; learning rate 0.04",
        "15 leaves max; ≥15 samples per leaf"],"#64748B")
    panel(ax,.535,.17,.39,.22,"AFTER THE TRUE LABEL ARRIVES",[
        "r(g,t) = log(1 + y(g,t)) − f(g,t)",
        "b(g,t+1) = 0.98 b(g,t) + 0.02 r(g,t)",
        "Update only after forecasting all zones for t"],amber)

    ax.text(.5,.085,
        "EWMA = exponentially weighted moving average: recent forecast errors affect the zone correction more than older errors.",
        ha="center",va="center",fontsize=8.3,color="#435466")
    ax.text(.5,.045,
        "g: taxi zone   ·   t: forecast date   ·   f: LightGBM prediction   ·   r: residual   ·   b: EWMA correction",
        ha="center",va="center",fontsize=7.8,color="#738191")

    OUT.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT,dpi=220,bbox_inches="tight",pad_inches=.15,facecolor="white")
    plt.close(fig)
    print(OUT)


if __name__=="__main__":
    main()
