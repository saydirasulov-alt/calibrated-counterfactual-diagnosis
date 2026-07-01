import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np, json
plt.rcParams.update({"font.family":"serif"})
TEAL="#2A9D8F"; ORANGE="#E76F51"; GOLD="#E9C46A"; SLATE="#264653"; GREY="#9aa7ab"
import os,argparse
_ap=argparse.ArgumentParser();_ap.add_argument('--results',default='results');_ap.add_argument('--out',default='figures');_A=_ap.parse_args()
R=json.load(open(os.path.join(_A.results,'casas_leakage_results.json')))
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.6))

def despine(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# ---------- (a) per-class F1 ----------
cls=["SensorDegradation","OccupancyModeConflict"]
full=[R["leakage_diagnosis_GBT"]["FULL (generic + all 3 rule features)"]["per_class_f1"][c] for c in cls]
deco=[R["leakage_diagnosis_GBT"]["DECONF (generic only, rule features removed)"]["per_class_f1"][c] for c in cls]
neg =[R["negative_control_permuted_labels"]["per_class_f1"].get(c,0.0) for c in cls]
x=np.arange(len(cls)); w=0.26
ax1.bar(x-w, full, w, color=TEAL,   edgecolor=SLATE, lw=.8)
ax1.bar(x,   deco, w, color=ORANGE, edgecolor=SLATE, lw=.8)
ax1.bar(x+w, neg,  w, color=GREY,   edgecolor=SLATE, lw=.8, hatch="////")
for xi,(a,b,c) in enumerate(zip(full,deco,neg)):
    for off,v in zip((-w,0,w),(a,b,c)):
        ax1.text(xi+off, v+0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2)
ax1.set_xticks(x); ax1.set_xticklabels(["Sensor\nDegradation","Occupancy\nModeConflict"], fontsize=9.5)
ax1.set_ylabel("per-class F1 (leave-one-home-out)", fontsize=10)
ax1.set_ylim(0,1.08); ax1.set_yticks(np.arange(0,1.01,0.2)); despine(ax1)
ax1.set_title("(a) Per-class F1 collapses when the\nproxy-rule features are removed", fontsize=10.5, color=SLATE, pad=8)

# ---------- (b) leave-one-rule-out macro-F1 ----------
labels=["FULL","DECONF\n(generic)","minus\ninterval","minus\nspan","permuted\ncontrol"]
vals=[R["leakage_diagnosis_GBT"]["FULL (generic + all 3 rule features)"]["macro_f1"],
      R["leakage_diagnosis_GBT"]["DECONF (generic only, rule features removed)"]["macro_f1"],
      R["leakage_diagnosis_GBT"]["minus_interval (drop 2.0s-burst)"]["macro_f1"],
      R["leakage_diagnosis_GBT"]["minus_span (drop away-motion)"]["macro_f1"],
      R["negative_control_permuted_labels"]["macro_f1"]]
cols=[TEAL,ORANGE,GOLD,GOLD,GREY]
ax2.bar(range(len(vals)), vals, color=cols, edgecolor=SLATE, lw=.8, width=.62)
for i,v in enumerate(vals): ax2.text(i, v+0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
ax2.set_xticks(range(len(labels))); ax2.set_xticklabels(labels, fontsize=8.6)
ax2.set_ylabel("macro-F1 (GBT, leave-one-home-out)", fontsize=10)
ax2.set_ylim(0,0.82); despine(ax2)
ax2.axhline(vals[-1], color=GREY, ls=(0,(4,3)), lw=1.1)
ax2.text(0.35, vals[-1]+0.018, "chance floor", color=SLATE, fontsize=8.2, ha="center", style="italic")
ax2.set_title("(b) Removing each rule-signature feature\ndrops macro-F1 toward the chance floor", fontsize=10.5, color=SLATE, pad=8)

# ---------- single shared legend (bottom) ----------
leg=[Patch(fc=TEAL,ec=SLATE,label="all rule features present (leaky)"),
     Patch(fc=GOLD,ec=SLATE,label="one rule feature removed (panel b)"),
     Patch(fc=ORANGE,ec=SLATE,label="all rule features removed"),
     Patch(fc=GREY,ec=SLATE,hatch="////",label="permuted-label control (chance)")]
fig.legend(handles=leg, fontsize=8.6, frameon=False, loc="lower center",
           ncol=4, bbox_to_anchor=(0.5,-0.02), handlelength=1.3, columnspacing=1.4)

plt.tight_layout(rect=(0,0.06,1,1))
import os as _os
plt.savefig(_os.path.join(_A.out,"figure7_leakage.pdf"), bbox_inches="tight")
plt.savefig("figure7_leakage_preview.png", dpi=150, bbox_inches="tight")
print("ok")
