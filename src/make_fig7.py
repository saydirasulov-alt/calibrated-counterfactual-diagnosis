import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np, json
plt.rcParams.update({"font.family":"serif","font.serif":["TeX Gyre Pagella","URW Palladio L","Palatino"],"mathtext.fontset":"custom","mathtext.rm":"TeX Gyre Pagella","mathtext.it":"TeX Gyre Pagella:italic","mathtext.bf":"TeX Gyre Pagella:bold","font.size":13,"axes.titlesize":13,"axes.labelsize":13,"xtick.labelsize":13,"ytick.labelsize":13,"legend.fontsize":13})
TEAL="#2A9D8F"; ORANGE="#E76F51"; GOLD="#E9C46A"; SLATE="#264653"; GREY="#9aa7ab"
import os,argparse
_ap=argparse.ArgumentParser();_ap.add_argument('--results',default='results');_ap.add_argument('--out',default='figures');_A=_ap.parse_args()
R=json.load(open(os.path.join(_A.results,'casas_leakage_results.json')))
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(10,4.9))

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
        ax1.text(xi+off, v+0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=13)
ax1.set_xticks(x); ax1.set_xticklabels(["Sensor\nDegradation","Occupancy\nModeConflict"], fontsize=13)
ax1.set_ylabel("per-class F1 (leave-one-home-out)", fontsize=13)
ax1.set_ylim(0,1.08); ax1.set_yticks(np.arange(0,1.01,0.2)); despine(ax1)
ax1.set_title("(a) Per-class F1 collapses when the\nproxy-rule features are removed", fontsize=13, color=SLATE, pad=8)

# ---------- (b) leave-one-rule-out macro-F1 ----------
labels=["FULL","DECONF\n(generic)","minus\ninterval","minus\nspan","permuted\ncontrol"]
vals=[R["leakage_diagnosis_GBT"]["FULL (generic + all 3 rule features)"]["macro_f1"],
      R["leakage_diagnosis_GBT"]["DECONF (generic only, rule features removed)"]["macro_f1"],
      R["leakage_diagnosis_GBT"]["minus_interval (drop 2.0s-burst)"]["macro_f1"],
      R["leakage_diagnosis_GBT"]["minus_span (drop away-motion)"]["macro_f1"],
      R["negative_control_permuted_labels"]["macro_f1"]]
cols=[TEAL,ORANGE,GOLD,GOLD,GREY]
ax2.bar(range(len(vals)), vals, color=cols, edgecolor=SLATE, lw=.8, width=.62)
for i,v in enumerate(vals): ax2.text(i, v+0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=13)
ax2.set_xticks(range(len(labels))); ax2.set_xticklabels(labels, fontsize=13)
ax2.set_ylabel("macro-F1 (GBT, leave-one-home-out)", fontsize=13)
ax2.set_ylim(0,1.02); despine(ax2)
ax2.axhline(vals[-1], color=GREY, ls=(0,(4,3)), lw=1.1)  # chance-floor level (labelled via legend + title; permuted bar sits here)
ax2.set_title("(b) Removing each rule-signature feature\ndrops macro-F1 toward the chance floor", fontsize=13, color=SLATE, pad=8)

# ---------- single shared legend (bottom) ----------
leg=[Patch(fc=TEAL,ec=SLATE,label="all rule features present (leaky)"),
     Patch(fc=GOLD,ec=SLATE,label="one rule feature removed (panel b)"),
     Patch(fc=ORANGE,ec=SLATE,label="all rule features removed"),
     Patch(fc=GREY,ec=SLATE,hatch="////",label="permuted-label control (chance)")]
fig.legend(handles=leg, fontsize=13, frameon=False, loc="lower center",
           ncol=4, bbox_to_anchor=(0.5,-0.02), handlelength=1.3, columnspacing=1.4)

plt.tight_layout(rect=(0,0.06,1,1))
import os as _os
plt.savefig(_os.path.join(_A.out,"figure7_leakage.pdf"), bbox_inches="tight")
plt.savefig("figure7_leakage_preview.png", dpi=150, bbox_inches="tight")
print("ok")
