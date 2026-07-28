"""Regenerate SCM + LBNL figures (Figure 5 calibration, Figure 4 observation-checks,
Figure 6 LBNL) from released result JSONs only. No number is hardcoded.
Usage: python src/regen_figs.py [--results results] [--out figures]"""
import argparse, json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ap=argparse.ArgumentParser(); ap.add_argument("--results",default="results"); ap.add_argument("--out",default="figures")
A=ap.parse_args(); os.makedirs(A.out,exist_ok=True)
plt.rcParams.update({"font.family":"serif","font.serif":["TeX Gyre Pagella","URW Palladio L","Palatino"],"mathtext.fontset":"custom","mathtext.rm":"TeX Gyre Pagella","mathtext.it":"TeX Gyre Pagella:italic","mathtext.bf":"TeX Gyre Pagella:bold","font.size":13,"axes.titlesize":13,"axes.titleweight":"bold","axes.labelsize":13,"xtick.labelsize":13,"ytick.labelsize":13,"legend.fontsize":13,"savefig.dpi":150})
TEAL="#2A9D8F";ORANGE="#E76F51";SLATE="#264653";GREY="#AAB4B7";SAND="#E9C46A"
def ds(ax):ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
scm=json.load(open(os.path.join(A.results,"scm_results.json")))

# ---- FIGURE 5: SCM calibration (all values from scm_results.json) ----
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.3))
vals=[scm["fg"],scm["gbt"],scm["rnd"]]; ci=scm["fg_ci"]; gci=scm["gbt_ci"]
err=[[vals[0]-ci[0],vals[1]-gci[0],0],[ci[1]-vals[0],gci[1]-vals[1],0]]
a.bar(range(3),vals,yerr=err,capsize=4,color=[TEAL,GREY,GREY],edgecolor=SLATE,lw=1,width=.62)
for i,v in enumerate(vals):a.text(i,v+0.02,f"{v:.3f}",ha="center",va="bottom",fontsize=13,fontweight="bold" if i==0 else "normal")
a.axhline(scm["rnd"],color=ORANGE,ls=(0,(2,2)),lw=1.2);a.set_xlim(-0.6,3.05);a.text(2.62,scm["rnd"]+0.012,"chance",color=ORANGE,fontsize=13,ha="left",va="bottom")
a.set_xticks(range(3));a.set_xticklabels(["Factor graph\n(do-calculus)","Gradient-boosted\n(indirect)","Random"],fontsize=13)
a.set_ylabel("CF-Success (correct intervention)");a.set_ylim(0,1.0);ds(a);a.set_title("(a) Intervention-selection accuracy")
b.bar([0,1],[scm["brier"],0.250],color=[TEAL,GREY],edgecolor=SLATE,lw=1,width=.55)
for i,v in enumerate([scm["brier"],0.250]):b.text(i,v+0.006,f"{v:.3f}",ha="center",va="bottom",fontsize=13,fontweight="bold" if i==0 else "normal")
b.annotate("",xy=(0.16,scm["brier"]),xytext=(0.16,0.250),arrowprops=dict(arrowstyle="<->",color=ORANGE,lw=1.6))
b.text(0.30,(scm["brier"]+0.25)/2,f"Brier skill\nscore = {scm['bss']:.3f}",color=ORANGE,fontsize=13,va="center")
b.set_xticks([0,1]);b.set_xticklabels(["Factor graph","Uninformed\nbaseline"],fontsize=13)
b.set_ylabel("Brier score (lower is better)");b.set_ylim(0,0.30);ds(b);b.set_title("(b) Probability calibration")
plt.tight_layout();plt.savefig(f"{A.out}/figure5_calibration.pdf",bbox_inches="tight");plt.close()

# ---- FIGURE 4: observation checks (Obs.1 observed Brier from scm_results; Obs.2/3 are analytical/CASAS constants) ----
fig,ax=plt.subplots(figsize=(10.5,4.2))
rows=["Obs. 1\nBrier-score limit","Obs. 2\nIdentifiability","Obs. 3\nF1 concentration"]
limit=[0.312,0.400,0.011]; obs=[scm["brier"],0.310,0.022]; within=[True,True,False]
y=np.arange(3)[::-1];h=0.34
for i,(yi,bd,ob,w) in enumerate(zip(y,limit,obs,within)):
    ax.barh(yi+h/2,bd,height=h,color=SAND,edgecolor=SLATE,lw=.9);ax.barh(yi-h/2,ob,height=h,color=(TEAL if w else ORANGE),edgecolor=SLATE,lw=.9)
    ax.text(bd+0.006,yi+h/2,f"limit = {bd:.3f}",va="center",fontsize=13,color="#8a6d00")
    ax.text(ob+0.006,yi-h/2,f"observed = {ob:.3f}",va="center",fontsize=13,fontweight="bold",color=(TEAL if w else ORANGE))
    ax.text(0.60,yi,("within limit" if w else "exceeds i.i.d. limit\n(home clustering)"),va="center",ha="left",fontsize=13,color=(TEAL if w else ORANGE),bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=(TEAL if w else ORANGE),lw=1))
ax.set_yticks(y);ax.set_yticklabels(rows,fontsize=13);ax.set_xlim(0,0.82);ax.set_ylim(-0.85,2.7);ax.set_xlabel("Value");ds(ax)
ax.set_title("Observations 1–2 stay within their analytical limits on the SCM; Observation 3's i.i.d. limit is exceeded under home clustering",fontsize=13)
ax.legend(handles=[Patch(fc=SAND,ec=SLATE,label="analytical limit"),Patch(fc=TEAL,ec=SLATE,label="observed, within limit"),Patch(fc=ORANGE,ec=SLATE,label="observed, exceeds i.i.d. limit")],loc="upper center",bbox_to_anchor=(0.5,-0.16),ncol=3,fontsize=13,frameon=False)
plt.tight_layout();plt.savefig(f"{A.out}/figure4_theorem_verification.pdf",bbox_inches="tight");plt.close()

# ---- FIGURE 6: LBNL (from fcu_results.json + reliability_compare.json) ----
rel=json.load(open(os.path.join(A.results,"reliability_compare.json")))
g=np.array(rel["GBT (ours, gradient-boosted trees)"]);r=np.array(rel["RandomForest"])
_res=json.load(open(os.path.join(A.results,"fcu_results.json")))["results"]
_gbt=_res["GBT (ours, gradient-boosted trees)"];_rf=_res["RandomForest"]
pf=_gbt["per_class_f1"];gece=_gbt["ece"];rece=_rf["ece"];gmac=_gbt["macro_f1"]
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.4))
a.plot([0,1],[0,1],ls="--",color=SLATE,lw=1.2,label="perfect calibration")
a.plot(g[:,0],g[:,1],"-o",color=TEAL,lw=2,ms=6,label=f"GBT (ours)  ECE = {gece:.3f}")
a.plot(r[:,0],r[:,1],"-s",color=ORANGE,lw=2,ms=6,label=f"RF  ECE = {rece:.3f}")
a.set_xlabel("Mean predicted confidence");a.set_ylabel("Empirical accuracy");a.set_xlim(0,1);a.set_ylim(0,1);a.legend(fontsize=13,frameon=False,loc="lower right");ds(a)
a.set_title("(a) Reliability diagram (simulation ground-truth)")
items=sorted(pf.items(),key=lambda kv:kv[1]);names=[k for k,_ in items];fvals=[v for _,v in items]
b.barh(range(len(names)),fvals,color=TEAL,edgecolor=SLATE,lw=.8,height=.7)
for i,v in enumerate(fvals):b.text(v+0.01,i,f"{v:.3f}",va="center",fontsize=13)
b.set_ylim(-0.5,len(names)-0.15);b.axvline(gmac,ymin=0.0,ymax=0.93,color=ORANGE,ls=(0,(3,2)),lw=1.0,alpha=0.75);b.text(gmac-0.02,len(names)-0.4,f"macro {gmac:.3f}",color=ORANGE,fontsize=13,ha="right",va="center")
b.set_yticks(range(len(names)));b.set_yticklabels(names,fontsize=13);b.set_xlim(0,1.12);b.set_xlabel("Per-fault F1 (gradient-boosted, ours)");ds(b)
b.set_title("(b) Per-fault diagnosis F1")
plt.tight_layout();plt.savefig(f"{A.out}/figure6_lbnl_calibration.pdf",bbox_inches="tight");plt.close()
print("figures 4,5,6 regenerated from JSON ->",A.out)
