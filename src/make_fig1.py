import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
plt.rcParams.update({"font.family":"serif"})

SLATE="#264653"; ORANGE="#E76F51"; GOLD="#D9A406"; TEAL="#2A9D8F"; PURPLE="#6A4C93"
F_TOP="#E3E9EB"; F_RED="#FBEDE6"; F_YEL="#FCF4DA"; F_TEAL="#E1F0EC"; F_PUR="#ECE6F3"

fig,ax=plt.subplots(figsize=(12.4,8.6)); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")

def box(x,y,w,h,fc,ec,lw=1.6,rs=1.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={rs}",
                 fc=fc,ec=ec,lw=lw,mutation_aspect=0.5))
def arrow(x,y0,y1,color):
    ax.add_patch(FancyArrowPatch((x,y0),(x,y1),arrowstyle="-|>",mutation_scale=18,
                 lw=2.2,color=color,shrinkA=0,shrinkB=0))

# ---- Title ----
ax.text(50,97,"Three-layer ontology-guided information-fusion framework",
        ha="center",va="center",fontsize=15,fontweight="bold",color=SLATE)
ax.text(50,93,"for cross-home IoT anomaly diagnosis",
        ha="center",va="center",fontsize=15,fontweight="bold",color=SLATE)

LX=3.0; W=80.0; CX=LX+W/2     # boxes span 3..83
oX=85.0; oW=12.0              # ontology box 85..97

# ---- Top: sensor streams ----
box(LX,80.8,W,7.6,F_TOP,SLATE)
ax.text(CX,86.0,r"Heterogeneous IoT sensor streams   (homes $h \in H$)",
        ha="center",va="center",fontsize=13,fontweight="bold",color=SLATE)
ax.text(LX+3,82.4,"motion / door / temperature / light / appliance",ha="left",va="center",fontsize=10.3,color="#3d5560")
ax.text(LX+W-3,82.4,"home-specific raw IDs (M001, D002, …)",ha="right",va="center",fontsize=10.3,color="#3d5560")
arrow(CX,80.6,77.2,SLATE)

# ---- Layer 1 ----
box(LX,64.0,W,12.8,F_RED,ORANGE)
ax.text(CX,74.2,r"Layer 1   Source-level fusion: semantic normalization (§3.3)",
        ha="center",va="center",fontsize=12.5,fontweight="bold",color="#b8472a")
ax.text(CX,70.9,r"home-specific mapping  $\varphi_h$ : raw sensor IDs  $\rightarrow$  shared ontology types",
        ha="center",va="center",fontsize=10.6,color=SLATE)
ax.text(CX,68.1,r"semantic discretization: inter-event gap, occupancy, $\Delta T = T_{room}-T_{set}$",
        ha="center",va="center",fontsize=10.6,color=SLATE)
ax.text(CX,65.4,r"feature vector  $f_j \in \mathbb{R}^{d}$   ($d = 23$–41)",
        ha="center",va="center",fontsize=10.6,color=SLATE)
arrow(CX,63.8,60.4,ORANGE)

# ---- Layer 2 ----
box(LX,47.2,W,12.8,F_YEL,GOLD)
ax.text(CX,57.4,r"Layer 2   Knowledge-level fusion: ontology-constrained graph (§3.4–3.5)",
        ha="center",va="center",fontsize=12.5,fontweight="bold",color="#9c7400")
ax.text(CX,54.1,"Brick/SAREF + abnormality classes + {causes, enables, prevents, indicates}",
        ha="center",va="center",fontsize=10.6,color=SLATE)
ax.text(CX,51.3,r"DAG $G=(V,E)$ over rooms, devices, user / goal states, abnormality patterns",
        ha="center",va="center",fontsize=10.6,color=SLATE)
ax.text(CX,48.6,r"loopy belief propagation  $\rightarrow$  cause  $c^{*} = \arg\max_{c}\, P(c \mid e, G)$",
        ha="center",va="center",fontsize=10.6,color=SLATE)
arrow(CX,47.0,43.6,GOLD)

# ---- Layer 3 ----
box(LX,30.4,W,12.8,F_TEAL,TEAL)
ax.text(CX,40.6,r"Layer 3   Estimate-level fusion: calibrated counterfactual (§3.6)",
        ha="center",va="center",fontsize=12.5,fontweight="bold",color="#1f7a6e")
ax.text(CX,37.3,"factor-graph do-calculus over ontology-typed variables",
        ha="center",va="center",fontsize=10.6,color=SLATE)
ax.text(CX,34.5,r"$\Delta P(Y=\mathrm{normal} \mid do(z=z'), e)$  ranks realizable interventions",
        ha="center",va="center",fontsize=10.6,color=SLATE)
ax.text(CX,31.8,r"Brier-calibrated intervention probability  $r \in [0,1]$",
        ha="center",va="center",fontsize=10.6,color=SLATE)
arrow(CX,30.2,26.6,TEAL)

# ---- Bottom: structured diagnosis ----
bx=LX+10; bw=W-20
box(bx,16.0,bw,8.4,SLATE,SLATE)
ax.text(CX,21.4,r"Structured diagnosis   $y_j = (a_j,\, c_j,\, q_j,\, r_j)$",
        ha="center",va="center",fontsize=13,fontweight="bold",color="white")
ax.text(CX,18.0,r"abnormality $a$  ·  cause $c$  ·  intervention $q$  ·  calibrated success prob. $r$",
        ha="center",va="center",fontsize=10.6,color="#d8e0e2")

# ---- Right: ontology spine ----
box(oX,30.4,oW,46.4,F_PUR,PURPLE)
ax.text(oX+oW/2,53.6,"Causal Home Ontology",ha="center",va="center",rotation=90,
        fontsize=13,fontweight="bold",color=PURPLE)
for yc in (70.4,53.6,36.8):
    ax.add_patch(FancyArrowPatch((oX,yc),(LX+W+0.4,yc),arrowstyle="-|>",mutation_scale=13,
                 lw=1.5,color=PURPLE,linestyle=(0,(4,2))))

plt.savefig("figure1_architecture.pdf",bbox_inches="tight")
plt.savefig("figure1_architecture_preview.png",dpi=160,bbox_inches="tight")
print("ok")
