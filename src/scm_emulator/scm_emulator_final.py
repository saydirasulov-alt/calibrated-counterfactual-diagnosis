"""Deterministic, ORDER-INDEPENDENT SCM counterfactual emulator (manuscript Section 5.3).
Every stochastic component has its own fixed seed; intervention outcomes are a PURE function
of a per-episode latent residual drawn once at data generation. Same numbers regardless of
computation order or which script calls it. Fully reproducible. No tuning."""
import numpy as np, json, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
CORRECT={1:0,2:1,3:2}; P_RESID=0.08
SEED_DATA=42; SEED_SPLIT=7; SEED_FALLBACK=100; SEED_RAND=101
def pT_of(M,H):p=np.array([0.55,0.15+0.10*M,0.12+0.10*H,0.13+0.07*M]);return p/p.sum()
def pD(T,M):return 1.0 if T==1 else 0.10+0.10*M
def pB(T,H):return 1.0 if T==2 else 0.06+0.12*H
def pO(T,M):return 1.0 if T==3 else 0.10+0.08*M
CFG=[];PR=[]
for M in(0,1):
 for H in(0,1):
  pt=pT_of(M,H)
  for T in range(4):
   for D in(0,1):
    for O in(0,1):
     for B in(0,1):
       pr=0.5*(0.15 if H else 0.85)*pt[T];pr*=pD(T,M) if D else 1-pD(T,M);pr*=pB(T,H) if B else 1-pB(T,H);pr*=pO(T,M) if O else 1-pO(T,M)
       CFG.append((M,H,T,D,O,B));PR.append(pr)
CFG=np.array(CFG);PR=np.array(PR);MU=CFG[:,[3,4,0,5]].astype(float);OUT=np.zeros((len(CFG),3))
for z in range(3):
    D2=CFG[:,3].copy();O2=CFG[:,4].copy();B2=CFG[:,5].copy()
    if z==0:D2[:]=0
    if z==1:B2[:]=0
    if z==2:O2[:]=0
    Tt=CFG[:,2];ab=((Tt==1)&(D2==1))|((Tt==2)&(B2==1))|((Tt==3)&(O2==1));OUT[:,z]=(1-ab.astype(int))*(1-P_RESID)
def gen(n,seed=SEED_DATA):
    rng=np.random.default_rng(seed)
    M=rng.integers(0,2,n);H=(rng.random(n)<0.15).astype(int)
    b=np.tile(np.array([0.55,0.15,0.12,0.13]),(n,1)).astype(float);b[:,1]+=0.10*M;b[:,2]+=0.10*H;b[:,3]+=0.07*M;b/=b.sum(1,keepdims=True)
    T=(rng.random(n)[:,None]>np.cumsum(b,1)).sum(1)
    D=np.where(T==1,1,(rng.random(n)<0.10+0.10*M).astype(int));B=np.where(T==2,1,(rng.random(n)<0.06+0.12*H).astype(int));O=np.where(T==3,1,(rng.random(n)<0.10+0.08*M).astype(int))
    u=rng.random(n); noise=rng.normal(0,1,(n,4))
    return M,H,T,D,O,B,u,noise
def do_out(T,D,O,B,u,z):
    D2,O2,B2=D.copy(),O.copy(),B.copy()
    if z==0:D2[:]=0
    if z==1:B2[:]=0
    if z==2:O2[:]=0
    abdet=(((T==1)&(D2==1))|((T==2)&(B2==1))|((T==3)&(O2==1))).astype(int)
    return 1-(abdet | ((abdet==0)&(u<P_RESID)).astype(int))
def fg(E,sg):
    d2=((E[:,None,:]-MU[None,:,:])**2).sum(2);lw=np.log(PR+1e-300)[None,:]-d2/(2*sg**2);lw-=lw.max(1,keepdims=True)
    w=np.exp(lw);w/=w.sum(1,keepdims=True);pz=w@OUT;return pz.argmax(1),pz[np.arange(len(E)),pz.argmax(1)]
def bci(x,seed,nb=4000):
    r=np.random.default_rng(seed);b=[x[r.integers(0,len(x),len(x))].mean() for _ in range(nb)];return float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
def evaluate(sg=0.4,N=30000,calibrate=False):
    M,H,T,D,O,B,u,noise=gen(N);e=np.stack([D,O,M,B],1).astype(float)+sg*noise
    anom=np.where(np.isin(T,[1,2,3]))[0];ntr=int(0.7*N)
    idx=np.random.default_rng(SEED_SPLIT).permutation(N);tr,te=idx[:ntr],idx[ntr:]
    gb=HistGradientBoostingClassifier(random_state=42,max_depth=4).fit(e[tr],T[tr])
    lr=LogisticRegression(max_iter=300).fit(e[tr],T[tr])
    ate=np.array(sorted(set(anom.tolist())&set(te.tolist())))
    z_fg,p_fg=fg(e[ate],sg)
    fb=np.random.default_rng(SEED_FALLBACK).integers(0,3,len(ate))
    z_gb=np.array([CORRECT.get(int(c),int(fb[i])) for i,c in enumerate(gb.predict(e[ate]))])
    z_lr=np.array([CORRECT.get(int(c),int(fb[i])) for i,c in enumerate(lr.predict(e[ate]))])
    z_rnd=np.random.default_rng(SEED_RAND).integers(0,3,len(ate))
    uA,TA,DA,OA,BA=u[ate],T[ate],D[ate],O[ate],B[ate]
    S=lambda z:do_out(TA,DA,OA,BA,uA,None) if False else np.array([do_out(TA[[i]],DA[[i]],OA[[i]],BA[[i]],uA[[i]],int(z[i]))[0] for i in range(len(ate))])
    yf,yg,yl,yr=S(z_fg),S(z_gb),S(z_lr),S(z_rnd)
    br_cal=None;bss_cal=None
    if calibrate:
        # calibrated GBT baseline: P(GBT-chosen intervention succeeds | e), isotonic (Platt gives ~same)
        fbt=np.random.default_rng(SEED_FALLBACK+1).integers(0,3,len(tr))
        z_gb_tr=np.array([CORRECT.get(int(c),int(fbt[i])) for i,c in enumerate(gb.predict(e[tr]))])
        outs_tr=np.stack([do_out(T[tr],D[tr],O[tr],B[tr],u[tr],zz) for zz in (0,1,2)],axis=1)
        y_gb_tr=outs_tr[np.arange(len(tr)),z_gb_tr]
        if len(set(y_gb_tr.tolist()))>1:
            cal=CalibratedClassifierCV(HistGradientBoostingClassifier(random_state=42,max_depth=4),method="isotonic",cv=3).fit(e[tr],y_gb_tr)
            q_gb=cal.predict_proba(e[ate])[:,1]
        else:
            q_gb=np.full(len(ate),float(y_gb_tr.mean()))
        br_cal=float(((q_gb-yg)**2).mean());bss_cal=1-br_cal/0.25
    sq=(p_fg-yf)**2;br=float(sq.mean())
    return dict(n=len(ate),fg=float(yf.mean()),fg_ci=bci(yf,202),gbt=float(yg.mean()),gbt_ci=bci(yg,203),
                lr=float(yl.mean()),rnd=float(yr.mean()),brier=br,brier_ci=bci(sq,303),bss=1-br/0.25,
                diff=float((yf-yg).mean()),diff_ci=bci(yf-yg,404),brier_gbcal=br_cal,bss_gbcal=bss_cal)
def removal():
    M,H,T,D,O,B,u,_=gen(30000)
    return [float(do_out(T[T==c],D[T==c],O[T==c],B[T==c],u[T==c],CORRECT[c]).mean()) for c in(1,2,3)]
if __name__=="__main__":
    m=evaluate(0.4,calibrate=True);rr=removal();sweep={sg:evaluate(sg) for sg in(0.2,0.4,0.6,0.8)}
    print("=== DETERMINISTIC EMULATOR (order-independent, seed=42) ===")
    print(f"removal       : {rr[0]:.3f} / {rr[1]:.3f} / {rr[2]:.3f}")
    print(f"CF FG         : {m['fg']:.3f} [{m['fg_ci'][0]:.3f}, {m['fg_ci'][1]:.3f}]")
    print(f"CF GBT        : {m['gbt']:.3f} [{m['gbt_ci'][0]:.3f}, {m['gbt_ci'][1]:.3f}]")
    print(f"CF LogReg/rand: {m['lr']:.3f} / {m['rnd']:.3f}")
    print(f"Brier         : {m['brier']:.3f} [{m['brier_ci'][0]:.3f}, {m['brier_ci'][1]:.3f}]")
    print(f"BSS           : {m['bss']:.3f}")
    print(f"Brier GBT+cal : {m['brier_gbcal']:.3f}  (BSS {m['bss_gbcal']:.3f})  [isotonic-calibrated GBT baseline]")
    print(f"FG-GBT diff   : {m['diff']:+.3f} [{m['diff_ci'][0]:.3f}, {m['diff_ci'][1]:.3f}]")
    print(f"n anom test   : {m['n']}")
    print("noise sweep (FG/GBT):")
    for sg in(0.2,0.4,0.6,0.8):print(f"   sigma={sg}: {sweep[sg]['fg']:.3f} / {sweep[sg]['gbt']:.3f}")
    import os as _os; _os.makedirs("results",exist_ok=True)
    json.dump({"removal":rr,**m,"sweep":{str(k):{'fg':v['fg'],'gbt':v['gbt']} for k,v in sweep.items()}},open("results/scm_results.json","w"),indent=2)
