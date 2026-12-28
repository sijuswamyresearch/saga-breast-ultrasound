"""Re-estimate BUS-BRA E1/E2 intervals with patients as the resampling cluster. Reproduces the image-level two-level bootstrap first."""
import numpy as np, pandas as pd, glob, sys, json
R="/dist_home/siju/AFS/study_BRA"
folds=pd.read_csv("/dist_home/siju/AFS/BUS-BRA/folds.csv").set_index("stem")["group"]
ARMS={"unet":("relu","frelu","saga","saga_k1"),"au":("au_relu","au_frelu","au_saga","au_saga_k1")}
def load(reg,arm,kind):
    cols={}
    for s in (0,1,2):
        parts=[]
        for f in range(5):
            d=f"{R}/reg{reg}/runs/busi/{arm}/fold{f}_seed{s}"
            if kind=="E1":
                t=pd.read_csv(f"{d}/per_image.csv"); t=t[t.label>0].set_index("id")["dice"]
            else:
                lv={}
                for p in glob.glob(f"{d}/analysis/speckle_per_image_*.csv"):
                    l=float(p.split("_")[-1][:-4]); x=pd.read_csv(p); x=x[x.label>0].set_index("id")["dice"]; lv[l]=x
                if 0.0 not in lv: return None
                base=lv[0.0]; t=pd.concat([(base-lv[l]) for l in sorted(lv) if l>0],axis=1).mean(axis=1)
            parts.append(t)
        cols[s]=pd.concat(parts)
    return pd.DataFrame(cols)
def boot_img(D,B=20000,seed=1):
    A=D.values; n,s=A.shape; rng=np.random.default_rng(seed); v=np.empty(B)
    for b in range(B): v[b]=A[np.ix_(rng.integers(0,n,n),rng.integers(0,s,s))].mean()
    return v
def boot_pat(D,B=20000,seed=1):
    g=folds.reindex(D.index).values; assert not np.isnan(g).any()
    pats,inv=np.unique(g,return_inverse=True); P=len(pats); A=D.values; s=A.shape[1]
    S=np.zeros((P,s)); N=np.zeros(P)
    for i,k in enumerate(inv): S[k]+=A[i]; N[k]+=1
    rng=np.random.default_rng(seed); v=np.empty(B)
    for b in range(B):
        pi=rng.integers(0,P,P); si=rng.integers(0,s,s)
        v[b]=S[np.ix_(pi,si)].sum()/(N[pi].sum()*s)
    return v,P
rows=[]
for reg in ("0.0","0.025"):
    for arch,arms in ARMS.items():
        for kind in ("E1","E2"):
            data={a:load(reg,a,kind) for a in arms}
            if any(v is None for v in data.values()): print("skip",reg,arch,kind); continue
            ref=data[arms[2]]
            for oth in (arms[0],arms[1],arms[3]):
                D=(ref-data[oth]) if kind=="E1" else (data[oth]-ref)      # E2: comparator minus SAGA, positive = SAGA loses less
                D=D.dropna(); m=float(D.values.mean())
                vi=boot_img(D); vp,P=boot_pat(D)
                q=lambda v,a:float(np.percentile(v,a))
                rows.append(dict(arch=arch,regime="clean" if reg=="0.0" else "mild",endpoint=kind,comparator=oth.replace("au_",""),n_images=len(D),n_patients=P,mean_diff=m,
                    img_lo95=q(vi,2.5),img_hi95=q(vi,97.5),pat_lo95=q(vp,2.5),pat_hi95=q(vp,97.5),pat_lo90=q(vp,5),pat_hi90=q(vp,95)))
                print(rows[-1]["arch"],rows[-1]["regime"],kind,rows[-1]["comparator"],round(m,4),flush=True)
pd.DataFrame(rows).to_csv("/tmp/bra_patient_boot_B20k.csv",index=False)
