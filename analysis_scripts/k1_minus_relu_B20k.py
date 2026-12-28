"""FReLU minus ReLU lesion Dice, all eight cells. BUSI: images x seeds two-level bootstrap (as the main study). BUS-BRA: patients x seeds.
Also recomputes SAGA minus ReLU as a validation against the frozen forest source."""
import numpy as np, pandas as pd
R="/dist_home/siju/AFS"
folds=pd.read_csv(f"{R}/BUS-BRA/folds.csv").set_index("stem")["group"]
def path(ds,arch,reg,arm,f,s):
    a=("au_" if arch=="au" else "")+arm
    if ds=="BUSI" and arch=="unet":
        if arm=="saga_k1": return f"{R}/study_A3_stage2/reg{reg}/runs/busi/saga_k1/fold{f}_seed{s}"
        root=f"{R}/study" if reg=="0.0" else f"{R}/study_0.025"; return f"{root}/runs/busi/{arm}/fold{f}_seed{s}"
    if ds=="BUSI": return f"{R}/study_A4/reg{reg}/runs/busi/{a}/fold{f}_seed{s}"
    return f"{R}/study_BRA/reg{reg}/runs/busi/{a}/fold{f}_seed{s}"
def load(ds,arch,reg,arm):
    cols={}
    for s in (0,1,2):
        cols[s]=pd.concat([pd.read_csv(path(ds,arch,reg,arm,f,s)+"/per_image.csv").query("label>0").set_index("id")["dice"] for f in range(5)])
    return pd.DataFrame(cols)
def boot(D,patients,B=20000,seed=1):
    A=D.values; n,s=A.shape; rng=np.random.default_rng(seed); v=np.empty(B)
    if not patients:
        for b in range(B): v[b]=A[np.ix_(rng.integers(0,n,n),rng.integers(0,s,s))].mean()
    else:
        g=folds.reindex(D.index).values; pats,inv=np.unique(g,return_inverse=True); P=len(pats); S=np.zeros((P,s)); N=np.zeros(P)
        for i,k in enumerate(inv): S[k]+=A[i]; N[k]+=1
        for b in range(B):
            pi=rng.integers(0,P,P); si=rng.integers(0,s,s); v[b]=S[np.ix_(pi,si)].sum()/(N[pi].sum()*s)
    return v
rows=[]
for ds in ("BUSI","BUS-BRA"):
    for arch in ("unet","au"):
        for reg in ("0.0","0.025"):
            d={a:load(ds,arch,reg,a) for a in ("relu","frelu","saga","saga_k1")}
            for name,(x,y) in {"k1_minus_relu":("saga_k1","relu"),"saga_minus_k1":("saga","saga_k1")}.items():
                D=(d[x]-d[y]).dropna(); v=boot(D,ds=="BUS-BRA"); q=lambda a:float(np.percentile(v,a))
                rows.append(dict(dataset=ds,arch=arch,regime="clean" if reg=="0.0" else "mild",contrast=name,n_images=len(D),mean_diff=float(D.values.mean()),lo95=q(2.5),hi95=q(97.5),lo90=q(5),hi90=q(95)))
                print(ds,arch,reg,name,round(rows[-1]["mean_diff"],4),round(rows[-1]["lo95"],4),round(rows[-1]["hi95"],4),flush=True)
pd.DataFrame(rows).to_csv("/tmp/k1_minus_relu_B20k.csv",index=False)
