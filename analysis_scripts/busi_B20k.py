"""BUSI intervals with 20,000 resamples (two-level bootstrap over images and seeds, seed 1) for Table 1 and Table 3.
E1: lesion Dice, SAGA minus ReLU, SAGA minus FReLU, SAGA minus SAGA-k1. E2: mean Dice drop over test-time speckle levels 0.1 to 0.5, comparator minus SAGA.
Validation: the means must equal those of the 2,000-resample files. Output busi_B20k.csv (copy to MAIN_results/)."""
import numpy as np, pandas as pd
R="/dist_home/siju/AFS"
def path(arch,reg,arm,f,s):
    a=("au_" if arch=="au" else "")+arm
    if arch=="unet":
        if arm=="saga_k1": return f"{R}/study_A3_stage2/reg{reg}/runs/busi/saga_k1/fold{f}_seed{s}"
        root=f"{R}/study" if reg=="0.0" else f"{R}/study_0.025"; return f"{root}/runs/busi/{arm}/fold{f}_seed{s}"
    return f"{R}/study_A4/reg{reg}/runs/busi/{a}/fold{f}_seed{s}"
def dice(arch,reg,arm):
    return pd.DataFrame({s:pd.concat([pd.read_csv(path(arch,reg,arm,f,s)+"/per_image.csv").query("label>0").set_index("id")["dice"] for f in range(5)]) for s in (0,1,2)})
def drop(arch,reg,arm):
    cols={}
    for s in (0,1,2):
        parts=[]
        for f in range(5):
            p=path(arch,reg,arm,f,s)+"/analysis/"
            L={c:pd.read_csv(p+f"speckle_per_image_{c}.csv").query("label>0").set_index("id")["dice"] for c in (0.0,0.1,0.2,0.3,0.4,0.5)}
            parts.append(sum(L[0.0]-L[c] for c in (0.1,0.2,0.3,0.4,0.5))/5)
        cols[s]=pd.concat(parts)
    return pd.DataFrame(cols)
def boot(D,B=20000,seed=1):
    A=D.values; n,s=A.shape; rng=np.random.default_rng(seed); v=np.empty(B)
    for b in range(B): v[b]=A[np.ix_(rng.integers(0,n,n),rng.integers(0,s,s))].mean()
    return v
rows=[]
for arch in ("unet","au"):
    for reg in ("0.0","0.025"):
        d={a:dice(arch,reg,a) for a in ("relu","frelu","saga","saga_k1")}; e={a:drop(arch,reg,a) for a in ("relu","frelu","saga")}
        jobs=[("E1","relu",d["saga"]-d["relu"]),("E1","frelu",d["saga"]-d["frelu"]),("E1","saga_k1",d["saga"]-d["saga_k1"]),
              ("E2","relu",e["relu"]-e["saga"]),("E2","frelu",e["frelu"]-e["saga"])]
        for ep,comp,D in jobs:
            D=D.dropna(); v=boot(D); q=lambda a:float(np.percentile(v,a))
            rows.append(dict(arch=arch,regime="clean" if reg=="0.0" else "mild",endpoint=ep,comparator=comp,n_images=len(D),mean_diff=float(D.values.mean()),
                             lo95=q(2.5),hi95=q(97.5),lo90=q(5),hi90=q(95))); print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv("/tmp/busi_B20k.csv",index=False)
