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
def units(D,patients):
    m=D.mean(axis=1)  # seed-averaged per image
    if patients: return m.groupby(folds.reindex(m.index).values).mean()
    return m
def dz(u,B=20000,seed=1):
    a=u.values; n=len(a); rng=np.random.default_rng(seed); v=np.empty(B)
    for b in range(B):
        x=a[rng.integers(0,n,n)]; v[b]=x.mean()/x.std(ddof=1)
    return a.mean()/a.std(ddof=1), np.percentile(v,[2.5,97.5]), n
rows=[]
for ds in ("BUSI","BUS-BRA"):
    for arch in ("unet","au"):
        for reg in ("0.0","0.025"):
            d={a:load(ds,arch,reg,a) for a in ("relu","frelu","saga","saga_k1")}
            for name,(x,y) in {"saga_minus_relu":("saga","relu"),"frelu_minus_relu":("frelu","relu"),"k1_minus_relu":("saga_k1","relu"),"saga_minus_frelu":("saga","frelu"),"saga_minus_k1":("saga","saga_k1")}.items():
                D=(d[x]-d[y]).dropna(); u=units(D,ds=="BUS-BRA"); g,ci,n=dz(u); N=len(u); J=1-3/(4*(N-1)-1)
                rows.append(dict(dataset=ds,arch=arch,regime="clean" if reg=="0.0" else "mild",contrast=name,unit="patient" if ds=="BUS-BRA" else "image",n_units=N,mean_diff=float(u.mean()),sd_diff=float(u.std(ddof=1)),d_z=float(g),g_z=float(g*J),lo95=float(ci[0]),hi95=float(ci[1])))
                print(ds,arch,reg,name,round(g,3),[round(c,3) for c in ci],flush=True)
pd.DataFrame(rows).to_csv("/tmp/effect_size_dz.csv",index=False)
