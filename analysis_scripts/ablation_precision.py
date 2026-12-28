import glob,numpy as np,pandas as pd
R="/dist_home/siju/AFS/study_GF/ablation"
def boot(M,B=2000,seed=0):
    n,s=M.shape; rng=np.random.default_rng(seed); v=np.empty(B)
    for b in range(B): v[b]=M[np.ix_(rng.integers(0,n,n),rng.integers(0,s,s))].mean()
    return M.mean(),*np.percentile(v,[2.5,97.5])
rows=[]
for st in ("unet_clean","unet_mild","au_clean","au_mild"):
    fr=[]
    for d in sorted(glob.glob(f"{R}/{st}/fold*_seed*")):
        x=pd.read_csv(d+"/channel_ablation.csv"); x["seed"]=int(d.rsplit("seed",1)[1]); fr.append(x)
    x=pd.concat(fr); print(st,x.order.unique(),sorted(x.k.unique())[:8]); 
    k1=x[np.isclose(x.k,0.01)|np.isclose(x.k,1.0)] ; 
    ks=sorted(x.k.unique()); kp=ks[min(range(len(ks)),key=lambda i:abs(ks[i]-0.01))] if max(ks)<=1 else ks[min(range(len(ks)),key=lambda i:abs(ks[i]-1.0))]
    x=x[np.isclose(x.k,kp)].copy(); x["drop"]=x.base_dice-x.dice
    P=lambda o: x[x.order==o].groupby(["id","seed"])["drop"].mean().unstack("seed")
    ords={o:P(o) for o in ("gea","gradcam","effect","random","gea_small") if o in set(x.order)}
    def D(a,b=None):
        M=ords[a] if b is None else (ords[a]-ords[b]); return M.dropna().values
    for a,b in ((  "gea",None),("gradcam",None),("effect",None),("random",None),("gea_small",None),("gea","gradcam"),("gea","effect")):
        if a in ords and (b is None or b in ords):
            m,lo,hi=boot(D(a,b)); rows.append(dict(set=st,k=kp,quantity=f"{a}" if b is None else f"{a} minus {b}",n_images=D(a,b).shape[0],mean=m,lo95=lo,hi95=hi))
pd.DataFrame(rows).to_csv("/tmp/ablation_precision.csv",index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
