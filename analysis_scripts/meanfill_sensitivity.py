"""Sensitivity of the faithfulness gains of GEA-mid and Grad-CAM to the fill baseline (blur = primary, mean = sensitivity). SAGA checkpoints only.
Insertion gain = ins_auc - ins_rand, deletion gain = del_rand - del_auc, mean over images and the 15 runs of each set. Output meanfill_sensitivity.csv."""
import numpy as np, pandas as pd, os
R="/dist_home/siju/AFS"
def path(ds,arch,reg,f,s):
    a="au_saga" if arch=="au" else "saga"
    if ds=="BUSI" and arch=="unet":
        root=f"{R}/study" if reg=="0.0" else f"{R}/study_0.025"; return f"{root}/runs/busi/{a}/fold{f}_seed{s}"
    if ds=="BUSI": return f"{R}/study_A4/reg{reg}/runs/busi/{a}/fold{f}_seed{s}"
    return f"{R}/study_BRA/reg{reg}/runs/busi/{a}/fold{f}_seed{s}"
rows=[]
for ds in ("BUSI","BUS-BRA"):
    for arch in ("unet","au"):
        for reg in ("0.0","0.025"):
            fr=[]
            for s in (0,1,2):
                for f in range(5):
                    p=path(ds,arch,reg,f,s)+"/analysis/faithfulness.csv"
                    if os.path.exists(p): d=pd.read_csv(p); d["run"]=f"{f}_{s}"; fr.append(d[d.variant.isin(["gea_mid","gradcam"])])
            D=pd.concat(fr); D["ins_gain"]=D.ins_auc-D.ins_rand; D["del_gain"]=D.del_rand-D.del_auc
            g=D.groupby(["baseline","task","variant"])[["ins_gain","del_gain"]].mean().reset_index()
            g["dataset"]=ds; g["arch"]=arch; g["regime"]="clean" if reg=="0.0" else "mild"; g["n_runs"]=D.run.nunique(); rows.append(g)
            print(ds,arch,reg,D.run.nunique(),flush=True)
pd.concat(rows).to_csv("/tmp/meanfill_sensitivity.csv",index=False)
