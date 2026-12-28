"""Absolute lesion Dice of each arm in the eight primary cells (post hoc descriptive table, Table S1 of the supplement).
Mean over lesion images and seeds (the basis of the differences in Table 1) and the SD over the 15 run means (fold x seed).
Reads per_image.csv of every run on the cluster. Output: abs_dice.csv (copy to MAIN_results/)."""
import numpy as np, pandas as pd
R="/dist_home/siju/AFS"
def path(ds,arch,reg,arm,f,s):
    a=("au_" if arch=="au" else "")+arm
    if ds=="BUSI" and arch=="unet":
        if arm=="saga_k1": return f"{R}/study_A3_stage2/reg{reg}/runs/busi/saga_k1/fold{f}_seed{s}"
        root=f"{R}/study" if reg=="0.0" else f"{R}/study_0.025"; return f"{root}/runs/busi/{arm}/fold{f}_seed{s}"
    if ds=="BUSI": return f"{R}/study_A4/reg{reg}/runs/busi/{a}/fold{f}_seed{s}"
    return f"{R}/study_BRA/reg{reg}/runs/busi/{a}/fold{f}_seed{s}"
rows=[]
for ds in ("BUSI","BUS-BRA"):
    for arch in ("unet","au"):
        for reg in ("0.0","0.025"):
            for arm in ("relu","frelu","saga","saga_k1"):
                per=[]; allv=[]
                for s in (0,1,2):
                    for f in range(5):
                        d=pd.read_csv(path(ds,arch,reg,arm,f,s)+"/per_image.csv").query("label>0")["dice"]
                        per.append(d.mean()); allv.append(d.values)
                rows.append(dict(dataset=ds,arch=arch,regime="clean" if reg=="0.0" else "mild",arm=arm,n_runs=len(per),
                                 mean_dice=float(np.concatenate(allv).mean()),sd_run_means=float(np.std(per,ddof=1))))
                print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv("/tmp/abs_dice.csv",index=False)
