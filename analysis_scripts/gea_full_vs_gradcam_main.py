# GEA-mid against Grad-CAM on the main-study SAGA checkpoints (same source as A4 Q2). Rule and bootstrap as score_FR.py / A4 Q2.
import sys
src=open("/dist_home/siju/AFS/code_GF/score_FR.py").read().split("inv, F1, F3, F4, F2 = [], [], [], [], []")[0]
sys.argv=["x","--out","/tmp/gea_gc_out","--allow_partial"]
exec(src)
A="/dist_home/siju/AFS"
ROOTS={"unet_clean":f"{A}/study/runs/busi/saga","unet_mild":f"{A}/study_0.025/runs/busi/saga","au_clean":f"{A}/study_A4/reg0.0/runs/busi/au_saga","au_mild":f"{A}/study_A4/reg0.025/runs/busi/au_saga"}
def rd(root,name):
    fr=[]
    for d in sorted(glob.glob(f"{root}/fold*_seed*")):
        f=f"{d}/analysis/{name}"
        if os.path.exists(f):
            x=pd.read_csv(f); x["seed"]=seed_of(d); fr.append(x)
    return pd.concat(fr),len(fr)
rows=[]
for st,root in ROOTS.items():
    L,nl=rd(root,"localization.csv"); F,nf=rd(root,"faithfulness.csv"); assert nl==15 and nf==15,(st,nl,nf)
    F=F[F.baseline=="blur"].copy(); F["ins_gain"]=F.ins_auc-F.ins_rand; F["del_gain"]=F.del_rand-F.del_auc
    for task in ("seg","cls"):
        ls,fs=L[L.task==task],F[F.task==task]
        M=lambda df,var,col: mat(df[df.variant==var],col)
        srcm={"auroc":ls,"pointing":ls,"mass_ratio":ls,"topk_iou":ls,"ins_gain":fs,"del_gain":fs}
        for name,col,sg in LOC+FAI:
            D=diff(M(srcm[name],"gea",col),M(srcm[name],"gradcam",col),sg); m,lo95,hi95,lo90,hi90=boot(D)
            rows.append(dict(set=st,task=task,measure=name,n_images=D.shape[0],gea_full_minus_gradcam=m,lo95=lo95,hi95=hi95,verdict=v_ni(lo95,hi95,lo90).replace("EA","GEA")))
    print(st,"done",flush=True)
pd.DataFrame(rows).to_csv("/tmp/gea_full_vs_gradcam_main.csv",index=False)
