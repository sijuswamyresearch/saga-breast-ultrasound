"""Builds the LaTeX tables of the paper from the frozen result files. Run from this folder: python make_tables.py"""
import pandas as pd, json
R="../"
def fmt(x,d=3):
    s=f"{x:+.{d}f}"
    if s in("+0.000","-0.000"): s="0.000"
    return s.replace("-","$-$")
def cell(r,d=3): return f"{fmt(r['mean'],d)} [{fmt(r.lo95,d)}, {fmt(r.hi95,d)}]"
out=[]
# --- parameters
p=pd.read_csv(R+"BRA_results/parameter_counts.csv").set_index("arm")["n_params"]
def row(a,n): return f"{n} & {p[a]:,}".replace(","," ")+f" & {p[a]-p[a.replace('saga_k1','relu').replace('saga','relu').replace('frelu','relu')] if a not in('relu','au_relu') else 0:,}".replace(","," ")+" \\\\"
rows=[]
for pre,net in (("","U-Net"),("au_","Attention U-Net")):
    base=p[pre+"relu"]
    for a,n in (("relu","ReLU"),("frelu","FReLU"),("saga","SAGA"),("saga_k1","SAGA-k1")):
        v=p[pre+a]; rows.append((f"{net} & {n} & {v:,} & "+("--" if v==base else f"{v-base:+,} ({100*(v-base)/base:+.1f}\\%)")+" \\\\").replace(","," "))
out.append("\\begin{table}[t]\n\\centering\n\\small\n\\caption{Parameter counts of the eight networks. The last column gives the difference from ReLU in the same network.}\n\\label{tab:params}\n\\begin{tabular}{llrr}\n\\toprule\nNetwork & Activation & Parameters & Difference \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
# --- dice
D=pd.read_csv(R+"figures/forest_dice_source.csv")
rows=[]
for d in ("BUSI","BUS-BRA"):
    for a in ("U-Net","Attention U-Net"):
        for r in ("clean","mild"):
            s=D[(D.dataset==d)&(D.arch==a)&(D.regime==r)].set_index("contrast")
            rows.append(f"{d} & {a} & {r} & "+" & ".join(cell(s.loc[c],4 if d=="BUS-BRA" else 3) for c in ("relu","frelu","saga_k1"))+" \\\\")
        if not(d=="BUS-BRA" and a=="Attention U-Net"): rows.append("\\addlinespace")
out.append("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\caption{Difference in lesion Dice, SAGA minus the comparator, with 95\\% bootstrap intervals. Positive values favour SAGA. Each setting has 15 runs per arm. BUSI values have three decimals and BUS-BRA values four, so that the sign of each interval limit is visible.}\n\\label{tab:dice}\n\\resizebox{\\textwidth}{!}{\\begin{tabular}{lllccc}\n\\toprule\nDataset & Network & Training & SAGA $-$ ReLU & SAGA $-$ FReLU & SAGA $-$ SAGA-k1 \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
# --- E2
b=pd.read_csv(R+"MAIN_results/bra_E1_E2_cells_patient_level.csv"); b=b[b.endpoint=="E2"]
a4=pd.read_csv(R+"A4_results/E1_E2_attention_unet.csv"); a4=a4[a4.endpoint=="E2"]
un={}
for reg in ("clean","mild"):
    m=pd.read_csv(R+f"MAIN_results/{reg}/speckle_paired_test.csv"); m=m[(m.metric=="mean_drop")&(m.other.isin(["relu","frelu"]))].set_index("other"); un[reg]=m
BB=pd.read_csv(R+"MAIN_results/busi_B20k.csv")
def bb_row(arch,reg,ep,comp): return BB[(BB.arch==arch)&(BB.regime==reg)&(BB.endpoint==ep)&(BB.comparator==comp)].iloc[0]
def c4(d,hi="hi95",lo="lo95",mean="mean_diff"): return f"{fmt(d[mean])} [{fmt(d[lo])}, {fmt(d[hi])}]"
rows=[]
for ds in ("BUSI","BUS-BRA"):
    for arch in ("U-Net","Attention U-Net"):
        for reg in ("clean","mild"):
            vals=[]
            for comp in ("relu","frelu"):
                if ds=="BUSI" and arch=="U-Net":
                    d=bb_row("unet",reg,"E2",comp); vals.append(c4(d))
                elif ds=="BUSI":
                    d=bb_row("au",reg,"E2",comp); vals.append(c4(d))
                else:
                    ar="unet" if arch=="U-Net" else "au"; pre="" if ar=="unet" else "au_"
                    sel=b[(b.arch==ar)&(b.regime==reg)&(b["first"]==pre+"saga")&(b["second"]==pre+comp)]
                    assert len(sel)==1,(ar,reg,comp,len(sel)); d=sel.iloc[0]; vals.append(c4(d))
            rows.append(f"{ds} & {arch} & {reg} & "+" & ".join(vals)+" \\\\")
        if not(ds=="BUS-BRA" and arch=="Attention U-Net"): rows.append("\\addlinespace")
out.append("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\caption{Change in the mean Dice drop under test-time speckle (E2), comparator minus SAGA, with 95\\% bootstrap intervals. Positive values mean SAGA loses less Dice.}\n\\label{tab:e2}\n\\begin{tabular}{lllcc}\n\\toprule\nDataset & Network & Training & ReLU $-$ SAGA & FReLU $-$ SAGA \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
# --- ablation
A=pd.read_csv(R+"CA_results/ablation_mean_drops.csv"); A=A[A.k==0.01]
lab={"gea":"GEA","gea_g1":"GEA, gate divided out","gradcam":"Grad-CAM-style channel score","effect":"Effect magnitude","gea_small":"Smallest $|$GEA$|$ (negative control)"}
sets=["unet_clean","unet_mild","au_clean","au_mild"]
rows=[f"{l} & "+" & ".join(f"{A[(A.set==s)&(A.order==k)].mean_drop.iloc[0]:.3f}".replace("-0.000","0.000") for s in sets)+" \\\\" for k,l in lab.items()]
rows.append("Random order & "+" & ".join(f"{A[(A.set==s)].mean_random_drop.iloc[0]:.3f}" for s in sets)+" \\\\")
out.append("\\begin{table}[t]\n\\centering\n\\small\n\\caption{Mean drop in lesion Dice when the top 1 percent of channels (29 of 2,944) are ablated in each ranking, BUSI test lesion images.}\n\\label{tab:ablation}\n\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{U-Net} & \\multicolumn{2}{c}{Attention U-Net} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nRanking & clean & mild & clean & mild \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
for name,block in zip(("params","dice","e2","ablation"),out): open(f"tables_generated_{name}.tex","w",encoding="utf-8").write("% Generated by make_tables.py from the frozen result files. Do not edit by hand.\n"+block)
# --- counts used in the text (printed for the numbers check)
s4a=pd.read_csv(R+"A4_results/S4_controls.csv"); s4a=s4a[s4a.baseline=="blur"]
print("AU S4 (blur) beaten:", s4a.groupby("regime").gea_mid_beats.agg(["sum","count"]).to_dict())
s4b=pd.read_csv(R+"BRA_results/C5_S4_controls.csv"); print("BRA S4 beaten:", s4b.groupby(["arch","regime"]).gea_mid_beats.agg(["sum","count"]).to_dict())
r=pd.read_csv(R+"BRA_results/C5_S5_randomization.csv"); print("BRA rand gea seg:", r[(r.variant=="gea")&(r.task=="seg")].set_index(["arch","regime"]).final_step_mean_spearman.round(3).to_dict())
r=pd.read_csv(R+"A4_results/S5_sanity_randomization.csv"); print("AU rand gea seg:", r[(r.variant=="gea")&(r.task=="seg")&(r.arm=="au_saga")].set_index("regime").final_step_mean_spearman.round(3).to_dict())
print("E2 table rows:\n"+"\n".join(rows[:0]))
# --- supplementary table S1: Wilcoxon and Holm p-values for E1 (SAGA versus ReLU and FReLU)
def pf(p): return "$<$0.001" if p<0.001 else f"{p:.3f}"
rows=[]
for reg in ("clean","mild"):
    m=pd.read_csv(R+f"MAIN_results/{reg}/paired_stats.csv"); m=m[(m.metric=="dice_lesion")&m.other.isin(["relu","frelu"])].set_index("other")
    for comp,nm in (("relu","ReLU"),("frelu","FReLU")):
        r=m.loc[comp]; q=bb_row("unet",reg,"E1",comp); rows.append((f"BUSI & U-Net & {reg} & {nm} & {fmt(q.mean_diff)} [{fmt(q.lo95)}, {fmt(q.hi95)}] & {pf(r.p_wilcoxon_image_means)} & {pf(r.p_holm_across_methods)} \\\\",r.p_wilcoxon_image_means<0.05,q.lo95<=0<=q.hi95))
a4=pd.read_csv(R+"A4_results/E1_E2_attention_unet.csv"); a4=a4[a4.endpoint=="E1"]
for reg in ("clean","mild"):
    for comp,nm in (("au_relu","ReLU"),("au_frelu","FReLU")):
        r=a4[(a4.regime==reg)&(a4.comparator==comp)].iloc[0]; q=bb_row("au",reg,"E1",comp.replace("au_","")); rows.append((f"BUSI & Attention U-Net & {reg} & {nm} & {fmt(q.mean_diff)} [{fmt(q.lo95)}, {fmt(q.hi95)}] & {pf(r.p_wilcoxon)} & {pf(r.p_holm)} \\\\",r.p_wilcoxon<0.05,q.lo95<=0<=q.hi95))
bb=pd.read_csv(R+"MAIN_results/bra_E1_E2_cells_patient_level.csv"); bb=bb[bb.endpoint=="E1"]
for ar,an in (("unet","U-Net"),("au","Attention U-Net")):
    for reg in ("clean","mild"):
        for comp,nm in (("relu","ReLU"),("frelu","FReLU")):
            pre="" if ar=="unet" else "au_"
            r=bb[(bb.arch==ar)&(bb.regime==reg)&(bb["first"]==pre+"saga")&(bb["second"]==pre+comp)].iloc[0]
            rows.append((f"BUS-BRA & {an} & {reg} & {nm} & {fmt(r.mean_diff,4)} [{fmt(r.lo95,4)}, {fmt(r.hi95,4)}] & {pf(r.p_wilcoxon)} & {pf(r.p_holm)} \\\\",r.p_wilcoxon<0.05,r.lo95<=0<=r.hi95))
tab="\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\caption*{Table S2. Lesion Dice difference (SAGA minus comparator), Wilcoxon p-value on per-image means and Holm-corrected p-value. The Holm family is the nine comparators of the BUSI U-Net study and the two comparators of each other regime and network. The interval decides.}\n\\resizebox{\\textwidth}{!}{\\begin{tabular}{lllllll}\n\\toprule\nDataset & Network & Training & Comparator & Difference [95\\% interval] & Wilcoxon p & Holm p \\\\\n\\midrule\n"+"\n".join(r[0] for r in rows)+"\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
open("tables_generated_s1.tex","w",encoding="utf-8").write("% Generated by make_tables.py\n"+tab)
print("cells where Wilcoxon p<0.05 but the interval includes zero:",sum(1 for r in rows if r[1] and r[2]))

# --- exploratory: other activations (BUSI U-Net, fold 0) and gate variants (validation images)
names=[("silu","SiLU"),("gelu","GELU"),("mish","Mish"),("prelu","PReLU"),("relu_se","ReLU with SE block"),("saga_glimage","SAGA, gate loss on image label"),("saga_glmask","SAGA, gate loss on lesion mask")]
S={r:pd.read_csv(R+f"MAIN_results/{r}/paired_stats.csv") for r in ("clean","mild")}
rows=[]
for a,n in names:
    cs=[]
    for r in ("clean","mild"):
        q=S[r]; q=q[(q.other==a)&(q.metric=="dice_lesion")].iloc[0]
        assert q.n_images==77 and q.n_runs==3
        cs.append(f"{fmt(q.mean_diff)} [{fmt(q.ci95_two_level_lo)}, {fmt(q.ci95_two_level_hi)}]")
    rows.append(f"{n} & "+" & ".join(cs)+" \\\\")
t1="\\begin{table}[t]\n\\centering\n\\small\n\\caption{Exploratory comparison with other activations on BUSI with the U-Net, fold 0 only. Lesion Dice difference, SAGA minus the listed arm, with 95\\% bootstrap intervals (77 test images, 3 seeds per arm). Positive values favour SAGA.}\n\\label{tab:explore_act}\n\\begin{tabular}{lcc}\n\\toprule\nArm & Clean training & Mild speckle training \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
G=pd.read_csv(R+"MAIN_results/gate_variants_stage1_validation.csv")
arms=[("frelu","FReLU (gate fixed at 1)","1"),("saga","SAGA, default (bias 2)","0.88"),("saga_b0","SAGA, bias 0","0.50"),("saga_bm1","SAGA, bias $-1$","0.27"),("saga_glr10","SAGA, gate learning rate $\\times10$","0.88")]
rows=[]
for t,n,g0 in arms:
    c=[]
    for r in (0.0,0.025):
        x=G[(G.regime==r)&(G.tag==t)]; assert len(x)==3
        c.append((x.val_dice.mean(), x.shallow_gate_sd.mean() if t!="frelu" else float("nan")))
    sd=lambda v:"--" if v!=v else f"{v:.3f}"
    rows.append(f"{n} & {g0} & {c[0][0]:.3f} & {sd(c[0][1])} & {c[1][0]:.3f} & {sd(c[1][1])} \\\\")
t2="\\begin{table}[t]\n\\centering\n\\small\n\\caption{Gate variants tried on validation images (BUSI, U-Net, fold 0, 3 seeds). Mean validation lesion Dice and standard deviation (SD) of the gate values in the shallow layers. No test image was used.}\n\\label{tab:explore_gate}\n\\begin{tabular}{lccccc}\n\\toprule\n & Initial & \\multicolumn{2}{c}{Clean training} & \\multicolumn{2}{c}{Mild speckle training} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nArm & gate & Dice & Gate SD & Dice & Gate SD \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open("tables_generated_explore_act.tex","w",encoding="utf-8").write("% Generated by make_tables.py\n"+t1)
open("tables_generated_explore_gate.tex","w",encoding="utf-8").write("% Generated by make_tables.py\n"+t2)

# --- exploratory external check: BUSI-trained U-Nets on BUS-UCLM (no fine-tuning)
import numpy as np
Z=pd.read_csv(R+"MAIN_results/zeroshot_bus_uclm_runs.csv")
rows=[]; rng=np.random.default_rng(0); diffs={}
for reg in (0.0,0.025):
    P=lambda col:Z[(Z.aug_speckle==reg)&Z.tag.isin(["relu","frelu","saga"])].pivot(index="run",columns="tag",values=col)
    pd_,pf_=P("dice_lesion"),P("false_det_rate_normal"); assert len(pd_)==15
    for a,b in (("saga","relu"),("frelu","relu"),("saga","frelu")):
        for nm,p in (("dice",pd_),("fd",pf_)):
            x=(p[a]-p[b]).values; bs=[rng.choice(x,15).mean() for _ in range(20000)]
            diffs[(reg,a,b,nm)]=(x.mean(),*np.percentile(bs,[2.5,97.5]))
pd.DataFrame([dict(regime=k[0],first=k[1],second=k[2],measure=k[3],mean_diff=v[0],lo95=v[1],hi95=v[2]) for k,v in diffs.items()]).to_csv(R+"MAIN_results/zeroshot_bus_uclm_paired.csv",index=False)
def ms(reg,t,col):
    x=Z[(Z.aug_speckle==reg)&(Z.tag==t)][col]; return f"{x.mean():.3f} ({x.std():.3f})"
rows=[]
for t,n in (("relu","ReLU"),("frelu","FReLU"),("saga","SAGA")):
    rows.append(f"{n} & "+" & ".join(ms(r,t,c) for r in (0.0,0.025) for c in ("dice_lesion","false_det_rate_normal"))+" \\\\")
dr=[]
for a,b,n in (("saga","relu","SAGA minus ReLU"),("frelu","relu","FReLU minus ReLU"),("saga","frelu","SAGA minus FReLU")):
    cs=[]
    for r in (0.0,0.025):
        for m in ("dice","fd"):
            v=diffs[(r,a,b,m)]; cs.append(f"{fmt(v[0])} [{fmt(v[1])}, {fmt(v[2])}]")
    dr.append(f"{n} & "+" & ".join(cs)+" \\\\")
t3="\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\caption{Exploratory external check of the BUSI-trained U-Nets on BUS-UCLM without fine-tuning (264 lesion images, 419 normal images). Upper block: mean over 15 runs with the standard deviation in brackets. Lower block: mean paired difference over the 15 runs (same fold and seed) with a 95\\% bootstrap interval over runs. False detection is the share of normal images with predicted area above 0.1 percent of the image.}\n\\label{tab:external}\n\\resizebox{\\textwidth}{!}{\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Clean training} & \\multicolumn{2}{c}{Mild speckle training} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nArm & Lesion Dice & False detection & Lesion Dice & False detection \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\midrule\n"+"\n".join(dr)+"\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
open("tables_generated_external.tex","w",encoding="utf-8").write("% Generated by make_tables.py\n"+t3)

# --- Table S2: SAGA-k1 minus ReLU
K=pd.read_csv(R+"MAIN_results/k1_minus_relu_B20k.csv"); K=K[K.contrast=="k1_minus_relu"]
rows=[]
for d in ("BUSI","BUS-BRA"):
    for a,an in (("unet","U-Net"),("au","Attention U-Net")):
        for r in ("clean","mild"):
            x=K[(K.dataset==d)&(K.arch==a)&(K.regime==r)].iloc[0]; dd=4 if d=="BUS-BRA" else 3
            rows.append(f"{d} & {an} & {r} & {fmt(x.mean_diff,dd)} [{fmt(x.lo95,dd)}, {fmt(x.hi95,dd)}] \\\\")
s2="\\begin{table}[H]\n\\centering\n\\small\n\\caption*{Table S4. Lesion Dice difference, SAGA-k1 minus ReLU, with 95\\% bootstrap intervals (images or patients by seeds, 20,000 resamples). Negative values favour ReLU. The control keeps the gate and removes the spatial neighbourhood of the operator.}\n\\begin{tabular}{lllc}\n\\toprule\nDataset & Network & Training & SAGA-k1 $-$ ReLU \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open("tables_generated_s2.tex","w",encoding="utf-8").write("% Generated by make_tables.py\n"+s2)

dz=pd.read_csv(R+"MAIN_results/effect_size_dz.csv")
def fm(x): return ("$-$" if x<0 else "")+f"{abs(x):.2f}"
rows=[]
for ds,dn in (("BUSI","BUSI"),("BUS-BRA","BUS-BRA")):
    for arch,an in (("unet","U-Net"),("au","Attention U-Net")):
        for reg in ("clean","mild"):
            cells=[]
            for c in ("saga_minus_relu","frelu_minus_relu","k1_minus_relu"):
                r=dz[(dz.dataset==ds)&(dz.arch==arch)&(dz.regime==reg)&(dz.contrast==c)].iloc[0]
                cells.append(f"{fm(r.d_z)} [{fm(r.lo95)}, {fm(r.hi95)}]")
            rows.append(f"{dn} & {an} & {reg} & "+" & ".join(cells)+" \\\\")
s3="\\begin{table}[H]\n\\centering\n\\small\n\\caption*{Table S3. Paired standardized effect size (Cohen's $d_z$) of the lesion Dice difference against ReLU, with 95\\% percentile bootstrap intervals over images (BUSI) or patients (BUS-BRA), 20,000 resamples. Seeds are averaged within a unit, so the intervals leave out seed variation. Negative values favour ReLU.}\n\\begin{tabular}{lllccc}\n\\toprule\nDataset & Network & Training & SAGA $-$ ReLU & FReLU $-$ ReLU & SAGA-k1 $-$ ReLU \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
open("tables_generated_s3.tex","w",encoding="utf-8").write("% Generated by make_tables.py\n"+s3)

# --- Table S1: absolute lesion Dice of each arm
AD=pd.read_csv(R+"MAIN_results/abs_dice.csv")
rows=[]
for ds in ("BUSI","BUS-BRA"):
    for arch,an in (("unet","U-Net"),("au","Attention U-Net")):
        for reg in ("clean","mild"):
            cells=[]
            for arm in ("relu","frelu","saga","saga_k1"):
                r=AD[(AD.dataset==ds)&(AD.arch==arch)&(AD.regime==reg)&(AD.arm==arm)].iloc[0]
                cells.append(f"{r.mean_dice:.3f} ({r.sd_run_means:.3f})")
            rows.append(f"{ds} & {an} & {reg} & "+" & ".join(cells)+" \\\\")
s4="\\begin{table}[H]\n\\centering\n\\small\n\\caption*{Table S1. Mean lesion Dice of each arm in the eight settings, with the standard deviation of the 15 run means (five folds, three seeds) in brackets. The mean is taken over lesion images and seeds, which is the basis of the differences in Table 1.}\n\\begin{tabular}{lllllll}\n\\toprule\nDataset & Network & Training & ReLU & FReLU & SAGA & SAGA-k1 \\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open("tables_generated_s4.tex","w",encoding="utf-8").write("% Generated by make_tables.py\n"+s4)

# Supplementary tables are placed in the order they appear, after the heading (float package, fixed position)
for n in (1,2,3,4):
    fn=f"tables_generated_s{n}.tex"; x=open(fn,encoding="utf-8").read()
    x=x.replace("\\begin{table*}[t]","\\begin{table}[H]").replace("\\begin{table}[t]","\\begin{table}[H]").replace("\\end{table*}","\\end{table}")
    open(fn,"w",encoding="utf-8").write(x)
