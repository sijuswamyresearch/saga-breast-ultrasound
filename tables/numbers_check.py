"""Recomputes the numbers quoted in the paper from the frozen result files and prints PASS or FAIL. Run from this folder: python numbers_check.py"""
import pandas as pd, json, math
R="../"; ok=True
def chk(name,val,expect,tol=5e-4):
    global ok
    val=float(val); expect=float(expect); good=abs(val-expect)<=tol; ok&=good; print(("PASS" if good else "FAIL"),name,round(val,4),"expected",expect)
D=pd.read_csv(R+"figures/forest_dice_source.csv")
sr=D[D.contrast=="relu"]; chk("SAGA-ReLU min BUSI",sr[sr.dataset=="BUSI"]["mean"].min(),0.010); chk("SAGA-ReLU max BUSI",sr[sr.dataset=="BUSI"]["mean"].max(),0.024)
chk("SAGA-ReLU min BRA",sr[sr.dataset=="BUS-BRA"]["mean"].min(),0.004); chk("SAGA-ReLU max BRA",sr[sr.dataset=="BUS-BRA"]["mean"].max(),0.007)
chk("n cells interval excludes zero (SAGA-ReLU)",int(((sr.lo95>0)|(sr.hi95<0)).sum()),5,0)
sf=D[D.contrast=="frelu"]; chk("SAGA-FReLU BUSI min",sf[sf.dataset=="BUSI"]["mean"].min(),-0.009); chk("SAGA-FReLU BUSI max",sf[sf.dataset=="BUSI"]["mean"].max(),0.003)
chk("SAGA-FReLU BRA min",sf[sf.dataset=="BUS-BRA"]["mean"].min(),-0.002); chk("SAGA-FReLU BRA max",sf[sf.dataset=="BUS-BRA"]["mean"].max(),0.003)
sk=D[D.contrast=="saga_k1"]; chk("SAGA-k1 min",sk["mean"].min(),0.005); chk("SAGA-k1 max",sk["mean"].max(),0.039); chk("k1 intervals exclude zero",int((sk.lo95>0).sum()),8,0)
# equivalence BUSI U-Net clean 90% interval
s2=pd.read_csv(R+"A3_results/stage2_results.csv"); bq=pd.read_csv(R+"MAIN_results/busi_B20k.csv"); r=bq[(bq.arch=="unet")&(bq.regime=="clean")&(bq.endpoint=="E1")&(bq.comparator=="frelu")].iloc[0]; chk("BUSI U-Net clean SAGA-FReLU lo90",r.lo90,-0.0211,5e-4); chk("hi90",r.hi90,0.0034,5e-4)
b=pd.read_csv(R+"MAIN_results/bra_E1_E2_cells_patient_level.csv"); e=b[(b.endpoint=="E1")&(b["second"].str.endswith("frelu"))]; chk("BRA SAGA-FReLU equivalent cells",int(e.equivalent.sum()),4,0)
a4=pd.read_csv(R+"A4_results/E1_E2_attention_unet.csv"); e=a4[(a4.endpoint=="E1")&(a4.comparator=="au_frelu")]; chk("BUSI AU SAGA-FReLU equivalent cells",int(e.equivalent_pm0p02.sum()),2,0)
p=pd.read_csv(R+"BRA_results/parameter_counts.csv").set_index("arm").n_params
chk("SAGA-FReLU params",p["saga"]-p["frelu"],908416,0); chk("SAGA-FReLU %",100*(p["saga"]-p["frelu"])/p["frelu"],11.2,0.05); chk("FReLU-ReLU %",100*(p["frelu"]-p["relu"])/p["relu"],0.4,0.05); chk("SAGA-ReLU %",100*(p["saga"]-p["relu"])/p["relu"],11.7,0.05)
ef=pd.read_csv(R+"MAIN_results/clean/efficiency.csv").set_index("tag"); chk("latency relu",ef.latency_ms_median["relu"],1.70,0.01); chk("latency frelu",ef.latency_ms_median["frelu"],2.42,0.01); chk("latency saga",ef.latency_ms_median["saga"],3.57,0.01)
chk("mem saga",ef.peak_mem_MB["saga"],179,0.5)
# E2
e2=b[(b.endpoint=="E2")&(b["second"].str.endswith("relu"))]; print(e2[["arch","regime","mean_diff","lo95","hi95"]].round(3).to_string())
for reg,exp in (("clean",0.0512),("mild",-0.0081)):
    m=pd.read_csv(R+f"MAIN_results/{reg}/speckle_paired_test.csv"); m=m[(m.metric=="mean_drop")&(m.other=="relu")].iloc[0]; chk("BUSI U-Net E2 "+reg,m.mean_diff,exp)
# gate
g=pd.read_csv(R+"figures/gate_values_source.csv"); 
for ds in ("BUSI","BUS-BRA"):
    l=g[(g.dataset==ds)&(g.layer=="up4.conv.act2")]; print(ds,"up4 sd range",l.sd.min().round(3),l.sd.max().round(3))
# controls and randomization
s4=pd.read_csv(R+"BRA_results/C5_S4_controls.csv"); chk("BRA clean beaten",int(s4[s4.regime=="clean"].gea_mid_beats.sum()),22,0); chk("BRA mild beaten",int(s4[s4.regime=="mild"].gea_mid_beats.sum()),24,0)
# gate-free
rk=pd.read_csv(R+"GF_results/rank_correlation.csv"); chk("seg full min",rk[(rk.task=="seg")&(rk.pair=="gea__gea_g1")].mean_spearman.min(),0.9998); chk("cls full min",rk[(rk.task=="cls")&(rk.pair=="gea__gea_g1")].mean_spearman.min(),0.972,5e-4); chk("cls full max",rk[(rk.task=="cls")&(rk.pair=="gea__gea_g1")].mean_spearman.max(),0.975,5e-4)
gf=pd.read_csv(R+"GF_results/gate_free_vs_gea.csv").verdict.value_counts(); chk("equivalent",gf["equivalent"],50,0); chk("gate adds",gf["gate adds"],19,0); chk("gate-free better",gf["gate-free better"],15,0); chk("inconclusive",gf["inconclusive"],12,0)
# ablation
A=pd.read_csv(R+"CA_results/ablation_mean_drops.csv"); A=A[A.k==0.01]
for o,lo,hi in (("gea",0.587,0.609),("gea_g1",0.562,0.605),("gradcam",0.094,0.116),("effect",0.056,0.086)):
    x=A[A.order==o].mean_drop; chk(o+" min",x.min(),lo); chk(o+" max",x.max(),hi)
# AB / GM / FR
ab=json.load(open(R+"AB_results/verdicts_AB.json"))["QA_primary_blur"]["by_architecture"]; chk("AB unet share",ab["unet"]["share_better_or_noninferior"],0.5417,1e-3); chk("AB au share",ab["au"]["share_better_or_noninferior"],0.5,1e-3)
ca=pd.read_csv(R+"AB_results/channel_agreement.csv"); x=ca[ca.quantity=="spearman_effect_removal"]["mean"]; chk("agree effect min",x.min(),0.976); chk("agree effect max",x.max(),0.978); z=ca[ca.quantity=="spearman_zero_removal"]["mean"]; chk("agree zero min",z.min(),0.507,1e-3); chk("agree zero max",z.max(),0.533,1e-3)
gm=json.load(open(R+"GM_results/verdicts_GM.json")); chk("G1 bra beaten",gm["G1"]["bra_unet"]["n_beaten"]+gm["G1"]["bra_au"]["n_beaten"],48,0); chk("G1 busi beaten",gm["G1"]["busi_unet"]["n_beaten"]+gm["G1"]["busi_au"]["n_beaten"],44,0)
v=[x for a in gm["G4"].values() for x in a["values"].values()]; chk("G4 min",min(v),0.127,1e-3); chk("G4 max",max(v),0.412,1e-3)
fr=json.load(open(R+"FR_results/verdicts_FR.json")); chk("F1 beaten",sum(x["n_beaten"] for x in fr["F1"].values()),47,0); chk("F4 unet share",fr["F4"]["unet"]["share_equivalent_or_ea_better"],0.219,1e-3); chk("F4 au share",fr["F4"]["au"]["share_equivalent_or_ea_better"],0.125,1e-3)
# smallest effect of interest 0.01: BUSI all >= 0.01, BUS-BRA all < 0.01; one BUSI estimate above 0.02
chk("BUSI min SAGA-ReLU >= 0.01",sr[sr.dataset=="BUSI"]["mean"].min()>=0.0100-1e-4,True,0)
chk("BRA max SAGA-ReLU < 0.01",sr[sr.dataset=="BUS-BRA"]["mean"].max()<0.01,True,0)
chk("BUSI AU clean SAGA-ReLU above 0.02",float(sr[(sr.dataset=="BUSI")&(sr.arch=="Attention U-Net")&(sr.regime=="clean")]["mean"].iloc[0]),0.0244,5e-4)
ps=pd.read_csv(R+"MAIN_results/clean/paired_stats.csv"); r=ps[(ps.metric=="dice_lesion")&(ps.other=="relu")].iloc[0]; chk("BUSI U-Net clean Holm p SAGA-ReLU",r.p_holm_across_methods,0.0327,5e-4)
# local variance control, BUSI U-Net clean, segmentation: run means
loc=pd.read_csv(R+"MAIN_results/clean/interp_localization.csv",header=None,skiprows=3)
fa=pd.read_csv(R+"MAIN_results/clean/interp_faithfulness.csv",header=None,skiprows=3)
lg=loc[(loc[0]=="busi")&(loc[1]=="saga")&(loc[2]=="seg")].set_index(3)[4]
fg=fa[(fa[0]=="busi")&(fa[1]=="saga")&(fa[2]=="seg")&(fa[3]=="blur")].set_index(4)
chk("AUROC localvar",lg["localvar"],0.53,5e-3); chk("AUROC gea_mid",lg["gea_mid"],0.92,5e-3)
chk("ins_auc localvar",fg.loc["localvar",7],0.76,5e-3); chk("ins_auc gea_mid",fg.loc["gea_mid",7],0.86,5e-3)
chk("del_auc localvar",fg.loc["localvar",5],0.58,5e-3); chk("del_auc gea_mid",fg.loc["gea_mid",5],0.42,5e-3)
fm=pd.read_csv(R+"MAIN_results/frelu_minus_relu.csv"); fm=fm[fm.contrast=="frelu_minus_relu"]
chk("FReLU-ReLU min",fm.mean_diff.min(),0.002,5e-4); chk("FReLU-ReLU max",fm.mean_diff.max(),0.023,5e-4); chk("FReLU-ReLU intervals excluding zero",int(((fm.lo95>0)|(fm.hi95<0)).sum()),6,0)
sf=pd.read_csv(R+"MAIN_results/saga_minus_frelu.csv")
chk("equiv 0.02 BUSI",int(sf[sf.dataset=="BUSI"]["equivalent_0.02"].sum()),3,0); chk("equiv 0.02 BRA",int(sf[sf.dataset=="BUS-BRA"]["equivalent_0.02"].sum()),4,0)
chk("equiv 0.01 BUSI",int(sf[sf.dataset=="BUSI"]["equivalent_0.01"].sum()),0,0); chk("equiv 0.01 BRA",int(sf[sf.dataset=="BUS-BRA"]["equivalent_0.01"].sum()),4,0)
b=sf[sf.dataset=="BUSI"]; chk("BUSI larger 90% limit min",float(pd.concat([b.lo90.abs(),b.hi90.abs()],axis=1).max(axis=1).min()),0.012,6e-4); chk("BUSI larger 90% limit max",float(pd.concat([b.lo90.abs(),b.hi90.abs()],axis=1).max(axis=1).max()),0.021,6e-4)
chk("BUSI U-Net clean 90% lo",float(b.iloc[0].lo90),-0.021,6e-4)
ex=[]
for rg in ("clean","mild"):
    q=pd.read_csv(R+f"MAIN_results/{rg}/paired_stats.csv"); q=q[q.metric=="dice_lesion"].set_index("other")
    for a in ("silu","gelu","mish","prelu"): ex.append(q.loc[a,"mean_diff"]); chk(f"{a} {rg} interval includes zero",int(q.loc[a,"ci95_two_level_lo"]<0<q.loc[a,"ci95_two_level_hi"]),1,0)
    for a in ("saga_glimage","saga_glmask"): ex.append(q.loc[a,"mean_diff"]); chk(f"{a} {rg} interval includes zero",int(q.loc[a,"ci95_two_level_lo"]<0<q.loc[a,"ci95_two_level_hi"]),1,0)
    chk(f"relu_se {rg} interval excludes zero",int(q.loc["relu_se","ci95_two_level_hi"]<0),1,0)
chk("SE clean",pd.read_csv(R+"MAIN_results/clean/paired_stats.csv").query("other=='relu_se' and metric=='dice_lesion'").mean_diff.iloc[0],-0.056,6e-4)
chk("SE mild",pd.read_csv(R+"MAIN_results/mild/paired_stats.csv").query("other=='relu_se' and metric=='dice_lesion'").mean_diff.iloc[0],-0.038,6e-4)
g=pd.read_csv(R+"MAIN_results/gate_variants_stage1_validation.csv"); gm=g.groupby(["regime","tag"]).val_dice.mean()
chk("glr10 gate SD clean",g[(g.regime==0.0)&(g.tag=="saga_glr10")].shallow_gate_sd.mean(),0.196,6e-4); chk("glr10 gate SD mild",g[(g.regime==0.025)&(g.tag=="saga_glr10")].shallow_gate_sd.mean(),0.206,6e-4)
for tg in ("saga_b0","saga_bm1","saga_glr10"):
    for rg in (0.0,0.025): chk(f"{tg} {rg} fails 0.01 rule",int(gm[(rg,tg)]>=max(gm[(rg,"saga")],gm[(rg,"frelu")])+0.01),0,0)
sp=pd.read_csv(R+"figures/speckle_curves.csv"); sa=sp[sp.arm.isin(["relu","frelu","saga"])]
pv=lambda d,a,r,arm,l: float(sa[(sa.dataset==d)&(sa.arch==a)&(sa.regime==r)&(sa.arm==arm)&(sa.level==l)].mean_lesion_dice.iloc[0])
chk("BRA clean U-Net relu 0.1",pv("BUS-BRA","U-Net","clean","relu",0.1),0.59,6e-3); chk("BRA clean AU relu 0.1",pv("BUS-BRA","Attention U-Net","clean","relu",0.1),0.66,6e-3)
chk("BRA clean U-Net saga 0.1",pv("BUS-BRA","U-Net","clean","saga",0.1),0.36,6e-3); chk("BRA clean AU saga 0.1",pv("BUS-BRA","Attention U-Net","clean","saga",0.1),0.30,6e-3)
m=sa[sa.regime=="mild"]; w=m.pivot_table(index=["dataset","arch","arm"],columns="level",values="mean_lesion_dice")
chk("mild max drop at 0.1",float((w[0.0]-w[0.1]).max()),0.0095,5e-3); chk("mild min at 0.5",float(w[0.5].min()),0.43,6e-3); chk("mild max at 0.5",float(w[0.5].max()),0.69,6e-3)
ab=pd.read_csv(R+"figures/ablation_curves_source.csv"); g=lambda o,k:ab[(ab.order==o)&(ab.k_percent==k)].mean_drop
chk("GEA 0.1% min",float(g("gea",0.1).min()),0.05,6e-3); chk("GEA 0.1% max",float(g("gea",0.1).max()),0.08,6e-3); chk("GEA 5% min",float(g("gea",5.0).min()),0.73,6e-3); chk("GEA 5% max",float(g("gea",5.0).max()),0.74,6e-3)
chk("gradcam 5% min",float(g("gradcam",5.0).min()),0.50,6e-3); chk("gradcam 5% max",float(g("gradcam",5.0).max()),0.56,6e-3)
chk("random max",float(ab[ab.order=="random"].mean_drop.max()),0.027,3e-3); chk("gea_small max",float(ab[ab.order=="gea_small"].mean_drop.max()),0.003,1e-3)
zp=pd.read_csv(R+"MAIN_results/zeroshot_bus_uclm_paired.csv"); dz=zp[zp.measure=="dice"]; chk("zero-shot Dice intervals including zero",int(((dz.lo95<0)&(dz.hi95>0)).sum()),6,0)
fz=zp[(zp.measure=="fd")]; chk("zero-shot FD intervals excluding zero",int(((fz.lo95>0)|(fz.hi95<0)).sum()),0,0)
k1=pd.read_csv(R+"MAIN_results/k1_minus_relu_B20k.csv"); k1=k1[k1.contrast=="k1_minus_relu"]
chk("k1-ReLU min",k1.mean_diff.min(),-0.028,6e-4); chk("k1-ReLU max",k1.mean_diff.max(),-0.0001,5e-5); chk("k1-ReLU all negative",int((k1.mean_diff<0).sum()),8,0); chk("k1-ReLU intervals excluding zero",int(((k1.lo95>0)|(k1.hi95<0)).sum()),3,0)
gg=pd.read_csv(R+"MAIN_results/gea_vs_gradcam_main.csv")
for st,(ob,gb,ni,inc) in {"unet":(11,5,4,4),"au":(11,5,3,5)}.items():
    v=gg[gg.set.str.startswith(st)].verdict.value_counts()
    chk(f"{st} Grad-CAM better",int(v.get("other better",0)),ob,0); chk(f"{st} GEA better",int(v.get("GEA better",0)),gb,0); chk(f"{st} GEA non-inferior",int(v.get("GEA non-inferior",0)),ni,0); chk(f"{st} inconclusive",int(v.get("inconclusive",0)),inc,0)
gv=pd.read_csv(R+"figures/gate_values_source.csv"); shl=["inc.act1","inc.act2","down1.conv.act1","down1.conv.act2","up3.conv.act1","up3.conv.act2","up4.conv.act1","up4.conv.act2"]
s_=gv[gv.layer.isin(shl)].copy(); s_["ok"]=s_["mean"].between(0.80,0.95)&(s_.sd<0.1)
chk("cells with exactly 7 of 8 shallow layers",int((s_.groupby(["dataset","arch","regime"]).ok.sum()==7).sum()),8,0)
u4=gv[gv.layer=="up4.conv.act2"]; chk("up4.act2 mean below 0.80 cells",int((u4["mean"]<0.80).sum()),6,0); chk("up4.act2 mean min",float(u4["mean"].min()),0.754,6e-4); chk("up4.act2 mean max below 0.8",float(u4[u4["mean"]<0.80]["mean"].max()),0.789,6e-4)
chk("up4.act2 SD min",float(u4.sd.min()),0.207,6e-4); chk("up4.act2 SD max",float(u4.sd.max()),0.299,6e-4)
s1=pd.read_csv(R+"MAIN_results/busi_unet_sanity_summary.csv").query("variant=='gradcam'")[["final_step_mean_spearman","sd_over_runs","max_run"]+["regime","task"]]
s2=pd.read_csv(R+"A4_results/S5_sanity_randomization.csv").query("arm=='au_saga' and variant=='gradcam'").final_step_mean_spearman
s3=pd.read_csv(R+"BRA_results/C5_S5_randomization.csv").query("variant=='gradcam'").final_step_mean_spearman
allv=pd.concat([s1.final_step_mean_spearman,s2,s3]); chk("Grad-CAM randomization sets",len(allv),16,0); chk("Grad-CAM sets failing 0.3",int((allv>=0.3).sum()),1,0)
okv=allv[allv<0.3]; chk("Grad-CAM passing min",float(okv.min()),-0.057,6e-4); chk("Grad-CAM passing max",float(okv.max()),0.024,6e-4)
f1=s1[(s1.regime=="clean")&(s1.task=="seg")].iloc[0]; chk("Grad-CAM U-Net clean seg",float(f1.final_step_mean_spearman),0.347,6e-4); chk("Grad-CAM SD",float(f1.sd_over_runs),0.153,6e-4); chk("Grad-CAM max run",float(f1.max_run),0.605,6e-4)
cvs=json.load(open(R+"MAIN_results/chosen_variant_scores.json"))
chk("selection mid",cvs["gea_mid"],0.3851,5e-5); chk("selection shallow",cvs["gea_shallow"],0.3849,5e-5); chk("selection margin",cvs["gea_mid"]-cvs["gea_shallow"],0.0002,5e-5); chk("selection full",cvs["gea"],0.338,5e-4); chk("selection deep",cvs["gea_deep"],0.264,5e-4)
gf=pd.read_csv(R+"MAIN_results/gea_full_vs_gradcam_main.csv")
for st,(ob,gb) in {"unet":(10,9),"au":(13,6)}.items():
    v=gf[gf.set.str.startswith(st)].verdict.value_counts(); chk(f"{st} full Grad-CAM better",int(v.get("other better",0)),ob,0); chk(f"{st} full GEA better",int(v.get("GEA better",0)),gb,0)
ap=pd.read_csv(R+"MAIN_results/ablation_precision.csv")
g=ap[ap.quantity=="gea"]; chk("ablation n images",int(g.n_images.min()),200,0); chk("ablation GEA max half-width",float(((g.hi95-g.lo95)/2).max()),0.060,6e-3)
d=ap[ap.quantity=="gea minus gradcam"]; chk("diff lower min",float(d.lo95.min()),0.403,6e-4); chk("diff upper max",float(d.hi95.max()),0.556,6e-4)
gg=pd.read_csv(R+"MAIN_results/gea_vs_gradcam_main.csv"); gg["hw"]=(gg.hi95-gg.lo95)/2; ff=gg[gg.measure.isin(["ins_gain","del_gain"])]
chk("faithfulness half-width min",float(ff.hw.min()),0.009,6e-4); chk("faithfulness half-width max",float(ff.hw.max()),0.047,6e-4); chk("faithfulness half-width median",float(ff.hw.median()),0.023,6e-4)
dzf=pd.read_csv(R+"MAIN_results/effect_size_dz.csv")
sx=dzf[dzf.contrast=="saga_minus_relu"]; fx=dzf[dzf.contrast=="frelu_minus_relu"]
chk("dz saga min",float(sx.d_z.min()),0.09,6e-3); chk("dz saga max",float(sx.d_z.max()),0.21,6e-3); chk("dz frelu min",float(fx.d_z.min()),0.04,6e-3); chk("dz frelu max",float(fx.d_z.max()),0.20,6e-3)
chk("dz saga excl0",int(((sx.lo95>0)|(sx.hi95<0)).sum()),7,0); chk("dz frelu excl0",int(((fx.lo95>0)|(fx.hi95<0)).sum()),7,0); chk("dz max cell",float(sx.loc[sx.d_z.idxmax(),"d_z"]),0.207,6e-4)
chk("Hedges max change",float((dzf.d_z-dzf.g_z).abs().max()),0.0006,5e-4); chk("Hedges values changed at 2 dp",int((dzf.d_z.round(2)!=dzf.g_z.round(2)).sum()),1,0)
ad=pd.read_csv(R+"MAIN_results/abs_dice.csv")
def rng(ds,arm): x=ad[(ad.dataset==ds)&(ad.arm==arm)].mean_dice; return float(x.min()),float(x.max())
for ds,arm,lo,hi in (("BUSI","saga",0.726,0.736),("BUS-BRA","saga",0.879,0.887),("BUSI","relu",0.711,0.723),("BUS-BRA","relu",0.874,0.880)):
    l,h=rng(ds,arm); chk(f"abs Dice {ds} {arm} min",l,lo,6e-4); chk(f"abs Dice {ds} {arm} max",h,hi,6e-4)
mf=pd.read_csv(R+"MAIN_results/meanfill_sensitivity.csv")
pv=mf.pivot_table(index=["dataset","arch","regime","task","baseline"],columns="variant",values=["ins_gain","del_gain"])
for m,b,n in (("ins_gain","blur",12),("ins_gain","mean",4),("del_gain","blur",3),("del_gain","mean",4)):
    q=pv[m].xs(b,level="baseline"); chk(f"mean-fill {m} {b} GEA-mid > Grad-CAM",int((q.gea_mid>q.gradcam).sum()),n,0)
ef=pd.read_csv(R+"MAIN_results/clean/efficiency.csv").set_index("tag"); chk("FReLU latency above ReLU (percent)",float((ef.loc["frelu","latency_ms_median"]/ef.loc["relu","latency_ms_median"]-1)*100),42,0.5)
print("ALL PASS" if ok else "SOME FAIL")
