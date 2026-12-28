"""Protocol A4.9 / A4.9.10 scoring.  Run ONCE, after all 240 Stage 2 runs have finished.  Reads only saved result files (no retraining).
Usage:  python score_BRA.py [--gate_values]      (--gate_values needs a forward pass over the test images, for C4)
Writes study_BRA/results/*.csv, verdicts_BRA.json and results_BRA.md.  Every pre-specified outcome is written, including failures.
Definitions (A4.9.10.5 and sub-addendum A4.9.11, written before any training):
  * Cell = one architecture (unet, au) in one regime (clean 0.0, mild 0.025).  Four cells.  U-Net arms: relu, frelu, saga, saga_k1.  AU arms: au_*.
  * E1 = lesion Dice on all test images (every BUS-BRA image holds a lesion).  Two-level bootstrap (images, then seeds), 2000 draws, seed 0,
    95% percentile interval, 90% for equivalence.  better: lower 95% bound > 0.  worse: upper 95% bound < 0.  equivalent: 90% interval inside +-0.02.
  * Holm correction across SAGA-minus-ReLU and SAGA-minus-FReLU within each cell.  Wilcoxon p on image means is shown, the interval decides.
  * C1 replicated: SAGA-minus-FReLU equivalent in >= 3 of 4 cells and better in none.  Contradicted: better in any cell.  Otherwise undecided.
  * C2 (SAGA and FReLU, each against ReLU): supported if better in >= 2 cells and worse in none.  Else not supported if the point estimate is <= 0 in >= 2 cells.
    Else partly supported.  The first matching rule applies.
  * C3 supported: SAGA-minus-k1 better in >= 3 of 4 cells.
  * C4 (descriptive): S3 rule of A4.3 on the SAGA and AU-SAGA arms: shallow layers (stride <= 2) with run-averaged gate mean in [0.80, 0.95] and SD < 0.1.
  * C5: S4 (GEA-mid beats Sobel and random on 12 comparisons per regime, blur baseline, lower 95% bound > 0) and S5 (full-layer GEA final-step mean Spearman
    < 0.3, segmentation) for the SAGA and AU-SAGA arms.
  * E2 = comparator minus SAGA in the mean Dice drop over test-time speckle levels > 0 (positive = SAGA loses less).  Secondary, no Holm.
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

A = "/dist_home/siju/AFS"; MARGIN = 0.02
REG = {"clean": "0.0", "mild": "0.025"}
ARCH = {"unet": dict(relu="relu", frelu="frelu", saga="saga", k1="saga_k1"), "au": dict(relu="au_relu", frelu="au_frelu", saga="au_saga", k1="au_saga_k1")}
p = argparse.ArgumentParser(); p.add_argument("--gate_values", action="store_true"); p.add_argument("--allow_partial", action="store_true")
p.add_argument("--study", default=f"{A}/study_BRA", help="only for dry runs on mock data"); p.add_argument("--folds_csv", default=f"{A}/BUS-BRA/folds.csv"); p.add_argument("--expected", type=int, default=15)
a = p.parse_args(); STUDY = a.study; OUT = f"{STUDY}/results"; os.makedirs(OUT, exist_ok=True)


def boot(M, qs=(2.5, 97.5), n_boot=2000, seed=0):
    n, s = M.shape; rng = np.random.default_rng(seed); v = np.empty(n_boot)
    for b in range(n_boot):
        v[b] = M[np.ix_(rng.integers(0, n, n), rng.integers(0, s, s))].mean()
    return float(M.mean()), [float(np.percentile(v, q)) for q in qs]


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def wilcox(M):
    d = M.mean(axis=1)
    return float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0


def mat(df, val):
    return df.pivot_table(index="id", columns="seed", values=val, aggfunc="mean")


def diff(Ma, Mb, sign=1.0):
    ids, cols = Ma.index.intersection(Mb.index), Ma.columns.intersection(Mb.columns)
    return (sign * (Ma.loc[ids, cols] - Mb.loc[ids, cols])).dropna(how="any").values


def seed_of(d):
    return int(d.rsplit("seed", 1)[1])


def fold_of(d):
    return int(d.rsplit("fold", 1)[1].split("_")[0])


# ----------------------------------------------------------------------------- inventory
DATA, status = {}, []
for reg in REG:
    for arm in sum([list(v.values()) for v in ARCH.values()], []):
        dirs = sorted(glob.glob(f"{STUDY}/reg{REG[reg]}/runs/busi/{arm}/fold*_seed*"))
        ok = [d for d in dirs if os.path.exists(d + "/per_image.csv") and not os.path.exists(d + "/FAILED") and os.path.exists(d + "/analysis/_done.json")]
        DATA[(reg, arm)] = ok; status.append(dict(regime=reg, arm=arm, runs_found=len(ok), runs_expected=a.expected))
pd.DataFrame(status).to_csv(f"{OUT}/run_inventory.csv", index=False)
bad = [s for s in status if s["runs_found"] != s["runs_expected"]]
if bad and not a.allow_partial:
    print(pd.DataFrame(bad).to_string()); sys.exit("Incomplete runs: scoring stops (use --allow_partial only for a dry run, never for the reported result).")

META = pd.read_csv(a.folds_csv).set_index("stem")


def lesion_dice(reg, arm, ids=None):
    rows = []
    for d in DATA[(reg, arm)]:
        t = pd.read_csv(d + "/per_image.csv"); t = t[t["label"] > 0]
        if ids is not None:
            t = t[t["id"].isin(ids)]
        rows.append(pd.DataFrame(dict(id=t["id"], seed=seed_of(d), v=t["dice"])))
    return mat(pd.concat(rows), "v")


def speckle_drop(reg, arm):
    rows = []
    for d in DATA[(reg, arm)]:
        fs = {float(os.path.basename(f)[len("speckle_per_image_"):-4]): pd.read_csv(f).set_index("id") for f in glob.glob(d + "/analysis/speckle_per_image_*.csv")}
        lv = sorted(l for l in fs if l > 0); base = fs[0.0]; keep = base.index[base["label"] > 0]
        m = sum(base.loc[keep, "dice"] - fs[l].loc[keep, "dice"] for l in lv) / len(lv)
        rows.append(pd.DataFrame(dict(id=keep, seed=seed_of(d), v=m.values)))
    return mat(pd.concat(rows), "v")


def per_image_all(reg, arm):
    rows = []
    for d in DATA[(reg, arm)]:
        t = pd.read_csv(d + "/per_image.csv"); t["seed"] = seed_of(d); t["fold"] = fold_of(d); rows.append(t)
    return pd.concat(rows)


def analysis_csv(reg, arm, name):
    rows = []
    for d in DATA[(reg, arm)]:
        t = pd.read_csv(f"{d}/analysis/{name}"); t["seed"] = seed_of(d); t["run"] = os.path.basename(d); rows.append(t)
    return pd.concat(rows)


def flags(D):
    mu, (lo, hi) = boot(D); _, (l90, h90) = boot(D, qs=(5, 95))
    return dict(n_images=D.shape[0], n_seeds=D.shape[1], mean_diff=mu, lo95=lo, hi95=hi, lo90=l90, hi90=h90, better=bool(lo > 0), worse=bool(hi < 0),
                equivalent=bool(l90 > -MARGIN and h90 < MARGIN), p_wilcoxon=wilcox(D))


V = {}
# ----------------------------------------------------------------------------- E1 and E2 per cell
rows = []
for arch, A_ in ARCH.items():
    for reg in REG:
        for ep in ("E1", "E2"):
            tmp = []
            pairs = [("saga", "relu"), ("saga", "frelu"), ("frelu", "relu"), ("saga", "k1")]
            for x, y in pairs:
                if ep == "E1":
                    D = diff(lesion_dice(reg, A_[x]), lesion_dice(reg, A_[y]), +1.0)
                else:
                    if x != "saga":
                        continue
                    D = diff(speckle_drop(reg, A_[y]), speckle_drop(reg, A_[x]), +1.0)
                tmp.append(dict(arch=arch, regime=reg, endpoint=ep, first=A_[x], second=A_[y], **flags(D)))
            main_ = [r for r in tmp if r["first"] == A_["saga"] and r["second"] in (A_["relu"], A_["frelu"])]
            for r, h in zip(main_, holm([r["p_wilcoxon"] for r in main_])):
                r["p_holm"] = float(h)
            rows += tmp
E = pd.DataFrame(rows); E.to_csv(f"{OUT}/E1_E2_cells.csv", index=False); print(E.round(4).to_string())


def cell_rows(first, second):
    return E[(E.endpoint == "E1") & (E["first"].str.replace("au_", "") == first) & (E["second"].str.replace("au_", "") == second)]


# ----------------------------------------------------------------------------- C1, C2, C3
r = cell_rows("saga", "frelu"); nb, ne = int(r.better.sum()), int(r.equivalent.sum())
V["C1"] = dict(rule="SAGA minus FReLU: equivalent in >=3 of 4 cells and better in none", n_cells=len(r), n_equivalent=ne, n_better=nb, n_worse=int(r.worse.sum()),
               verdict="contradicted" if nb > 0 else ("replicated" if ne >= 3 else "undecided"))
for name, x in (("C2_saga", "saga"), ("C2_frelu", "frelu")):
    r = cell_rows(x, "relu"); nb, nw, np_ = int(r.better.sum()), int(r.worse.sum()), int((r.mean_diff <= 0).sum())
    V[name] = dict(rule=f"{x} minus ReLU: supported if better in >=2 cells and worse in none; not supported if point estimate <=0 in >=2 cells; else partly", n_cells=len(r),
                   n_better=nb, n_worse=nw, n_point_le_0=np_, verdict="supported" if (nb >= 2 and nw == 0) else ("not supported" if np_ >= 2 else "partly supported"))
r = E[(E.endpoint == "E1") & (E["second"].str.endswith("saga_k1"))]
V["C3"] = dict(rule="SAGA minus SAGA-k1 better in >=3 of 4 cells", n_cells=len(r), n_better=int(r.better.sum()), verdict="supported" if int(r.better.sum()) >= 3 else "not supported")

# ----------------------------------------------------------------------------- C5: S4 and S5 on the SAGA arms
def loc_long(reg, arm):
    return analysis_csv(reg, arm, "localization.csv")


def faith_long(reg, arm, bl="blur"):
    t = analysis_csv(reg, arm, "faithfulness.csv"); return t[t["baseline"] == bl].copy()


s4, san = [], []
for arch, A_ in ARCH.items():
    arm = A_["saga"]
    for reg in REG:
        L = loc_long(reg, arm); F_ = faith_long(reg, arm, "blur")
        for task in ("seg", "cls"):
            l, f = L[L.task == task], F_[F_.task == task]
            M = lambda df, var, col: mat(df[df.variant == var], col)
            for ctrl in ("sobel", "random"):
                for name, df, col, sg in (("auroc", l, "auroc", 1.0), ("ins_auc", f, "ins_auc", 1.0), ("del_auc", f, "del_auc", -1.0)):
                    D = diff(M(df, "gea_mid", col), M(df, ctrl, col), sg); mu, (lo, hi) = boot(D)
                    s4.append(dict(arch=arch, regime=reg, task=task, control=ctrl, measure=name, n_images=D.shape[0], mean_better_for_gea_mid=mu, lo95=lo, hi95=hi, gea_mid_beats=bool(lo > 0)))
        S = analysis_csv(reg, arm, "sanity_randomization.csv")
        for task in ("seg", "cls"):
            t = S[S.task == task]; last = t[t.step == t.step.max()]
            for v, g in last.groupby("variant"):
                m_ = float(g.groupby("run").spearman.mean().mean())
                san.append(dict(arch=arch, regime=reg, task=task, variant=v, final_step_mean_spearman=m_, n_runs=g.run.nunique(), passes_lt_0p3=bool(m_ < 0.3)))
s4, san = pd.DataFrame(s4), pd.DataFrame(san); s4.to_csv(f"{OUT}/C5_S4_controls.csv", index=False); san.to_csv(f"{OUT}/C5_S5_randomization.csv", index=False)
V["C5_S4"] = {}; V["C5_S5"] = {}
for arch in ARCH:
    for reg in REG:
        g = s4[(s4.arch == arch) & (s4.regime == reg)]
        V["C5_S4"][f"{arch}_{reg}"] = dict(n=int(len(g)), n_beaten=int(g.gea_mid_beats.sum()), verdict="replicated" if bool(g.gea_mid_beats.all()) else "not replicated",
                                           failed=g[~g.gea_mid_beats][["task", "control", "measure"]].to_dict("records"))
        q = san[(san.arch == arch) & (san.regime == reg) & (san.variant == "gea") & (san.task == "seg")]
        V["C5_S5"][f"{arch}_{reg}"] = dict(seg_final_step_spearman=float(q.final_step_mean_spearman.iloc[0]), verdict="replicated" if bool(q.passes_lt_0p3.iloc[0]) else "not replicated",
                                           cls=float(san[(san.arch == arch) & (san.regime == reg) & (san.variant == "gea") & (san.task == "cls")].final_step_mean_spearman.iloc[0]))

# ----------------------------------------------------------------------------- C4 gate values (optional forward pass)
if a.gate_values:
    import torch
    os.chdir(f"{A}/code_BRA"); sys.path.insert(0, f"{A}/code_BRA")
    from evaluate import load_run
    from gates import GateTap, name_stride
    dev = "cuda" if torch.cuda.is_available() else "cpu"; rows = []
    for arch, A_ in ARCH.items():
        for reg in REG:
            for d in DATA[(reg, A_["saga"])]:
                cfg, model, test = load_run(d, dev, "test"); acc = {}
                with torch.no_grad():
                    for s in range(0, len(test), 16):
                        x = test.batch(np.arange(s, min(s + 16, len(test))), dev)[0]
                        with GateTap(model) as tap:
                            model(x)
                        for rec in tap.records:
                            acc.setdefault(rec["name"], []).append(rec["gate"].float().flatten().cpu().numpy()[::7])
                for n, L_ in acc.items():
                    g = np.concatenate(L_)
                    try:
                        st = name_stride(n)
                    except Exception:
                        st = np.nan
                    rows.append(dict(arch=arch, regime=reg, run=os.path.basename(d), layer=n, stride=st, mean=float(g.mean()), sd=float(g.std())))
    G = pd.DataFrame(rows); G.to_csv(f"{OUT}/C4_gate_values.csv", index=False)
    V["C4"] = {}
    for (arch, reg), g in G.groupby(["arch", "regime"]):
        sh = g[g.stride <= 2].groupby("layer")[["mean", "sd"]].mean().reset_index(); sh["ok"] = (sh["mean"] >= 0.80) & (sh["mean"] <= 0.95) & (sh["sd"] < 0.1)
        V["C4"][f"{arch}_{reg}"] = dict(n_layers=int(len(sh)), n_ok=int(sh.ok.sum()), failed=sh[~sh.ok].to_dict("records"), verdict="replicated" if bool(sh.ok.all()) and len(sh) else "not replicated")
else:
    V["C4"] = dict(verdict="not computed (run with --gate_values)")

# ----------------------------------------------------------------------------- descriptive: Dice by pathology and device, parameters, ten worst
desc = []
for arch, A_ in ARCH.items():
    for reg in REG:
        for grp_name, key in (("pathology", "pathology"), ("device", "device")):
            for gv in sorted(META[key].unique()):
                ids = set(META.index[META[key] == gv]); n_img = len(ids)
                try:
                    Ms, Mf, Mr = lesion_dice(reg, A_["saga"], ids), lesion_dice(reg, A_["frelu"], ids), lesion_dice(reg, A_["relu"], ids)
                except Exception:
                    continue
                row = dict(arch=arch, regime=reg, group=grp_name, level=gv, n_images=n_img, dice_saga=float(Ms.values.mean()), dice_frelu=float(Mf.values.mean()), dice_relu=float(Mr.values.mean()))
                if n_img >= 100:
                    mu, (lo, hi) = boot(diff(Ms, Mf)); row.update(saga_minus_frelu=mu, lo95=lo, hi95=hi, interpreted=True)
                else:
                    row.update(saga_minus_frelu=np.nan, lo95=np.nan, hi95=np.nan, interpreted=False)
                desc.append(row)
pd.DataFrame(desc).to_csv(f"{OUT}/descriptive_by_pathology_device.csv", index=False)
par, fa = [], []
for arch, A_ in ARCH.items():
    for arm in A_.values():
        par.append(dict(arch=arch, arm=arm, n_params=json.load(open(DATA[("clean", arm)][0] + "/config.json"))["n_params"]))
    for reg in REG:
        s = per_image_all(reg, A_["saga"]).groupby("id").dice.mean().rename("s"); f = per_image_all(reg, A_["frelu"]).groupby("id").dice.mean().rename("f")
        t = pd.concat([s, f], axis=1); t["saga_minus_frelu"] = t.s - t.f; t["arch"] = arch; t["regime"] = reg; fa.append(t.sort_values("saga_minus_frelu").head(10).reset_index())
pd.DataFrame(par).to_csv(f"{OUT}/parameter_counts.csv", index=False); pd.concat(fa).to_csv(f"{OUT}/failure_ten_worst_saga_vs_frelu.csv", index=False)

json.dump(V, open(f"{OUT}/verdicts_BRA.json", "w"), indent=1, default=str)
with open(f"{OUT}/results_BRA.md", "w") as fh:
    fh.write("# Protocol A4.9 results on BUS-BRA (generated by score_BRA.py)\n\n## Verdicts\n")
    for k in ("C1", "C2_saga", "C2_frelu", "C3"):
        fh.write(f"- {k}: {V[k]['verdict']} | {V[k]['rule']}\n")
    fh.write("\n## E1 / E2 per cell\n\n" + E.round(4).to_string(index=False) + "\n")
print(json.dumps(V, indent=1, default=str)); print("written to", OUT)
