"""Collect every run under --runs and produce paper-ready tables (LaTeX + CSV), statistics and figures in --out.
Run-level numbers are mean +- std ACROSS RUNS (fold x seed); image-level tests use per-image paired comparisons."""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAIN_COLS = [("dice_lesion", "Dice$\\uparrow$", 1), ("iou_lesion", "IoU$\\uparrow$", 1), ("hd95_lesion", "HD95$\\downarrow$", -1),
             ("false_det_rate_normal", "FP-normal$\\downarrow$", -1), ("acc", "Acc$\\uparrow$", 1), ("f1_macro", "F1$\\uparrow$", 1),
             ("auc_macro", "AUC$\\uparrow$", 1), ("sens_malignant_at_90spec", "Sens@90Spec$\\uparrow$", 1)]


def collect(runs):
    recs = []
    for mp in Path(runs).rglob("metrics.json"):
        d = mp.parent; cfg = json.load(open(d / "config.json")); m = json.load(open(mp))
        if "test" not in m:
            continue
        recs.append(dict(dir=d, dataset=cfg["dataset"], tag=cfg["tag"], act=cfg["act"], fold=cfg["fold"], seed=cfg["seed"], **m["test"]))
    return pd.DataFrame(recs)


def _fmt(mu, sd, best, dec=3):
    s = f"{mu:.{dec}f}$\\pm${sd:.{dec}f}"
    return f"\\textbf{{{s}}}" if best else s


def table_main(df, out):
    for ds, g in df.groupby("dataset"):
        agg = g.groupby("tag")[[c for c, _, _ in MAIN_COLS if c in g]].agg(["mean", "std"])
        agg.to_csv(out / f"main_{ds}.csv")
        rows = []
        for tag in agg.index:
            cells = []
            for c, _, sgn in MAIN_COLS:
                if c not in g:
                    continue
                mu, sd = agg.loc[tag, (c, "mean")], agg.loc[tag, (c, "std")]
                best_v = agg[(c, "mean")].max() if sgn > 0 else agg[(c, "mean")].min()
                cells.append(_fmt(mu, 0 if np.isnan(sd) else sd, np.isclose(mu, best_v), 2 if c == "hd95_lesion" else 3))
            name = tag.replace("_", "\\_")
            rows.append(name + " & " + " & ".join(cells) + " \\\\")
        hdr = "Method & " + " & ".join(h for c, h, _ in MAIN_COLS if c in g) + " \\\\"
        tex = "\\begin{tabular}{l" + "c" * sum(c in g for c, _, _ in MAIN_COLS) + "}\\toprule\n" + hdr + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n"
        (out / f"main_{ds}.tex").write_text(tex + "% Bold = highest mean (ties within numerical tolerance), not a significance statement; see paired_stats.csv.\n")


def holm(p):
    p = np.asarray(p, float)
    if len(p) == 0:
        return p
    try:
        from statsmodels.stats.multitest import multipletests
        return multipletests(p, method="holm")[1]
    except ImportError:  # equivalent step-down implementation
        o = np.argsort(p); adj = np.empty_like(p); run = 0.0
        for r, i in enumerate(o):
            run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
        return adj


def two_level_boot(D, n_boot=2000, seed=0):
    """D: DataFrame (images x runs) of paired differences. Resamples images AND runs. With only a few runs the run-level
    component is poorly estimated, so treat the interval as a LOWER bound on the true uncertainty."""
    A = D.dropna().values
    if A.size == 0:
        return np.nan, np.nan, np.nan
    n, s_ = A.shape; rng = np.random.default_rng(seed); vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = A[np.ix_(rng.integers(0, n, n), rng.integers(0, s_, s_))].mean()
    return float(A.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _wilcoxon(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    try:
        return float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    except ValueError:
        return 1.0


def paired_stats(df, out, ref="saga"):
    """Per-image paired comparison ref vs every other tag. Primary endpoint = lesion-image Dice (Holm across methods);
    everything else is exploratory (no correction) and reported with effect sizes and intervals.
    Data are images x seeds; each image sits in exactly one test fold, so clustering is images-within-folds crossed with seeds."""
    rows = []
    for ds, g in df.groupby("dataset"):
        per = {}
        for tag, gg in g.groupby("tag"):
            parts = []
            for _, r in gg.iterrows():
                t = pd.read_csv(r["dir"] / "per_image.csv"); t["seed"] = r["seed"]; parts.append(t)
            t = pd.concat(parts); t["correct"] = (t["pred_label"] == t["label"]).astype(float)
            pv = lambda d, v: d.pivot_table(index="id", columns="seed", values=v)
            per[tag] = dict(dice_lesion=pv(t[t["label"] > 0], "dice"), dice_all=pv(t, "dice"), correct=pv(t, "correct"))
        if ref not in per:
            continue
        for metric in ("dice_lesion", "dice_all"):
            tmp = []
            for tag, P in per.items():
                if tag == ref:
                    continue
                R, O = per[ref][metric], P[metric]
                ids, cols = R.index.intersection(O.index), R.columns.intersection(O.columns)
                D = R.loc[ids, cols] - O.loc[ids, cols]
                mu, lo, hi = two_level_boot(D)
                imgs = D.mean(axis=1)
                row = dict(dataset=ds, ref=ref, other=tag, metric=metric, primary=(metric == "dice_lesion"), n_images=len(ids), n_runs=len(cols),
                           mean_diff=mu, ci95_two_level_lo=lo, ci95_two_level_hi=hi, p_wilcoxon_image_means=_wilcoxon(imgs))
                if metric == "dice_lesion":  # classification comparison (seed-majority per image, exact McNemar)
                    Cr, Co = per[ref]["correct"].mean(axis=1), P["correct"].mean(axis=1); ii = Cr.index.intersection(Co.index)
                    b_ = int(((Cr[ii] > .5) & (Co[ii] <= .5)).sum()); c_ = int(((Cr[ii] <= .5) & (Co[ii] > .5)).sum())
                    row.update(acc_diff=float(Cr[ii].mean() - Co[ii].mean()), p_mcnemar_exact=float(stats.binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 1.0)
                tmp.append(row)
            if tmp:
                for r, a_ in zip(tmp, holm([r["p_wilcoxon_image_means"] for r in tmp])):
                    r["p_holm_across_methods"] = float(a_)
                rows += tmp
    if rows:
        pd.DataFrame(rows).to_csv(out / "paired_stats.csv", index=False)


def speckle_fig(df, out):
    recs = []
    for _, r in df.iterrows():
        f = r["dir"] / "analysis" / "speckle_robustness.json"
        if f.exists():
            for lv, s in json.load(open(f)).items():
                recs.append(dict(dataset=r["dataset"], tag=r["tag"], level=float(lv), dice_all=s["dice_all"], dice_lesion=s["dice_lesion"],
                                 acc=s.get("acc", np.nan), auc_macro=s.get("auc_macro", np.nan), fdr=s["false_det_rate_normal"]))
    if not recs:
        return
    sp = pd.DataFrame(recs); sp.to_csv(out / "speckle_robustness_all.csv", index=False)
    for ds, g in sp.groupby("dataset"):
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
        for ax, (m, yl) in zip(axs, [("dice_lesion", "Dice (lesion images)"), ("auc_macro", "Macro AUC"), ("fdr", "False-detection rate (normal)")]):
            for tag, gg in g.groupby("tag"):
                a = gg.groupby("level")[m].agg(["mean", "std"]); a["std"] = a["std"].fillna(0)  # a single run has no std; never fill the mean
                ax.plot(a.index, a["mean"], marker="o", ms=3, label=tag, lw=2.2 if tag == "saga" else 1.0)
                ax.fill_between(a.index, a["mean"] - a["std"], a["mean"] + a["std"], alpha=0.12)
            ax.set_xlabel("speckle level $\\sigma$"); ax.set_ylabel(yl); ax.grid(alpha=.3)
        axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(out / f"speckle_robustness_{ds}.pdf"); plt.close(fig)
        # relative degradation table: change from sigma=0 to sigma=0.3 / 0.5
        piv = g.pivot_table(index="tag", columns="level", values="dice_lesion", aggfunc="mean")
        if 0.0 in piv and 0.3 in piv:
            piv["drop@0.3"] = piv[0.0] - piv[0.3]
            if 0.5 in piv:
                piv["drop@0.5"] = piv[0.0] - piv[0.5]
            piv.to_csv(out / f"speckle_dice_table_{ds}.csv")


def _read_all(df, name, sub="analysis"):
    fs = []
    for _, r in df.iterrows():
        f = r["dir"] / sub / name
        if f.exists():
            t = pd.read_csv(f); t["tag"], t["dataset"], t["run"] = r["tag"], r["dataset"], str(r["dir"]); fs.append(t)
    return pd.concat(fs) if fs else None


def interp_tables(df, out):
    loc = _read_all(df, "localization.csv")
    if loc is not None:
        per_run = loc.groupby(["dataset", "tag", "task", "variant", "run"])[["auroc", "pointing", "mass_ratio", "topk_iou"]].mean().reset_index()
        t = per_run.groupby(["dataset", "tag", "task", "variant"])[["auroc", "pointing", "mass_ratio", "topk_iou"]].agg(["mean", "std"])
        t.to_csv(out / "interp_localization.csv")
    fa = _read_all(df, "faithfulness.csv")
    if fa is not None:
        fa["deletion_gain"] = fa["del_rand"] - fa["del_auc"]   # >0: removing the highlighted pixels hurts MORE than random removal
        fa["insertion_gain"] = fa["ins_auc"] - fa["ins_rand"]  # >0: restoring the highlighted pixels helps MORE than random
        if "baseline" not in fa:
            fa["baseline"] = "blur"
        keys = ["dataset", "tag", "task", "baseline", "variant"]
        pr = fa.groupby(keys + ["run"])[["del_auc", "ins_auc", "deletion_gain", "insertion_gain"]].mean().reset_index()
        pr.groupby(keys)[["del_auc", "ins_auc", "deletion_gain", "insertion_gain"]].agg(["mean", "std"]).to_csv(out / "interp_faithfulness.csv")
    st = _read_all(df, "stability_speckle.csv")
    if st is not None:
        st.groupby(["dataset", "tag", "task", "variant", "level"])[["spearman", "spearman_agree", "pred_agree"]].agg(["mean", "std"]).to_csv(out / "interp_stability.csv")


def paired_variant_tables(df, out, chosen="gea"):
    """(1) Faithfulness relative to the SMOOTH random-map control (variant 'random'), per image.
    The pixel-shuffle control inside interp.faithfulness scatters replacements over the whole image (a much harsher
    perturbation than removing one contiguous region), which biases deletion gains against smooth maps.
    (2) Paired per-image bootstrap CIs: gea vs other map variants on localisation and faithfulness."""
    rng = np.random.default_rng(0)

    def boot(d):
        d = np.asarray(d, float); d = d[np.isfinite(d)]
        if len(d) < 3:
            return np.nan, np.nan, np.nan
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    rows = []
    for name, metrics in (("localization.csv", ["auroc", "pointing", "topk_iou"]), ("faithfulness.csv", ["del_auc", "ins_auc"])):
        t = _read_all(df, name)
        if t is None:
            continue
        if "baseline" not in t:
            t["baseline"] = "-" if name == "localization.csv" else "blur"
        for (ds, tag, task, bl), g in t.groupby(["dataset", "tag", "task", "baseline"]):
            for m in metrics:  # average per image over runs, then compare variants image by image
                P = g.groupby(["id", "variant"])[m].mean().unstack("variant")
                sign = -1.0 if m == "del_auc" else 1.0  # positive = first variant is better
                pairs = [(chosen, o) for o in ("gradcam", "saliency", "gate_max", "effect", "gea", "sobel", "random") if o != chosen and chosen in P and o in P]
                if name == "faithfulness.csv":
                    pairs += [(v, "random") for v in ("gradcam", "saliency", "gate", "gate_max", "effect", "gea", "sobel", "gea_shallow", "gea_mid", "gea_deep") if v in P and "random" in P]
                for a, b in dict.fromkeys(pairs):
                    mu, lo, hi = boot(sign * (P[a] - P[b]))
                    rows.append(dict(dataset=ds, tag=tag, task=task, baseline=bl, metric=m, variant_a=a, variant_b=b, n_images=int(P[[a, b]].dropna().shape[0]),
                                     better_for_a=mu, ci95_lo=lo, ci95_hi=hi, a_clearly_better=bool(lo > 0), b_clearly_better=bool(hi < 0)))
    if rows:
        pd.DataFrame(rows).to_csv(out / "interp_paired_variants.csv", index=False)


def _speckle_long(df):
    recs = []
    for _, r in df.iterrows():
        a = r["dir"] / "analysis"
        for f in (sorted(a.glob("speckle_per_image_*.csv")) if a.exists() else []):
            t = pd.read_csv(f); t = t[t["label"] > 0]            # lesion images only (normal-image Dice is degenerate)
            recs.append(pd.DataFrame(dict(dataset=r["dataset"], tag=r["tag"], seed=r["seed"], id=t["id"], level=float(f.stem.split("_")[-1]), dice=t["dice"])))
    return pd.concat(recs) if recs else None


def speckle_paired_test(df, out, ref="saga"):
    """Paired per-image test of speckle degradation. PRE-SPECIFIED primary summary: mean Dice drop over all sigma>0 levels
    (area-style, lower = more robust). drop@0.3 and drop@0.5 are secondary. Positive 'mean_diff' = ref degrades LESS than other."""
    L = _speckle_long(df)
    if L is None:
        return
    rows = []
    for ds, g in L.groupby("dataset"):
        summ = {}
        for tag, gg in g.groupby("tag"):
            P = gg.pivot_table(index=["id", "seed"], columns="level", values="dice")
            if 0.0 not in P:
                continue
            lv = [c for c in P.columns if c > 0]
            d = pd.DataFrame({"mean_drop": sum(P[0.0] - P[c] for c in lv) / len(lv)})
            for c in (0.3, 0.5):
                if c in P:
                    d[f"drop@{c}"] = P[0.0] - P[c]
            summ[tag] = d
        if ref not in summ:
            continue
        for metric in summ[ref].columns:
            tmp = []
            for tag, d in summ.items():
                if tag == ref or metric not in d:
                    continue
                R, O = summ[ref][metric].unstack("seed"), d[metric].unstack("seed")
                ids, cols = R.index.intersection(O.index), R.columns.intersection(O.columns)
                D = O.loc[ids, cols] - R.loc[ids, cols]
                mu, lo, hi = two_level_boot(D)
                tmp.append(dict(dataset=ds, ref=ref, other=tag, metric=metric, primary=(metric == "mean_drop"), n_images=len(ids), n_runs=len(cols),
                                mean_diff=mu, ci95_two_level_lo=lo, ci95_two_level_hi=hi, p_wilcoxon_image_means=_wilcoxon(D.mean(axis=1))))
            if tmp:
                if metric == "mean_drop":
                    for r, a_ in zip(tmp, holm([r["p_wilcoxon_image_means"] for r in tmp])):
                        r["p_holm_across_methods"] = float(a_)
                rows += tmp
    if rows:
        pd.DataFrame(rows).to_csv(out / "speckle_paired_test.csv", index=False)


def layer_specialization_test(df, out, shallow_max=2, deep_min=8):
    """Per-image paired test: mean rho over deep layers (stride>=8) minus shallow layers (stride<=2), for each correlation type."""
    la = _read_all(df, "layer_response.csv")
    if la is None or "img" not in la:
        return
    rows = []
    for (ds, tag, var), g in la.groupby(["dataset", "tag", "variant"]):
        for m in ("rho_speckle", "rho_edge", "rho_lesion"):
            sh = g[g["stride"] <= shallow_max].groupby(["img", "run"])[m].mean()
            dp = g[g["stride"] >= deep_min].groupby(["img", "run"])[m].mean()
            D = (dp - sh).dropna().unstack("run")
            if D.empty:
                continue
            mu, lo, hi = two_level_boot(D)
            rows.append(dict(dataset=ds, tag=tag, variant=var, metric=m, deep_minus_shallow=mu, ci95_lo=lo, ci95_hi=hi,
                             p_wilcoxon_image_means=_wilcoxon(D.mean(axis=1)), n_images=len(D), n_runs=D.shape[1]))
    if rows:
        pd.DataFrame(rows).to_csv(out / "layer_specialization.csv", index=False)


def check_balance(df, out):
    c = df.groupby(["dataset", "tag"]).size().rename("n_runs").reset_index(); c.to_csv(out / "grid_balance.csv", index=False)
    for ds, g in c.groupby("dataset"):
        if g["n_runs"].nunique() > 1:
            print(f"WARNING [{ds}]: unequal numbers of finished runs per method ({dict(zip(g['tag'], g['n_runs']))}). "
                  "Failed/missing runs may not be random (e.g. memory-hungry methods fail more); do not compare unbalanced grids.")


CANDIDATES = ["gea", "gea_shallow", "gea_mid", "gea_deep", "effect", "gate_max"]   # SAGA-derived maps eligible for selection (controls are not)


def select_variant(df, out, baseline="blur"):
    """PRE-SPECIFIED selection rule (see ANALYSIS_PLAN.md): among the SAGA-derived candidates, choose the variant with the highest
    mean (insertion AUC - deletion AUC), averaged over the two tasks and over runs, computed on VALIDATION images only
    (analysis_val/faithfulness.csv). Test images are never used for the choice. Falls back to 'gea' if no validation analysis exists."""
    info = dict(rule="argmax over candidates of mean_task(mean_run(ins_auc - del_auc)) on validation images, baseline=" + baseline, candidates=CANDIDATES)
    fa = _read_all(df[df["tag"] == "saga"], "faithfulness.csv", "analysis_val")
    if fa is None or fa.empty:
        info.update(chosen="gea", note="no validation analysis found: default 'gea' (NOT selected on data)")
    else:
        if "baseline" in fa:
            fa = fa[fa["baseline"] == baseline]
        fa = fa[fa["variant"].isin(CANDIDATES)].copy(); fa["gap"] = fa["ins_auc"] - fa["del_auc"]
        per_task = fa.groupby(["variant", "task"])["gap"].mean().unstack("task")
        score = per_task.mean(axis=1)
        info.update(chosen=str(score.idxmax()), scores={k: float(v) for k, v in score.items()}, per_task={k: {t: float(x) for t, x in v.items()} for k, v in per_task.to_dict("index").items()},
                    n_runs=int(fa["run"].nunique()), n_images_rows=int(len(fa)))
    json.dump(info, open(out / "chosen_variant.json", "w"), indent=1)
    print("chosen attribution variant:", info["chosen"], "|", info.get("note", "selected on validation images"))
    return info["chosen"]


def intervention_summary(df, out):
    """Gate-effect scaling by stage (analysis/gate_intervention.csv). Writes summary tables and a figure."""
    gi = _read_all(df, "gate_intervention.csv")
    if gi is None:
        return
    keys = ["dataset", "tag", "group", "alpha", "sigma"]
    gi.groupby(keys)[["dice_lesion", "acc", "auc_macro"]].agg(["mean", "std"]).to_csv(out / "gate_intervention_summary.csv")
    piv = gi.pivot_table(index=["dataset", "tag", "group", "alpha", "run"], columns="sigma", values="dice_lesion")
    if 0.0 in piv and 0.5 in piv:   # speckle sensitivity = Dice(sigma=0) - Dice(sigma=0.5), per stage and scaling
        (piv[0.0] - piv[0.5]).groupby(["dataset", "tag", "group", "alpha"]).agg(["mean", "std"]).to_csv(out / "gate_intervention_speckle_sensitivity.csv")
    for (ds, tag), g in gi.groupby(["dataset", "tag"]):
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
        for ax, grp in zip(axs, ("shallow", "mid", "deep")):
            for sg in sorted(g["sigma"].unique()):
                d = g[(g["sigma"] == sg) & (g["group"] == grp)].groupby("alpha")["dice_lesion"].agg(["mean", "std"]).fillna(0)
                base = g[(g["sigma"] == sg) & (g["group"] == "none")]["dice_lesion"].mean()
                d.loc[1.0] = [base, 0.0]; d = d.sort_index()
                ax.errorbar(d.index, d["mean"], yerr=d["std"], marker="o", ms=3, capsize=2, label=f"speckle sigma={sg}")
            ax.set_title(f"scale gate effect of {grp} layers", fontsize=8); ax.set_xlabel("alpha (1 = trained model)"); ax.grid(alpha=.3)
        axs[0].set_ylabel("lesion Dice"); axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(out / f"gate_intervention_{ds}_{tag}.pdf"); plt.close(fig)


def sanity_fig(df, out):
    sa = _read_all(df, "sanity_randomization.csv")
    if sa is None:
        return
    for ds, g in sa.groupby("dataset"):
        for tag in [t for t in g["tag"].unique() if "saga" in t]:
            gg = g[g["tag"] == tag]
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
            for ax, (task, gt) in zip(axs, gg.groupby("task")):
                for v, gv in gt.groupby("variant"):
                    a = gv.groupby(["run", "step"])["spearman"].mean().groupby("step").agg(["mean", "std"]).fillna(0)  # seeds -> run mean -> across runs
                    ax.errorbar(a.index, a["mean"], yerr=a["std"], marker="o", ms=3, capsize=2, label=v)
                ax.set_title(f"{task}: cascading randomisation (output -> input)", fontsize=8); ax.set_xlabel("# randomised stages"); ax.grid(alpha=.3)
            axs[0].set_ylabel("Spearman vs. trained-model map"); axs[0].legend(fontsize=7)
            fig.tight_layout(); fig.savefig(out / f"sanity_{ds}_{tag}.pdf"); plt.close(fig)


def layer_fig(df, out):
    la = _read_all(df, "layer_response.csv")
    if la is None:
        return
    for (ds, tag, var), g in la.groupby(["dataset", "tag", "variant"]):
        order = list(dict.fromkeys(g["layer"]))
        a = g.groupby("layer")[["rho_speckle", "rho_edge", "rho_lesion"]].mean().loc[order]
        a.to_csv(out / f"layer_response_{ds}_{tag}_{var}.csv")
        fig, ax = plt.subplots(figsize=(10, 3.2)); x = np.arange(len(a)); w = 0.27
        for k, (c, lab) in enumerate([("rho_speckle", "speckle energy"), ("rho_edge", "edge strength"), ("rho_lesion", "lesion mask")]):
            ax.bar(x + (k - 1) * w, a[c], w, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=70, fontsize=6); ax.set_ylabel(f"Spearman ({var})"); ax.axhline(0, c="k", lw=.5); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / f"layer_response_{ds}_{tag}_{var}.pdf"); plt.close(fig)


def efficiency_table(df, out):
    rows = []
    for _, r in df.iterrows():
        f = r["dir"] / "analysis" / "efficiency.json"
        if f.exists():
            rows.append(dict(dataset=r["dataset"], tag=r["tag"], **json.load(open(f))))
    if rows:
        pd.DataFrame(rows).groupby(["dataset", "tag"]).mean(numeric_only=True).to_csv(out / "efficiency.csv")


def external_table(df, out):
    rows = []
    for _, r in df.iterrows():
        for f in (r["dir"] / "analysis").glob("external_*.json") if (r["dir"] / "analysis").exists() else []:
            if "per_image" not in f.name:
                rows.append(dict(dataset=r["dataset"], tag=r["tag"], external=f.stem.replace("external_", ""), **json.load(open(f))))
    if rows:
        pd.DataFrame(rows).groupby(["dataset", "tag", "external"]).agg(["mean", "std"]).to_csv(out / "external_generalisation.csv")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--runs", default="runs"); p.add_argument("--out", default="results"); p.add_argument("--ref", default="saga")
    a = p.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    import hashlib
    (out / "code_manifest.json").write_text(json.dumps({f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(Path(__file__).parent.glob("*.py"))}, indent=1))
    df = collect(a.runs)
    if df.empty:
        raise SystemExit("no finished runs found")
    df.drop(columns="dir").to_csv(out / "all_runs.csv", index=False)
    check_balance(df, out); table_main(df, out); paired_stats(df, out, a.ref); speckle_fig(df, out); speckle_paired_test(df, out, a.ref); layer_specialization_test(df, out); interp_tables(df, out); chosen = select_variant(df, out); paired_variant_tables(df, out, chosen); intervention_summary(df, out)
    sanity_fig(df, out); layer_fig(df, out); efficiency_table(df, out); external_table(df, out)
    print(f"{len(df)} runs aggregated -> {out}")


if __name__ == "__main__":
    main()
