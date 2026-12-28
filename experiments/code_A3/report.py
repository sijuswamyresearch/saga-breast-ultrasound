"""Decision-gate report for a finished study (see ANALYSIS_PLAN.md section 6). Read-only; prints plain-language checks.
  python report.py --runs <study>/runs --results <study>/results --dataset busi
Sections: (A) run integrity  (B) primary endpoints E1/E2  (C) which claims the outcome allows  (D) interpretability validity  (E) extras."""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd

SMALLEST_EFFECT = 0.01


def hdr(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def verdict(mu, lo, hi):
    if lo > 0:
        return "SIGNIFICANTLY BETTER" + (" (>= smallest effect)" if mu >= SMALLEST_EFFECT else " (but below the 0.01 smallest effect)")
    if hi < 0:
        return "SIGNIFICANTLY WORSE"
    return "not distinguishable"


def integrity(runs, dataset):
    hdr("A. RUN INTEGRITY")
    rows = []
    for p in glob.glob(str(Path(runs) / dataset / "*" / "fold*_seed*" / "config.json")):
        rd = Path(p).parent; c = json.load(open(p)); env = c.get("env", {}) or {}
        rows.append(dict(tag=c["tag"], fold=c["fold"], seed=c["seed"], hash=c.get("train_code_hash"), backend=env.get("saga_backend"), gpu=env.get("gpu"),
                         torch=env.get("torch"), aug=c.get("aug_speckle"), val_score=c.get("val_score"), lr=c.get("lr"),
                         done=(rd / "metrics.json").exists(), failed=(rd / "FAILED").exists()))
    if not rows:
        print("no runs found"); return None
    d = pd.DataFrame(rows)
    print("finished runs per method (folds x seeds):"); print(d[d.done].groupby("tag").size().to_string())
    print(f"failed markers: {int(d.failed.sum())}")
    for col, label in (("hash", "training-code versions"), ("backend", "SAGA backend (SAGA runs)"), ("gpu", "GPU models"), ("torch", "torch versions"), ("aug", "aug_speckle values"), ("val_score", "checkpoint-selection rules")):
        sub = d[d.tag.str.contains("saga")] if col == "backend" else d
        vals = sub[col].dropna().astype(str).value_counts()
        vals = {k: int(v) for k, v in vals.items()}
        flag = "OK" if len(vals) <= 1 else "WARNING: mixed -> state this, or rerun the odd runs"
        print(f"{label:34s}: {dict(vals)}   {flag}")
    print("learning rate per method:", d.groupby("tag").lr.first().to_dict())
    if d.gpu.nunique() > 1:
        print("\nGPU model by method (a confound only if a method ran mostly on one model):")
        print(pd.crosstab(d.tag, d.gpu.fillna("?")).to_string())
    return d


def primary(results, dataset):
    hdr("B. PRIMARY ENDPOINTS (confirmatory; Holm across methods)")
    out = {}
    f = Path(results) / "paired_stats.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[(t.dataset == dataset) & (t.metric == "dice_lesion")]
        print("E1  lesion Dice, SAGA minus other (positive = SAGA better); interval = images x seeds bootstrap")
        for _, r in t.iterrows():
            v = verdict(r.mean_diff, r.ci95_two_level_lo, r.ci95_two_level_hi)
            dis = "  [Wilcoxon and mean-bootstrap disagree: rely on the interval]" if (r.p_holm_across_methods < 0.05) != (r.ci95_two_level_lo > 0 or r.ci95_two_level_hi < 0) else ""
            print(f"   vs {r.other:12s} diff {r.mean_diff:+.4f} [{r.ci95_two_level_lo:+.4f}, {r.ci95_two_level_hi:+.4f}]  n_img {int(r.n_images)} n_runs {int(r.n_runs)}  Holm p {r.p_holm_across_methods:.4f}  -> {v}{dis}")
            out[("E1", r.other)] = (r.mean_diff, r.ci95_two_level_lo, r.ci95_two_level_hi, r.n_runs)
        if any(r.n_runs < 15 for _, r in t.iterrows()):
            print("   NOTE: methods with fewer runs than SAGA were compared on fewer folds (single-fold comparison); label them so in the paper.")
    else:
        print("paired_stats.csv missing: run the aggregate step")
    f = Path(results) / "speckle_paired_test.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[(t.dataset == dataset) & (t.metric == "mean_drop")]
        print("\nE2  speckle: mean Dice drop over sigma>0, other minus SAGA (positive = SAGA degrades LESS)")
        for _, r in t.iterrows():
            v = verdict(r.mean_diff, r.ci95_two_level_lo, r.ci95_two_level_hi)
            dis = "  [Wilcoxon (median shift) and mean-bootstrap DISAGREE: heavy-tailed per-image differences; rely on the interval]" if (r.p_holm_across_methods < 0.05) != (r.ci95_two_level_lo > 0 or r.ci95_two_level_hi < 0) else ""
            print(f"   vs {r.other:12s} diff {r.mean_diff:+.4f} [{r.ci95_two_level_lo:+.4f}, {r.ci95_two_level_hi:+.4f}]  n_img {int(r.n_images)} n_runs {int(r.n_runs)}  Holm p {r.p_holm_across_methods:.4f}  -> {v}{dis}")
            out[("E2", r.other)] = (r.mean_diff, r.ci95_two_level_lo, r.ci95_two_level_hi, r.n_runs)
    return out


def claims(p):
    hdr("C. WHAT THE OUTCOME ALLOWS (ANALYSIS_PLAN.md section 6)")
    def sig(k):
        return k in p and p[k][1] > 0
    def worse(k):
        return k in p and p[k][2] < 0
    r, f = sig(("E1", "relu")), sig(("E1", "frelu"))
    if r and f:
        print("E1: SAGA beats ReLU AND FReLU -> allowed: 'SAGA improves lesion segmentation; the gate contributes beyond a spatial-context branch'.")
    elif r and ("E1", "frelu") in p:
        print("E1: SAGA beats ReLU but NOT FReLU -> allowed: 'spatial-context activations help'. NO gate-specific claim; reframe the paper.")
    elif worse(("E1", "frelu")):
        print("E1: FReLU is significantly BETTER than SAGA -> the gate does not help segmentation; report as a negative result for the gate.")
    else:
        print("E1: no significant advantage of SAGA -> report as null/exploratory.")
    if sig(("E2", "relu")) or sig(("E2", "frelu")):
        which = [m for m in ("relu", "frelu") if sig(("E2", m))]
        print(f"E2: SAGA degrades significantly less than {which} -> allowed ('under protocol P1'); not vs {[m for m in ('relu','frelu') if m not in which]}.")
    else:
        print("E2: no significant robustness advantage -> do not claim speckle robustness.")


def interp(results, runs, dataset):
    hdr("D. INTERPRETABILITY VALIDITY (pre-specified requirements)")
    f = Path(results) / "chosen_variant.json"
    chosen = "gea"
    if f.exists():
        j = json.load(open(f)); chosen = j["chosen"]
        print(f"variant chosen on VALIDATION images: {chosen}   ({j.get('note', 'selected on data')}); scores: {j.get('scores')}")
    f = Path(results) / "interp_paired_variants.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[(t.dataset == dataset) & (t.variant_a == chosen) & (t.tag == "saga")]   # main model only (ablation tags excluded)
        print("\n(i) must beat the NON-LEARNED controls (CI above 0):")
        for ctrl in ("sobel", "random"):
            for task in ("seg", "cls"):
                for metric in ("auroc", "del_auc", "ins_auc"):
                    s = t[(t.variant_b == ctrl) & (t.task == task) & (t.metric == metric) & ((t.baseline == "blur") | (t.baseline == "-"))]
                    for _, r in s.iterrows():
                        if pd.isna(r.better_for_a):
                            print(f"   {task} {metric:8s} vs {ctrl:7s}: too few images"); continue
                        print(f"   {task} {metric:8s} vs {ctrl:7s}: {r.better_for_a:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]  {'PASS' if r.a_clearly_better else 'not shown'}")
        print("\n(ii) vs post-hoc tools on the same network (informative, not required):")
        for other in ("gradcam", "saliency"):
            for task in ("seg", "cls"):
                for metric in ("auroc", "ins_auc"):
                    s = t[(t.variant_b == other) & (t.task == task) & (t.metric == metric) & ((t.baseline == "blur") | (t.baseline == "-"))]
                    for _, r in s.iterrows():
                        if pd.isna(r.better_for_a):
                            continue
                        w = "gate map better" if r.a_clearly_better else ("post-hoc better" if r.b_clearly_better else "on par")
                        print(f"   {task} {metric:8s} vs {other:8s}: {r.better_for_a:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]  {w}")
    else:
        print("interp_paired_variants.csv missing")
    parts = [pd.read_csv(p) for p in glob.glob(str(Path(runs) / dataset / "saga" / "fold*_seed*" / "analysis" / "sanity_randomization.csv"))]   # main SAGA runs only
    if parts:
        s = pd.concat(parts); last = s.step.max()
        print(f"\n(iii) randomisation check: mean Spearman after ALL layers are randomised (step {last}); requirement < 0.3")
        for (task, v), g in s[s.step == last].groupby(["task", "variant"]):
            print(f"   {task} {v:9s}: {g.spearman.mean():+.3f}  {'PASS' if g.spearman.mean() < 0.3 else 'FAIL'}")
    return chosen


def normal_tissue(runs, dataset):
    hdr("F. NORMAL-TISSUE BEHAVIOUR (raw, un-normalised magnitudes; scale-free summaries)")
    from sklearn.metrics import roc_auc_score
    rows = []
    for p in glob.glob(str(Path(runs) / dataset / "*" / "fold*_seed*" / "analysis" / "normal_response.csv")):
        tag = Path(p).parents[2].name; t = pd.read_csv(p)
        for (task, v), g in t.groupby(["task", "variant"]):
            if (g.label == 0).sum() < 3 or (g.label > 0).sum() < 3:
                continue
            y = (g.label > 0).astype(int)
            for stat in ("energy_max", "energy_mean"):
                thr = np.percentile(g.loc[y == 1, stat], 10)
                rows.append(dict(tag=tag, task=task, variant=v, stat=stat, auc=roc_auc_score(y, g[stat]), exceed=float((g.loc[y == 0, stat] >= thr).mean())))
    if not rows:
        print("normal_response.csv not found: run  evaluate.py --do normal  (SLURM: submit_stage.sh post) on the finished runs"); return
    D = pd.DataFrame(rows); D = D[D.tag.isin(["saga", "relu", "frelu"])]
    S = D.groupby(["task", "variant", "tag", "stat"])[["auc", "exceed"]].agg(["mean", "std"]).round(3)
    print("auc    = how well the raw magnitude separates LESION images from NORMAL images (1.0 = silent on normal tissue, 0.5 = cannot tell);")
    print("exceed = share of NORMAL images whose raw magnitude is at least that of the weakest 10% of lesion images (lower = quieter on normal tissue).")
    print(S.to_string())
    print("Per-image NORMALISED maps always contain a hotspot, so statements about 'false hotspots on normal images' are only valid from these raw numbers.")


def extras(results, dataset):
    hdr("E. EXTRAS")
    for name in ("layer_specialization.csv", "gate_probe_summary.csv", "gate_intervention_speckle_sensitivity.csv", "grid_balance.csv"):
        f = Path(results) / name
        print(f"{name:45s}: {'present' if f.exists() else 'missing'}")
    f = Path(results) / "layer_specialization.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[(t.dataset == dataset) & (t.tag == "saga")].dropna(subset=["deep_minus_shallow"])
        print("\nlayer specialisation, main SAGA runs (deep-stage minus shallow-stage correlation of the gate-effect map; per image):")
        for _, r in t[t.variant == "effect"].iterrows():
            print(f"   {r.metric:12s}: {r.deep_minus_shallow:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]  n_img {int(r.n_images)}")
        print("   (a design claim 'shallow gates track speckle, deep gates track the lesion' needs rho_speckle to be NEGATIVE here and rho_lesion POSITIVE)")
    f = Path(results) / "all_runs.csv"
    if f.exists():
        a = pd.read_csv(f); a = a[a.dataset == dataset]
        cols = [c for c in ("dice_lesion", "hd95_lesion", "false_det_rate_normal", "acc", "f1_macro", "auc_macro") if c in a]
        print("\nheadline means (over all finished runs of each method; methods with fewer folds are single-fold):")
        s = a.groupby("tag")[cols].mean().round(3); s["runs"] = a.groupby("tag").size(); print(s.to_string())


def main():
    p = argparse.ArgumentParser(); p.add_argument("--runs", required=True); p.add_argument("--results", required=True); p.add_argument("--dataset", default="busi")
    a = p.parse_args()
    integrity(a.runs, a.dataset); prim = primary(a.results, a.dataset); claims(prim); interp(a.results, a.runs, a.dataset); normal_tissue(a.runs, a.dataset); extras(a.results, a.dataset)
    print("\nThis report applies the pre-specified rules only; it does not replace reading the figures and tables.")


if __name__ == "__main__":
    main()
