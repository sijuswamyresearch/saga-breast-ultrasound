"""A4.6: effect attribution (EA on FReLU, GEA on SAGA) from one code path. python frelu_study.py --act frelu --set au_clean [--only_first K --max_loc N --n_faith N --n_sanity N --out DIR]"""
import argparse, csv, glob, json, os, sys
sys.path.insert(0, "/dist_home/siju/AFS/code_GF")
import numpy as np, torch
from scipy.stats import rankdata
import gates_FR; gates_FR.install()
from evaluate import load_run, pick_idx
from gates import explain
import interp as I
def _rank_avg(a):   # average ranks for ties, as in the A4 sanity runs (rerun_sanity.py)
    r = np.apply_along_axis(lambda v: rankdata(v, method="average"), 1, a.detach().cpu().numpy()); return torch.from_numpy(r).to(a.device).float()
I._rank = _rank_avg
A = "/dist_home/siju/AFS"
ROOTS = {"saga": {"unet_clean": f"{A}/study/runs/busi/saga", "unet_mild": f"{A}/study_0.025/runs/busi/saga", "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_saga", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_saga"},
         "frelu": {"unet_clean": f"{A}/study/runs/busi/frelu", "unet_mild": f"{A}/study_0.025/runs/busi/frelu", "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_frelu", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_frelu"}}
p = argparse.ArgumentParser(); p.add_argument("--act", required=True, choices=list(ROOTS)); p.add_argument("--set", required=True, choices=list(ROOTS["saga"]))
p.add_argument("--n_faith", type=int, default=30); p.add_argument("--max_loc", type=int, default=0); p.add_argument("--n_sanity", type=int, default=30); p.add_argument("--sanity_seeds", type=int, default=3)
p.add_argument("--only_first", type=int, default=0); p.add_argument("--out", default=f"{A}/study_GF/frelu"); a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
VAR = ["gea", "gea_mid", "gradcam", "saliency", "sobel", "localvar", "random"]; SAN = ("gea", "gea_mid", "gradcam", "saliency")
def wcsv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
dirs = sorted(glob.glob(ROOTS[a.act][a.set] + "/fold*_seed*"))
if a.only_first: dirs = dirs[:a.only_first]
print(a.act, a.set, len(dirs), "runs", flush=True)
for rd in dirs:
    tag = os.path.basename(rd); out = f"{a.out}/{a.act}/{a.set}/{tag}"; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"): print("skip", tag); continue
    cfg, model, test = load_run(rd, dev, "test"); loc, faith, san = [], [], []
    for task in ("seg", "cls"):
        for i in pick_idx(test, a.max_loc, seed=0, lesion_only=True):
            x, m, _ = test.batch(np.array([i]), dev); maps = explain(model, x, task)["maps"]; gt = m[0, 0].cpu().numpy() > 0.5
            for v in VAR:
                s = I.localization_scores(maps[v][0, 0].cpu().numpy(), gt)
                if s: loc.append(dict(task=task, variant=v, id=test.ids[i], **s))
        for i in pick_idx(test, a.n_faith, seed=1):
            x, _, _ = test.batch(np.array([i]), dev); maps = explain(model, x, task)["maps"]
            r = I.faithfulness_multi(model, x, {v: maps[v][0, 0] for v in VAR}, task, K=10, baseline="blur")
            for v, s in (r or {}).items(): faith.append(dict(task=task, variant=v, id=test.ids[i], baseline="blur", **s))
        x, _, _ = test.batch(pick_idx(test, a.n_sanity, seed=2, lesion_only=True), dev)
        san += [dict(task=task, **r) for r in I.randomization_sanity(model, x, task, variants=SAN, n_seeds=a.sanity_seeds)]
    wcsv(f"{out}/localization.csv", loc); wcsv(f"{out}/faithfulness.csv", faith); wcsv(f"{out}/sanity.csv", san)
    json.dump(dict(run=rd, n_loc=len(loc), n_faith=len(faith), n_san=len(san)), open(f"{out}/done.json", "w")); print("done", tag, len(loc), len(faith), len(san), flush=True)
