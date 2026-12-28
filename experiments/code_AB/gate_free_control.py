"""Post hoc control A4.4: gate-free gate-effect attribution. python gate_free_control.py --set unet_clean [--max_loc N --n_faith N --only_first K]"""
import argparse, csv, glob, json, os, sys
sys.path.insert(0, "/dist_home/siju/AFS/code_GF")
import numpy as np, torch
from scipy.stats import spearmanr
from evaluate import load_run, pick_idx
from gates import explain
import interp as I
A = "/dist_home/siju/AFS"
SETS = {"unet_clean": f"{A}/study/runs/busi/saga", "unet_mild": f"{A}/study_0.025/runs/busi/saga",
        "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_saga", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_saga"}
p = argparse.ArgumentParser(); p.add_argument("--set", required=True, choices=list(SETS)); p.add_argument("--n_faith", type=int, default=30)
p.add_argument("--max_loc", type=int, default=0); p.add_argument("--only_first", type=int, default=0); p.add_argument("--out", default=f"{A}/study_GF")
a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
VAR = ["gea", "gea_mid", "gea_g1", "gea_g1_mid", "random"]
def wcsv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
dirs = sorted(glob.glob(SETS[a.set] + "/fold*_seed*"))
if a.only_first: dirs = dirs[:a.only_first]
print(a.set, len(dirs), "runs", flush=True)
for rd in dirs:
    tag = os.path.basename(rd); out = f"{a.out}/{a.set}/{tag}"; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"): print("skip", tag); continue
    cfg, model, test = load_run(rd, dev, "test"); loc, rank, faith = [], [], []
    for task in ("seg", "cls"):
        idx = pick_idx(test, a.max_loc, seed=0, lesion_only=True)
        for i in idx:
            x, m, _ = test.batch(np.array([i]), dev); maps = explain(model, x, task)["maps"]; gt = m[0, 0].cpu().numpy() > 0.5
            for v in VAR:
                s = I.localization_scores(maps[v][0, 0].cpu().numpy(), gt)
                if s: loc.append(dict(task=task, variant=v, id=test.ids[i], **s))
            for u, w in (("gea", "gea_g1"), ("gea_mid", "gea_g1_mid")):
                r = spearmanr(maps[u][0, 0].flatten().cpu().numpy(), maps[w][0, 0].flatten().cpu().numpy())[0]
                rank.append(dict(task=task, pair=f"{u}__{w}", id=test.ids[i], spearman=float(r)))
        for i in pick_idx(test, a.n_faith, seed=1):
            x, _, _ = test.batch(np.array([i]), dev); maps = explain(model, x, task)["maps"]
            r = I.faithfulness_multi(model, x, {v: maps[v][0, 0] for v in VAR}, task, K=10, baseline="blur")
            for v, s in (r or {}).items(): faith.append(dict(task=task, variant=v, id=test.ids[i], baseline="blur", **s))
    wcsv(f"{out}/localization.csv", loc); wcsv(f"{out}/rank_corr.csv", rank); wcsv(f"{out}/faithfulness.csv", faith)
    json.dump(dict(run=rd, n_loc=len(loc), n_faith=len(faith)), open(f"{out}/done.json", "w")); print("done", tag, len(loc), len(faith), flush=True)
