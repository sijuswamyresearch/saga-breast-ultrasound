"""A4.10 run script: GEA-mid, Grad-CAM and the Ablation-CAM maps (AbC, AbC-effect) from one code path, on one SAGA checkpoint.
python run_AB.py --set au_clean --run_index 0 [--loc_limit 0] [--n_faith 30] [--max_images N] [--out DIR] [--time_only]
Images (as in A4.4): localization on all test lesion images (pick_idx seed 0, lesion only, optionally the first `loc_limit` of that order),
faithfulness on 30 images (pick_idx seed 1, blur and mean baselines, K = 10), channel agreement on the A4.5 images (40, seed 1, lesion only)."""
import argparse, csv, glob, json, os, sys, time
sys.path.insert(0, os.environ.get("CODE_DIR", "/dist_home/siju/AFS/code_AB"))
import numpy as np, torch
from scipy.stats import spearmanr
from evaluate import load_run, pick_idx
from gates import explain
import interp as I
import abcam

A = "/dist_home/siju/AFS"
SETS = {"unet_clean": f"{A}/study/runs/busi/saga", "unet_mild": f"{A}/study_0.025/runs/busi/saga",
        "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_saga", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_saga"}
VAR = ["gea_mid", "gradcam", "abc", "abc_effect", "sobel", "random"]


def wcsv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dirs = sorted(glob.glob(SETS[a.set] + "/fold*_seed*")); rd = dirs[a.run_index]; tag = os.path.basename(rd)
    out = f"{a.out}/{a.set}/{tag}"; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json") and not a.time_only:
        print("skip", tag); return
    cfg, model, test = load_run(rd, dev, "test"); model.eval()
    loc_idx = pick_idx(test, 0, seed=0, lesion_only=True)
    if a.loc_limit:
        loc_idx = loc_idx[:a.loc_limit]
    faith_idx = pick_idx(test, a.n_faith, seed=1); qb_idx = pick_idx(test, 40, seed=1, lesion_only=True)
    loc_set, faith_set, qb_set = set(loc_idx.tolist()), set(faith_idx.tolist()), set(qb_idx.tolist())
    todo = sorted(loc_set | faith_set)
    n_todo_full = len(todo)
    if a.max_images:   # smoke and timing runs: the first max_images images of each list, so that every output file is written
        loc_set, faith_set, qb_set = set(loc_idx[:a.max_images].tolist()), set(faith_idx[:a.max_images].tolist()), set(qb_idx[:a.max_images].tolist())
        loc_set |= qb_set   # the channel-agreement images must also be localization images
        todo = sorted(loc_set | faith_set | qb_set)
    print(a.set, tag, "images", len(todo), "loc", len(loc_set), "faith", len(faith_set), "qb", len(qb_set), "device", dev, flush=True)
    loc, faith, qb, mp, times = [], [], [], [], []
    for n, i in enumerate(todo):
        t0 = time.time()
        x, m, _ = test.batch(np.array([i]), dev); gt = m[0, 0].cpu().numpy() > 0.5
        ab, drops, names = abcam.abc_maps(model, x, chunk=a.chunk, with_drops=True)
        for task in ("seg", "cls"):
            maps = explain(model, x, task)["maps"]
            maps = {"gea_mid": maps["gea_mid"], "gradcam": maps["gradcam"], "sobel": maps["sobel"], "random": maps["random"],
                    "abc": ab[task]["abc"], "abc_effect": ab[task]["abc_effect"]}
            if i in loc_set:
                for v in VAR:
                    s = I.localization_scores(maps[v][0, 0].cpu().numpy(), gt)
                    if s:
                        loc.append(dict(task=task, variant=v, id=test.ids[i], **s))
                for v in ("abc", "abc_effect"):
                    r = spearmanr(maps["gea_mid"][0, 0].flatten().cpu().numpy(), maps[v][0, 0].flatten().cpu().numpy())[0]
                    mp.append(dict(task=task, pair=f"gea_mid__{v}", id=test.ids[i], spearman=float(r)))
            if i in faith_set:
                for bl in ("blur", "mean"):
                    r = I.faithfulness_multi(model, x, {v: maps[v][0, 0] for v in VAR}, task, K=10, baseline=bl)
                    for v, s in (r or {}).items():
                        faith.append(dict(task=task, variant=v, id=test.ids[i], baseline=bl, **s))
        if i in qb_set and i in loc_set:
            g = abcam.gea_channel_scores(model, x, names)
            gea_c = torch.cat([g[n_] for n_ in names if n_ in g]).cpu().numpy()
            eff_c = torch.cat([drops[(n_, "effect")]["seg"] for n_ in names if n_ in g]).cpu().numpy()
            zer_c = torch.cat([drops[(n_, "zero")]["seg"] for n_ in names if n_ in g]).cpu().numpy()
            qb.append(dict(id=test.ids[i], n_channels=len(gea_c), spearman_effect_removal=float(spearmanr(gea_c, eff_c)[0]),
                           spearman_zero_removal=float(spearmanr(gea_c, zer_c)[0])))
        times.append(time.time() - t0)
        if n % 10 == 0:
            print(f"  image {n + 1}/{len(todo)}  {times[-1]:.1f} s", flush=True)
    if a.time_only:
        r = dict(set=a.set, run=tag, images=len(todo), n_images_full=n_todo_full, sec_per_image=float(np.mean(times)), n_loc=len(loc_set), n_faith=len(faith_set))
        print(json.dumps(r)); return r
    wcsv(f"{out}/localization.csv", loc); wcsv(f"{out}/faithfulness.csv", faith); wcsv(f"{out}/channel_agree.csv", qb); wcsv(f"{out}/map_agree.csv", mp)
    json.dump(dict(run=rd, n_images=len(todo), n_loc=len(loc), n_faith=len(faith), n_qb=len(qb), sec_per_image=float(np.mean(times)), loc_limit=a.loc_limit),
              open(f"{out}/done.json", "w")); print("done", tag, len(loc), len(faith), len(qb), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--set", required=True, choices=list(SETS)); p.add_argument("--run_index", type=int, required=True)
    p.add_argument("--loc_limit", type=int, default=0); p.add_argument("--n_faith", type=int, default=30); p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--max_images", type=int, default=0); p.add_argument("--time_only", action="store_true"); p.add_argument("--out", default=f"{A}/study_AB")
    main(p.parse_args())
