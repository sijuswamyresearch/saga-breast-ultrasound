"""Re-run randomisation sanity + layer analyses with correct (average-rank) Spearman. Inference only.
Usage (from the project folder):
    python rerun_sanity.py runs_clean/busi runs_mild/busi runs_05/busi
Each argument is a runs root that contains <tag>/fold*_seed*/ folders (tag = relu, frelu, saga, saga_glimage, ...).
Options:  --all       also run non-SAGA tags (default: only tags containing 'saga')
          --dry       list the runs and exit
"""
import sys, shutil, argparse, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd()))
from scipy.stats import rankdata
import interp as I
import evaluate as A

# 1) average ranks for ties (constant map -> rho = 0)
def _rank_avg(a):
    r = np.apply_along_axis(lambda v: rankdata(v, method="average"), 1, a.detach().cpu().numpy())
    return torch.from_numpy(r).to(a.device).float()
I._rank = _rank_avg                      # spearman_t looks up _rank in interp's globals at call time

# 2) include the GEA stride variants in the randomisation check
VARIANTS = ("gea", "gea_mid", "gea_shallow", "gea_deep", "effect", "gate_max", "gradcam", "saliency")
_orig = I.randomization_sanity
I.randomization_sanity = lambda model, x, task, **kw: _orig(model, x, task, variants=VARIANTS, **kw)

# 3) self-test: a lesion-like map vs a constant map must now give rho = 0
yy, xx = np.mgrid[:256, :256]
blob = np.maximum(np.exp(-((yy - 200) ** 2 + (xx - 200) ** 2) / 1800.) - 0.2, 0)
t = float(I.spearman_t(torch.tensor(blob, dtype=torch.float32).view(1, -1), torch.zeros(1, 65536)))
assert abs(t) < 1e-6, f"self-test failed: rho(blob, constant) = {t}"
print("self-test passed: rho(blob, constant map) =", t, flush=True)

def main():
    p = argparse.ArgumentParser(); p.add_argument("roots", nargs="+")
    p.add_argument("--all", action="store_true"); p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    runs = []
    for root in a.roots:
        for d in sorted(Path(root).glob("*/fold*_seed*")):
            tag = d.parent.name
            if (d / "best.pt").exists() and (d / "config.json").exists() and (a.all or "saga" in tag):
                runs.append(d)
    print(f"{len(runs)} runs", flush=True)
    if a.dry:
        for r in runs: print(r)
        return
    for i, d in enumerate(runs, 1):
        an = d / "analysis"
        if an.exists():
            for name in ("sanity_randomization.csv", "layer_response.csv"):
                f = an / name; bak = an / name.replace(".csv", "_oldrank.csv")
                if f.exists() and not bak.exists():
                    shutil.copy2(f, bak)                      # keep the old files, never overwrite a backup
        t0 = time.time()
        A.main(["--run_dir", str(d), "--do", "sanity,layers", "--force"])   # no --external, split=test
        print(f"[{i}/{len(runs)}] {d}  ({time.time() - t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main()