"""Protocol A4.9.10.6, gates G1 to G4.  Run before any training.  Writes a json and exits 1 on any failure.
Usage: SAGA_BACKEND=eager python slurm_BRA/gates_BRA.py --out study_BRA/gates_BRA_result.json   (run from code_BRA)"""
import argparse, csv, hashlib, importlib, json, os, re, sys
from pathlib import Path
import numpy as np
import torch

A = "/dist_home/siju/AFS"; BRA, A4 = f"{A}/code_BRA", f"{A}/code_A4"
p = argparse.ArgumentParser(); p.add_argument("--out", default="gates_BRA_result.json"); p.add_argument("--data", default=f"{A}/BUS-BRA")
p.add_argument("--raw_zip", default=f"{A}/BUS-BRA_raw/BUSBRA.zip"); p.add_argument("--busi", default=f"{A}/Curated BUSI"); a = p.parse_args()
sys.path.insert(0, BRA); os.chdir(BRA)
import data as D                                                      # code_BRA/data.py
R = {}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- G1 data
full = D.load_busi(a.data, 256)
rows = list(csv.DictReader(open(f"{a.data}/folds.csv")))
lab = np.asarray(full.labels); empty = np.array([m.sum() == 0 for m in full.masks])
g1 = dict(md5_zip=md5(a.raw_zip), md5_expected="94395b21049c12fd8973554ac93f1977", n_images=len(full), n_benign=int((lab == 1).sum()), n_malignant=int((lab == 2).sum()),
          n_normal=int((lab == 0).sum()), n_patients=len({r["group"] for r in rows}), n_empty_masks=int(empty.sum()), folds_csv_rows=len(rows),
          ids_equal_folds_csv=bool(set(full.ids) == {r["stem"] for r in rows}),
          n_devices={d: sum(r["device"] == d for r in rows) for d in sorted({r["device"] for r in rows})})
g1["pass"] = bool(g1["md5_zip"] == g1["md5_expected"] and g1["n_images"] == 1875 and g1["n_benign"] == 1268 and g1["n_malignant"] == 607 and g1["n_normal"] == 0
                  and g1["n_patients"] == 1064 and g1["n_empty_masks"] == 0 and g1["ids_equal_folds_csv"])
R["G1"] = g1; print("G1", g1, flush=True)

# ---------------------------------------------------------------- G2 split
fo = {r["stem"]: int(r["fold"]) for r in rows}; g2 = dict(folds=[]); ok2 = True
for k in range(5):
    tr, va, te, ng = D.make_splits_file(full, k, f"{a.data}/folds.csv", 0, 5)     # the function asserts patient disjointness
    grp = {r["stem"]: r["group"] for r in rows}
    gs = lambda idx: {grp[full.ids[i]] for i in idx}
    disjoint = not (gs(tr) & gs(va)) and not (gs(tr) & gs(te)) and not (gs(va) & gs(te))
    official = {full.ids[i] for i in te} == {s for s, f in fo.items() if f == k}
    f = dict(fold=k, n_train=len(tr), n_val=len(va), n_test=len(te), val_malignant=int((lab[va] == 2).sum()), test_malignant=int((lab[te] == 2).sum()),
             patients_disjoint=bool(disjoint), test_equals_official_fold=bool(official), pass_=bool(disjoint and official and len(te) >= 300))
    ok2 &= f["pass_"]; g2["folds"].append(f)
g2["pass"] = bool(ok2); R["G2"] = g2; print("G2", g2, flush=True)

# ---------------------------------------------------------------- G3 overlap with BUSI (256-bit difference hash, as dup_groups)
def bits(imgs):
    t = torch.from_numpy(imgs).float().unsqueeze(1); small = torch.nn.functional.interpolate(t, size=(16, 17), mode="area")
    return (small[..., 1:] > small[..., :-1]).flatten(1).float()


busi = D.load_busi(a.busi, 256); b1, b2 = bits(full.imgs), bits(busi.imgs)
ham = b1 @ (1 - b2).T + (1 - b1) @ b2.T
g3 = dict(n_bra=len(full), n_busi=len(busi), min_hamming=int(ham.min()), pairs_le_8=int((ham <= 8).sum()), pass_=bool((ham <= 8).sum() == 0))
g3["pass"] = g3.pop("pass_"); R["G3"] = g3; print("G3", g3, flush=True)

# ---------------------------------------------------------------- G4 pipeline
def cfg_vals(path):
    out = {}
    for ln in open(path):
        for m in re.finditer(r'export (LR|EPOCHS|SEEDS|REGS)="\$\{\w+:-([^}]*)\}"', ln):
            out[m.group(1)] = m.group(2)
        m2 = re.match(r"export SAGA_BACKEND=(\w+)", ln.strip())
        if m2:
            out["SAGA_BACKEND"] = m2.group(1)
    return out


ca, cb = cfg_vals(f"{A4}/slurm_A4/config_A4.sh"), cfg_vals(f"{BRA}/slurm_BRA/config_BRA.sh")
same_cfg = {k: (set(ca[k].split()) == set(cb[k].split())) for k in ("LR", "EPOCHS", "SEEDS", "REGS", "SAGA_BACKEND") if k in ca and k in cb}
unchanged = {f: sha(f"{BRA}/{f}") == sha(f"{A4}/{f}") for f in ("models.py", "evaluate.py", "gates.py", "interp.py", "saga_backend.py")}
patched_only = {f: sha(f"{BRA}/{f}") != sha(f"{A4}/{f}") for f in ("data.py", "train.py", "metrics.py")}


def load_pair():
    sys.path[:] = [x for x in sys.path if x not in (BRA, A4)]; res = {}
    for tag, path in (("A4", A4), ("BRA", BRA)):
        for m in ("data", "metrics"):
            sys.modules.pop(m, None)
        sys.path.insert(0, path); res[tag] = (importlib.import_module("data"), importlib.import_module("metrics")); sys.path.remove(path)
    return res


pair = load_pair(); dA, mA = pair["A4"]; dB, mB = pair["BRA"]
busi_full = dA.load_busi(a.busi, 256); reg_split = True
for k in range(5):
    x = dA.make_splits(busi_full, k, 5, 0, 32, 5); y = dB.make_splits(busi_full, k, 5, 0, 32, 5)
    reg_split &= all(np.array_equal(u, v) for u, v in zip(x[:3], y[:3])) and x[3] == y[3]
rng = np.random.default_rng(0)


def fake(n, classes):
    rows = []
    for i in range(n):
        y = int(rng.choice(classes)); pr = rng.dirichlet(np.ones(3))
        rows.append(dict(id=f"i{i}", label=y, dice=float(rng.random()), iou=float(rng.random()), hd95=float(rng.random() * 10), pred_area=0.1, gt_area=0.1, miss=0, false_det=0,
                         pred_label=int(pr.argmax()), p0=float(pr[0]), p1=float(pr[1]), p2=float(pr[2])))
    return rows


r3 = fake(300, [0, 1, 2]); sA, sB = mA.summarize(r3), mB.summarize(r3)
reg_metrics = all((np.isnan(sA[k]) and np.isnan(sB[k])) or np.isclose(sA[k], sB[k]) for k in sA if isinstance(sA[k], float))
r2 = fake(300, [1, 2]); s2 = mB.summarize(r2)
two_class_ok = bool(np.isfinite(s2["auc_macro"]) and np.isfinite(s2["f1_macro"]) and np.isclose(s2["auc_macro"], np.mean([s2["auc_benign"], s2["auc_malignant"]])))
sys.path.insert(0, BRA)
for _m in ('data', 'metrics'):
    sys.modules.pop(_m, None)
from models import build_model, count_params
params = {}
for arm in ("relu", "frelu", "saga", "saga_k1", "au_relu", "au_frelu", "au_saga", "au_saga_k1"):
    params[arm] = count_params(build_model(arm, 8))
g4 = dict(config_same_as_A4=same_cfg, unchanged_files_identical_to_code_A4=unchanged, patched_files_differ=patched_only, regression_BUSI_splits_identical=bool(reg_split),
          regression_metrics_all_classes_identical=bool(reg_metrics), two_class_metrics_finite_and_mean_of_present=two_class_ok, all_eight_arms_build=params,
          file_sha256_16={f: sha(f"{BRA}/{f}") for f in ("data.py", "train.py", "metrics.py", "models.py", "evaluate.py", "gates.py", "interp.py", "saga_backend.py")})
g4["pass"] = bool(all(same_cfg.values()) and len(same_cfg) == 5 and all(unchanged.values()) and all(patched_only.values()) and reg_split and reg_metrics and two_class_ok)
R["G4"] = g4; print("G4", g4, flush=True)
R["ALL_PASS"] = bool(all(R[g]["pass"] for g in ("G1", "G2", "G3", "G4")))
json.dump(R, open(a.out, "w"), indent=1, default=str); print("ALL_PASS" if R["ALL_PASS"] else "FAILED"); sys.exit(0 if R["ALL_PASS"] else 1)
