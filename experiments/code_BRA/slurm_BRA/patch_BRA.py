"""Protocol A4.9.10.3: three small edits to the code_BRA copy of code_A4. Run once in code_BRA after copying.
 1. data.py   : make_splits_file (official test folds, validation split grouped by patient) and get_data(fold_file=...)
 2. train.py  : --fold_file argument (stored in config.json, so evaluate.py rebuilds the same split)
 3. metrics.py: when a class is absent from the labels (BUS-BRA has no normal images), macro-F1 and macro-AUC use the classes present.
                With all classes present the original code path is used unchanged (regression test in gates_BRA.py)."""
from pathlib import Path
import sys
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")


def sub(fn, a, b):
    p = root / fn; s = p.read_text(encoding="utf-8")
    assert s.count(a) == 1, f"{fn}: anchor not unique/found: {a[:60]}"
    p.write_text(s.replace(a, b), encoding="utf-8")


sub("data.py", "def make_splits(data, fold, n_folds, seed, thr, val_folds=5):", '''def make_splits_file(data, fold, fold_file, seed, val_folds=5):
    """A4.9.10.3. Test = official fold `fold` of a CSV (columns stem,fold,group). Validation = StratifiedGroupKFold(val_folds, seed+1) on the
    other folds with groups = patient. Returns (train, val, test, n_groups) like make_splits."""
    import csv
    from sklearn.model_selection import StratifiedGroupKFold
    rows = {r["stem"]: r for r in csv.DictReader(open(fold_file))}
    miss = [i for i in data.ids if i not in rows]
    assert not miss, f"{len(miss)} images missing from {fold_file}, e.g. {miss[:3]}"
    fo = np.array([int(rows[i]["fold"]) for i in data.ids])
    _, groups = np.unique([rows[i]["group"] for i in data.ids], return_inverse=True)
    y = data.labels
    te, trv = np.where(fo == fold)[0], np.where(fo != fold)[0]
    skf2 = StratifiedGroupKFold(n_splits=val_folds, shuffle=True, random_state=seed + 1)
    a, b = next(iter(skf2.split(np.zeros(len(trv)), y[trv], groups[trv])))
    tr, va = trv[a], trv[b]
    assert len(te) > 0, "empty test fold"
    assert not (set(groups[tr]) & set(groups[te])) and not (set(groups[va]) & set(groups[te])), "patient leakage into test"
    assert not (set(groups[tr]) & set(groups[va])), "train/val patient leakage"
    return tr, va, te, int(len(np.unique(groups)))


def make_splits(data, fold, n_folds, seed, thr, val_folds=5):''')
sub("data.py", '    tr, va, te, ng = make_splits(full, g("fold", 0), g("n_folds", 5), g("split_seed", 0), g("dup_thr", 32), g("val_folds", 5))',
    '''    if g("fold_file"):
        tr, va, te, ng = make_splits_file(full, g("fold", 0), g("fold_file"), g("split_seed", 0), g("val_folds", 5))
    else:
        tr, va, te, ng = make_splits(full, g("fold", 0), g("n_folds", 5), g("split_seed", 0), g("dup_thr", 32), g("val_folds", 5))''')
sub("data.py", '        meta["dup_diag"] = dup_diagnostics(full.imgs)', '        meta["dup_diag"] = None if g("fold_file") else dup_diagnostics(full.imgs)')
sub("train.py", '    p.add_argument("--n_folds", type=int, default=5); p.add_argument("--fold", type=int, default=0)',
    '    p.add_argument("--n_folds", type=int, default=5); p.add_argument("--fold", type=int, default=0)\n    p.add_argument("--fold_file", default=None, help="A4.9.10.3: CSV stem,fold,group with official test folds and patient groups")')
sub("metrics.py", '''        out.update(acc=float((y == p).mean()), bal_acc=float(balanced_accuracy_score(y, p)),
                   f1_macro=float(f1_score(y, p, average="macro", labels=list(range(n_cls)), zero_division=0)))''',
    '''        present = [c for c in range(n_cls) if (y == c).any()]   # A4.9.10.3: all classes present -> identical to the original call
        out.update(acc=float((y == p).mean()), bal_acc=float(balanced_accuracy_score(y, p)),
                   f1_macro=float(f1_score(y, p, average="macro", labels=present, zero_division=0)))''')
sub("metrics.py", '''            out["auc_macro"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(n_cls))))''',
    '''            if len(present) == n_cls:
                out["auc_macro"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(n_cls))))
            else:   # a class is absent: mean of the one-vs-rest AUCs of the classes present
                vals = [out[f"auc_{['normal', 'benign', 'malignant'][c]}"] for c in present]
                out["auc_macro"] = float(np.mean(vals)) if all(np.isfinite(vals)) else float("nan")''')
print("patched", root)
