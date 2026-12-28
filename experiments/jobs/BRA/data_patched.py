"""Data utilities: BUSI / generic folder loaders, duplicate-aware splits,
GPU augmentation, multiplicative speckle injection, and a *smoke-test only*
synthetic ultrasound generator."""
from __future__ import annotations
import hashlib, json, math, os, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLASS_NAMES = ["normal", "benign", "malignant"]
_NAME2ID = {n: i for i, n in enumerate(CLASS_NAMES)}
_IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ----------------------------------------------------------------------------
# container
# ----------------------------------------------------------------------------
class ArrayData:
    """In-memory dataset. imgs uint8 (N,H,W), masks uint8 (N,H,W), labels int (N,) (-1 = unknown)."""
    def __init__(self, imgs, masks, labels, ids):
        self.imgs, self.masks = imgs, masks
        self.labels, self.ids = np.asarray(labels, dtype=np.int64), list(ids)

    def __len__(self):
        return len(self.ids)

    def subset(self, idx):
        idx = np.asarray(idx)
        return ArrayData(self.imgs[idx], self.masks[idx], self.labels[idx], [self.ids[i] for i in idx])

    def batch(self, idx, device):
        x = torch.from_numpy(self.imgs[idx]).to(device).float().div_(255.0).unsqueeze(1)
        m = torch.from_numpy(self.masks[idx]).to(device).float().unsqueeze(1)
        y = torch.from_numpy(self.labels[idx]).long().to(device)
        return x, m, y


def _load_gray(p, size):
    return np.asarray(Image.open(p).convert("L").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def _load_mask(paths, size):
    m = np.zeros((size, size), np.uint8)
    for p in paths:  # BUSI stores several lesions as _mask_1, _mask_2 ... -> union
        mm = Image.open(p).convert("L").resize((size, size), Image.NEAREST)
        m |= (np.asarray(mm) > 127).astype(np.uint8)
    return m


# ----------------------------------------------------------------------------
# loaders
# ----------------------------------------------------------------------------
def _find_busi_root(root):
    root = Path(root).expanduser().resolve()
    for cand in (root, root / "Curated BUSI", root / "Dataset_BUSI_with_GT"):
        if (cand / "images").is_dir() or (cand / "benign").is_dir():
            return cand
    raise FileNotFoundError(f"No BUSI-compatible layout under {root}. Expected <root>/images/ (+masks/) "
                            f"or <root>/{{normal,benign,malignant}}/ (also searched 'Curated BUSI' and 'Dataset_BUSI_with_GT' inside it).")


def load_busi(root, size):
    """Auto-detects two layouts.
    (A) curated/flat:   <root>/images/benign_id_193.png  +  <root>/masks/benign_id_193_mask.png   (class = filename prefix)
    (B) original BUSI:  <root>/{normal,benign,malignant}/xxx (n).png  +  xxx (n)_mask[_k].png
    <root> may also be the parent folder that contains 'Curated BUSI' or 'Dataset_BUSI_with_GT'."""
    root = _find_busi_root(root)
    imgs, masks, labels, ids = [], [], [], []
    if (root / "images").is_dir():
        mdir = root / "masks"
        for p in sorted(q for q in (root / "images").iterdir() if q.suffix.lower() in _IMG_EXT):
            cname = p.stem.split("_")[0].lower()
            if cname not in _NAME2ID:
                raise ValueError(f"Cannot infer class from file name '{p.name}' (expected normal_/benign_/malignant_ prefix)")
            ms = sorted(mdir.glob(p.stem + "_mask*")) if mdir.is_dir() else []
            imgs.append(_load_gray(p, size)); masks.append(_load_mask(ms, size))
            labels.append(_NAME2ID[cname]); ids.append(p.stem)
    else:
        for cname, lab in _NAME2ID.items():
            d = root / cname
            if not d.exists():
                raise FileNotFoundError(f"Neither <root>/images nor <root>/{cname} found under {root}")
            for p in sorted(d.glob("*.png")):
                if "_mask" in p.stem:
                    continue
                ms = sorted(d.glob(p.stem + "_mask*.png"))
                imgs.append(_load_gray(p, size)); masks.append(_load_mask(ms, size))
                labels.append(lab); ids.append(f"{cname}/{p.stem}")
    if not imgs:
        raise RuntimeError(f"No images found under {root}")
    lab_arr, empty = np.asarray(labels), np.array([m.sum() == 0 for m in masks])
    print(f"[data] {len(imgs)} images from {root}", flush=True)
    for c, nm in enumerate(CLASS_NAMES):
        sel = lab_arr == c
        if sel.any():
            print(f"[data]   {nm:10s}: {int(sel.sum()):4d} images | {int((empty & sel).sum()):4d} empty masks | "
                  f"{int((~empty & sel).sum()):4d} non-empty masks", flush=True)
    if (~empty & (lab_arr == 0)).any():
        print("[data] WARNING: some 'normal' images have non-empty masks; check the dataset labelling.", flush=True)
    if (empty & (lab_arr > 0)).any():
        print("[data] WARNING: some lesion images have EMPTY masks; they will be treated as lesion-free in segmentation.", flush=True)
    return ArrayData(np.stack(imgs), np.stack(masks), labels, ids)


def load_folder(root, size):
    """Generic external dataset: root/images/*.ext, root/masks/<same stem>.ext,
    optional root/labels.csv with columns stem,label (label in {normal,benign,malignant,0,1,2})."""
    root = Path(root)
    mdir = root / "masks" if (root / "masks").is_dir() else None   # image-only external sets are allowed
    ims = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in _IMG_EXT)
    lab = {}
    if (root / "labels.csv").exists():
        import csv
        for r in csv.DictReader(open(root / "labels.csv")):
            v = r["label"].strip().lower()
            lab[r["stem"]] = _NAME2ID[v] if v in _NAME2ID else int(v)
    imgs, masks, labels, ids = [], [], [], []
    for p in ims:
        mp = (sorted(mdir.glob(p.stem + ".*")) + sorted(mdir.glob(p.stem + "_mask*"))) if mdir else []   # fix 2026-12-18: also match <stem>_mask*.png
        imgs.append(_load_gray(p, size)); masks.append(_load_mask(mp, size))
        labels.append(lab.get(p.stem, -1)); ids.append(p.stem)
    return ArrayData(np.stack(imgs), np.stack(masks), labels, ids)


def make_synthetic(n, size, seed=0):
    """SMOKE-TEST ONLY. Fully developed speckle + hypoechoic ellipse. Not a substitute for real data."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    imgs, masks, labels = [], [], []
    for i in range(n):
        lab = i % 3
        bg = 0.45 + 0.15 * gaussian_filter(rng.standard_normal((size, size)), size / 8)
        n1, n2 = (gaussian_filter(rng.standard_normal((size, size)), 1.0) for _ in range(2))
        speck = np.sqrt(n1 ** 2 + n2 ** 2); speck /= speck.mean()
        m = np.zeros((size, size), np.float32)
        if lab > 0:
            cy, cx = rng.uniform(0.3, 0.7, 2) * size
            r0 = size * (0.10 if lab == 1 else 0.16)
            ang = np.arctan2(yy - cy, xx - cx)
            wob = 0.0 if lab == 1 else 0.25 * np.sin(5 * ang + rng.uniform(0, 6)) 
            rad = r0 * (1 + wob)
            m = (np.hypot(yy - cy, xx - cx) < rad).astype(np.float32)
            bg = bg * (1 - 0.6 * gaussian_filter(m, 1.5))
        img = np.clip(bg * speck * 0.8, 0, 1)
        imgs.append((img * 255).astype(np.uint8)); masks.append(m.astype(np.uint8)); labels.append(lab)
    return ArrayData(np.stack(imgs), np.stack(masks), labels, [f"syn/{i}" for i in range(n)])


# ----------------------------------------------------------------------------
# duplicate-aware splitting
# ----------------------------------------------------------------------------
def dup_groups(imgs, thr=32):
    """Near-duplicate groups from a 256-bit difference hash (Hamming distance <= thr).
    BUSI has no patient IDs, so this is the best available proxy for patient-level leakage control."""
    t = torch.from_numpy(imgs).float().unsqueeze(1)
    small = F.interpolate(t, size=(16, 17), mode="area")
    bits = (small[..., 1:] > small[..., :-1]).flatten(1).float()
    ham = bits @ (1 - bits).T + (1 - bits) @ bits.T
    n = len(imgs); parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    ii, jj = torch.nonzero(torch.triu(ham <= thr, diagonal=1), as_tuple=True)
    for i, j in zip(ii.tolist(), jj.tolist()):
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    _, groups = np.unique(roots, return_inverse=True)
    return groups


def dup_diagnostics(imgs, thrs=(8, 16, 24, 32), verbose=True):
    """Group statistics at several Hamming thresholds, to justify the chosen one (report the sensitivity in the paper).
    A LARGER threshold merges more images, which lowers leakage risk but can create very large groups that unbalance folds."""
    out = {}
    for t in thrs:
        _, c = np.unique(dup_groups(imgs, t), return_counts=True)
        out[str(t)] = dict(n_groups=int(len(c)), max_group=int(c.max()), singletons=int((c == 1).sum()), images_in_multi=int(c[c > 1].sum()))
        if verbose:
            print(f"[data] dup thr={t:2d}: {len(c)} groups, largest {int(c.max())}, singletons {int((c == 1).sum())}, "
                  f"images in multi-image groups {int(c[c > 1].sum())}", flush=True)
    return out


def make_splits_file(data, fold, fold_file, seed, val_folds=5):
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


def make_splits(data, fold, n_folds, seed, thr, val_folds=5):
    from sklearn.model_selection import StratifiedGroupKFold
    groups = dup_groups(data.imgs, thr); y = data.labels
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    trv, te = list(skf.split(np.zeros(len(y)), y, groups))[fold]
    skf2 = StratifiedGroupKFold(n_splits=val_folds, shuffle=True, random_state=seed + 1)
    a, b = next(iter(skf2.split(np.zeros(len(trv)), y[trv], groups[trv])))
    tr, va = trv[a], trv[b]
    assert not (set(groups[tr]) & set(groups[te])) and not (set(groups[va]) & set(groups[te])), "group leakage into test"
    assert not (set(groups[tr]) & set(groups[va])), "train/val group leakage"
    return tr, va, te, int(len(np.unique(groups)))


def get_data(cfg, verbose=False):
    """cfg: dict-like with dataset, data_root, size, fold, n_folds, split_seed, dup_thr, val_folds (default 5 -> 64/16/20)."""
    import sklearn
    g = lambda k, d=None: cfg[k] if k in cfg and cfg[k] is not None else d
    if g("dataset") == "synthetic":
        full = make_synthetic(g("n_synth", 240), g("size"), seed=123)
    else:
        full = load_busi(g("data_root"), g("size"))
    if g("fold_file"):
        tr, va, te, ng = make_splits_file(full, g("fold", 0), g("fold_file"), g("split_seed", 0), g("val_folds", 5))
    else:
        tr, va, te, ng = make_splits(full, g("fold", 0), g("n_folds", 5), g("split_seed", 0), g("dup_thr", 32), g("val_folds", 5))
    n = len(full)
    meta = dict(n_total=n, n_groups=ng, n_train=len(tr), n_val=len(va), n_test=len(te), split_ratio=[len(tr) / n, len(va) / n, len(te) / n],
                sklearn_version=sklearn.__version__, test_ids=[full.ids[i] for i in te],
                split_ids=dict(train=[full.ids[i] for i in tr], val=[full.ids[i] for i in va], test=[full.ids[i] for i in te]))
    if verbose:
        print(f"[data] split ratio train/val/test = {len(tr) / n:.2f}/{len(va) / n:.2f}/{len(te) / n:.2f} | sklearn {sklearn.__version__}", flush=True)
        meta["dup_diag"] = None if g("fold_file") else dup_diagnostics(full.imgs)
    return full.subset(tr), full.subset(va), full.subset(te), meta


# ----------------------------------------------------------------------------
# augmentation / noise
# ----------------------------------------------------------------------------
def augment(x, m, speckle_p=0.0, speckle_max=0.3, rng=None):
    """rng: torch.Generator on the same device as x (pass one per training run for a reproducible augmentation stream)."""
    B, dev = x.size(0), x.device
    R = lambda *shape: torch.rand(*shape, device=dev, generator=rng)
    ang = (R(B) * 2 - 1) * math.radians(10)
    sc = 1 + (R(B) * 2 - 1) * 0.10
    t = (R(B, 2) * 2 - 1) * 0.05
    flip = (R(B) < 0.5).float() * 2 - 1
    c, s_ = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c * flip, -s_, t[:, 0]], 1), torch.stack([s_ * flip, c, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    m = (F.grid_sample(m, grid, padding_mode="zeros", align_corners=False) > 0.5).float()
    gam = 1 + (R(B, 1, 1, 1) * 2 - 1) * 0.2
    con = 1 + (R(B, 1, 1, 1) * 2 - 1) * 0.15
    x = (x.clamp_min(1e-6) ** gam * con).clamp(0, 1)
    if speckle_p > 0:
        sel = (R(B, 1, 1, 1) < speckle_p).float()
        sig = R(B, 1, 1, 1) * speckle_max
        x = (x + sel * x * sig * torch.randn(x.shape, device=dev, generator=rng)).clamp(0, 1)
    return x, m


def image_seeds(ids, sigma, base=0):
    """Stable per-image seeds from (image id, speckle level, base). Uses blake2b, NOT Python's hash():
    hash() of a str is salted per process and PYTHONHASHSEED cannot be changed from inside a running process."""
    out = []
    for i in ids:
        key = f"{i}|{round(float(sigma), 4)}|{int(base)}".encode()
        out.append(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") & 0x7FFFFFFF)
    return out


def add_speckle(x, sigma, seeds=0):
    """Multiplicative speckle x' = x + x*sigma*N(0,1), clipped to [0,1]. `seeds`: list with one seed per image
    (use image_seeds) -> an image gets identical noise whatever the batch size/composition. An int is accepted
    for quick use and expands to seed+index (then noise depends on position in the batch)."""
    if sigma <= 0:
        return x
    B = x.size(0)
    if isinstance(seeds, (int, np.integer)):
        seeds = [int(seeds) + i for i in range(B)]
    assert len(seeds) == B, "need one seed per image"
    n = torch.empty(x.shape, dtype=x.dtype)
    for i, sd in enumerate(seeds):
        g = torch.Generator(device="cpu").manual_seed(int(sd) & 0x7FFFFFFF)
        n[i] = torch.randn(x.shape[1:], generator=g, dtype=x.dtype)
    return (x + x * sigma * n.to(x.device)).clamp(0, 1)


def seed_everything(seed, deterministic=False):
    """deterministic=True: cuDNN deterministic + torch deterministic algorithms (warn-only where unavailable).
    Reduces, but does not eliminate, run-to-run GPU differences; do not claim bit-identity across different hardware."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        torch.use_deterministic_algorithms(True, warn_only=True)
