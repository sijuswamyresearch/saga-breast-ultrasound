"""A4.9.10.4: convert the BUS-BRA archive into the folder layout read by load_busi.  Original files are not changed.
Usage: python convert_BRA.py [--src .../BUS-BRA_raw/x/BUSBRA] [--dst .../BUS-BRA] [--force]
Writes dst/images/<class>_bus_NNNN-s.png, dst/masks/<stem>_mask.png (uint8 0/255), dst/folds.csv (stem,fold,group,pathology,device,birads,orig_id).
fold = official K5P fold minus 1 (0..4). group = Case (patient)."""
import argparse, csv, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--src", default="/dist_home/siju/AFS/BUS-BRA_raw/x/BUSBRA"); p.add_argument("--dst", default="/dist_home/siju/AFS/BUS-BRA"); p.add_argument("--force", action="store_true")
a = p.parse_args(); src, dst = Path(a.src), Path(a.dst)
if dst.exists() and any(dst.iterdir()) and not a.force:
    sys.exit(f"{dst} exists and is not empty: use --force to rebuild it")
(dst / "images").mkdir(parents=True, exist_ok=True); (dst / "masks").mkdir(exist_ok=True)
rows = list(csv.DictReader(open(src / "bus_data.csv"))); out = []
for r in rows:
    path = r["Pathology"].strip().lower(); assert path in ("benign", "malignant"), path
    stem = f"{path}_{r['ID']}"
    im = Image.open(src / "Images" / f"{r['ID']}.png"); mk = np.asarray(Image.open(src / "Masks" / f"mask_{r['ID'][4:]}.png")) > 0
    assert im.size == (mk.shape[1], mk.shape[0]), f"size mismatch {r['ID']}"
    assert mk.any(), f"empty mask {r['ID']}"
    shutil.copyfile(src / "Images" / f"{r['ID']}.png", dst / "images" / f"{stem}.png")
    Image.fromarray((mk * 255).astype(np.uint8)).save(dst / "masks" / f"{stem}_mask.png")
    out.append(dict(stem=stem, fold=int(r["K5P"]) - 1, group=r["Case"], pathology=path, device=r["Device"].split(" @")[0], birads=r["BIRADS"], orig_id=r["ID"]))
with open(dst / "folds.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(f"wrote {len(out)} images to {dst}")
