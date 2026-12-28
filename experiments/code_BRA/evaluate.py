"""Post-training analyses for one run directory. Writes <run_dir>/analysis/*.json|csv|png|pdf and _done.json
  --do speckle      task performance under increasing multiplicative speckle (+ per-image CSVs for paired tests)
  --do interp       localisation + faithfulness of gate maps vs Grad-CAM / saliency / controls (several deletion baselines)
  --do sanity       cascading model-randomisation check (several seeds)
  --do stability    map stability under speckle (reported overall and for images whose prediction survived)
  --do layers       per-image response of each gate layer to speckle energy / edges / lesion
  --do efficiency   params, FLOPs (conv/matmul), latency, peak memory
  --do external     external folder datasets (--external name=path ...)
  --do qual         qualitative figures (random, fixed-seed case selection)
  --do normal       raw attribution magnitude on lesion vs NORMAL images (does a method stay silent on healthy tissue?)
  --do gatemaps     figures of the learned gate itself next to Grad-CAM / saliency / Sobel, and stage by stage
Finished analyses are recorded in analysis/_done.json and skipped on re-runs unless --force."""
from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import get_data, load_folder, seed_everything
from models import build_model, count_params
from gates import explain, GateScale
from metrics import predict_dataset, per_image_table, summarize
import interp as I

LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
VARIANTS = ["gea", "gea_shallow", "gea_mid", "gea_deep", "effect", "gate", "gate_max", "gradcam", "saliency", "sobel", "localvar", "random", "ag", "ag_fine"]
POSTHOC = ("gradcam", "saliency", "sobel", "localvar", "random", "ag", "ag_fine")
ORDER = ["speckle", "interp", "sanity", "stability", "layers", "intervene", "efficiency", "external", "qual", "gatemaps", "normal"]


def load_run(run_dir, dev, split="test", external_path=None):
    """split='val' evaluates on the validation images (used to choose design variants BEFORE touching the test split)."""
    cfg = json.load(open(Path(run_dir) / "config.json"))
    model = build_model(cfg["act"], cfg["base"]).to(dev)
    model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location=dev)); model.eval()
    
    if external_path is not None:
        from data import load_busi
        print(f"[Override] Dynamically loading external dataset layout from: {external_path}", flush=True)
        # Re-use the native load_busi routine since your transformed folder structure perfectly matches option (A)
        test = load_busi(external_path, size=cfg["size"])
        val = test
    else:
        _, val, test, _ = get_data(cfg)
        
    return cfg, model, (val if split == "val" else test)


#def load_run(run_dir, dev, split="test"):
#    """split='val' evaluates on the validation images (used to choose design variants BEFORE touching the test split)."""
#    cfg = json.load(open(Path(run_dir) / "config.json"))
#    model = build_model(cfg["act"], cfg["base"]).to(dev)
#    model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location=dev)); model.eval()
#    _, val, test, _ = get_data(cfg)
#    return cfg, model, (val if split == "val" else test)


def _save(path, obj):
    json.dump(obj, open(path, "w"), indent=1)


def _csv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def pick_idx(test, n, seed=0, lesion_only=False):
    """Class-stratified random subset (n<=0 or n>=pool -> everything, shuffled)."""
    rng = np.random.default_rng(seed)
    pool = np.where(test.labels > 0)[0] if lesion_only else np.arange(len(test))
    if n <= 0 or n >= len(pool):
        return rng.permutation(pool)
    labs = test.labels[pool]; uniq, counts = np.unique(labs, return_counts=True)
    exact = n * counts / counts.sum(); quota = np.floor(exact).astype(int)
    for k in np.argsort(-(exact - quota))[: n - quota.sum()]:
        quota[k] += 1
    out = []
    for u, q in zip(uniq, quota):
        out += rng.permutation(pool[labs == u])[:q].tolist()
    return rng.permutation(np.array(out, dtype=int))


def _has_saga(model):
    return any(m.__class__.__name__ == "SAGA" for m in model.modules())


# ----------------------------------------------------------------------------
def do_speckle(model, test, dev, out):
    res = {}
    for lv in LEVELS:
        sp, cp = predict_dataset(model, test, dev, speckle=lv, speckle_seed=1000)
        rows = per_image_table(test, sp, cp)
        _csv(out / f"speckle_per_image_{lv:.1f}.csv", rows)   # needed for paired per-image tests
        res[str(lv)] = summarize(rows)
    _save(out / "speckle_robustness.json", res)


def do_interp(model, test, dev, out, n_loc, n_faith, K, baselines):
    saga = _has_saga(model)
    has_ag = hasattr(model, "attention_maps")
    variants = [v for v in VARIANTS if (saga or v in POSTHOC) and (has_ag or not v.startswith("ag"))]
    loc, faith = [], []
    for task in ("seg", "cls"):
        for i in pick_idx(test, n_loc, seed=0, lesion_only=True):
            x, m, _ = test.batch(np.array([i]), dev)
            maps = explain(model, x, task)["maps"]; gt = m[0, 0].cpu().numpy() > 0.5
            for v in variants:
                s = I.localization_scores(maps[v][0, 0].cpu().numpy(), gt)
                if s:
                    loc.append(dict(task=task, variant=v, id=test.ids[i], **s))
        for i in pick_idx(test, n_faith, seed=1):
            x, _, _ = test.batch(np.array([i]), dev)
            maps = explain(model, x, task)["maps"]
            for bl in baselines:
                r = I.faithfulness_multi(model, x, {v: maps[v][0, 0] for v in variants}, task, K=K, baseline=bl)
                for v, s in (r or {}).items():
                    faith.append(dict(task=task, variant=v, id=test.ids[i], baseline=bl, **s))
    _csv(out / "localization.csv", loc); _csv(out / "faithfulness.csv", faith)


def do_sanity(model, test, dev, out, n, n_seeds):
    rows = []
    for task in ("seg", "cls"):
        x, _, _ = test.batch(pick_idx(test, n, seed=2, lesion_only=True), dev)
        rows += [dict(task=task, **r) for r in I.randomization_sanity(model, x, task, n_seeds=n_seeds)]
    _csv(out / "sanity_randomization.csv", rows)


def do_stability(model, test, dev, out, n):
    rows = []
    for task in ("seg", "cls"):
        idx = pick_idx(test, n, seed=3, lesion_only=True)
        x, _, _ = test.batch(idx, dev)
        rows += [dict(task=task, **r) for r in I.speckle_stability(model, x, task, [test.ids[i] for i in idx])]
    _csv(out / "stability_speckle.csv", rows)


def do_layers(model, test, dev, out, n):
    if not _has_saga(model):
        return
    idx = pick_idx(test, n, seed=4, lesion_only=True); x, m, _ = test.batch(idx, dev)
    _csv(out / "layer_response.csv", I.layer_response(model, x, m, "seg", ids=[test.ids[i] for i in idx]))


def do_intervene(model, test, dev, out):
    """Scale the gate effect of shallow / mid / deep SAGA layers (alpha in {0, 0.5, 1.5}; 1 = trained model) and record
    segmentation / classification at several speckle levels. Tests whether each stage causally matters, and whether the
    speckle-induced drop depends on a particular stage."""
    if not _has_saga(model):
        return
    rows = []
    conds = [("none", 1.0)] + [(g, al) for g in ("shallow", "mid", "deep", "all") for al in (0.0, 0.5, 1.5)]
    for sigma in (0.0, 0.3, 0.5):
        for group, alpha in conds:
            with GateScale(model, "all" if group == "none" else group, alpha):
                sp, cp = predict_dataset(model, test, dev, speckle=sigma, speckle_seed=1000)
            s = summarize(per_image_table(test, sp, cp))
            rows.append(dict(sigma=sigma, group=group, alpha=alpha, dice_lesion=s["dice_lesion"], iou_lesion=s["iou_lesion"],
                             acc=s.get("acc"), auc_macro=s.get("auc_macro"), false_det_normal=s["false_det_rate_normal"]))
    _csv(out / "gate_intervention.csv", rows)


def do_efficiency(model, cfg, dev, out):
    from torch.utils.flop_counter import FlopCounterMode
    s = cfg["size"]; x = torch.rand(1, 1, s, s, device=dev)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            model(x)
        for _ in range(5):
            model(x)
        if dev == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(30):
            t = time.perf_counter(); model(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
    _save(out / "efficiency.json", dict(
        params_M=count_params(model) / 1e6,
        gflops_conv_matmul=fc.get_total_flops() / 1e9,  # elementwise ops (sigmoid, max, ...) are not counted
        latency_ms_median=float(np.median(ts) * 1e3), device=dev, saga_backend=__import__('saga_backend').current(),
        peak_mem_MB=(torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else None)))


def do_external(model, cfg, dev, out, spec):
    name, root = spec.split("=", 1)
    ext = load_folder(root, cfg["size"])
    sp, cp = predict_dataset(model, ext, dev)
    rows = per_image_table(ext, sp, cp)
    _csv(out / f"external_{name}_per_image.csv", rows)
    _save(out / f"external_{name}.json", summarize(rows))


def _contour(ax, m):
    if m.sum() > 0:
        ax.contour(m, levels=[0.5], colors="lime", linewidths=1.0)


def do_qual(model, test, dev, out, n):
    saga = _has_saga(model); rng = np.random.default_rng(0); per = max(1, n // 3)
    sel = np.concatenate([rng.permutation(np.where(test.labels == c)[0])[:per] for c in (1, 2, 0)])[:n]
    cols = ["Image + GT", "Seg. prediction", "Gate-effect x gradient (seg)" if saga else "Grad-CAM (seg)", "Grad-CAM (seg)", "Gate-effect x gradient (cls)" if saga else "Grad-CAM (cls)"]
    fig, axs = plt.subplots(len(sel), len(cols), figsize=(2.4 * len(cols), 2.4 * len(sel))); axs = np.atleast_2d(axs)
    for r, i in enumerate(sel):
        x, m, y = test.batch(np.array([i]), dev)
        es, ec = explain(model, x, "seg"), explain(model, x, "cls")
        img, gt = x[0, 0].cpu().numpy(), m[0, 0].cpu().numpy(); k = "gea" if saga else "gradcam"
        panels = [(None, "plain"), (es["seg_prob"][0, 0].cpu().numpy() > 0.5, "pred"), (es["maps"][k][0, 0].cpu().numpy(), "ov"),
                  (es["maps"]["gradcam"][0, 0].cpu().numpy(), "ov"), (ec["maps"][k][0, 0].cpu().numpy(), "ov")]
        for c, (arr, kind) in enumerate(panels):
            ax = axs[r, c]; ax.imshow(img, cmap="gray")
            if kind == "ov":
                ax.imshow(arr, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            elif kind == "pred":
                ax.contour(arr.astype(float), levels=[0.5], colors="red", linewidths=1)
            _contour(ax, gt); ax.axis("off")
            if r == 0:
                ax.set_title(cols[c], fontsize=8)
        axs[r, 0].text(2, 10, ["normal", "benign", "malignant"][int(y)] + f" ({test.ids[i]})", color="yellow", fontsize=6)
    fig.tight_layout(); fig.savefig(out / "qualitative.png", dpi=200); fig.savefig(out / "qualitative.pdf"); plt.close(fig)
    if saga:
        i = int(rng.permutation(np.where(test.labels > 0)[0])[0]); x, m, _ = test.batch(np.array([i]), dev)
        lay = explain(model, x, "seg", with_layers=True)["layers"]
        nc = 6; nr = int(np.ceil(len(lay) / nc)); fig, axs = plt.subplots(nr, nc, figsize=(2 * nc, 2 * nr)); axs = np.atleast_2d(axs)
        for a in axs.ravel():
            a.axis("off")
        for a, l in zip(axs.ravel(), lay):
            a.imshow(x[0, 0].cpu(), cmap="gray"); a.imshow(l["gea"][0, 0].cpu(), cmap="jet", alpha=0.5, vmin=0, vmax=1)
            a.set_title(f"{l['name']} (1/{int(l['stride'])})", fontsize=6)
        fig.tight_layout(); fig.savefig(out / "layerwise_gea.png", dpi=200); plt.close(fig)


def do_gatemaps(model, test, dev, out, n_cases, variant):
    """Figures that show the LEARNED GATE ITSELF next to the other tools (SAGA networks only).
    gatemaps_<task>.png : cases x [raw gate (mean), raw gate (max), gate effect g*boost, gate-effect x gradient, Grad-CAM, saliency, Sobel]
    gatemaps_layers.png : one lesion case; rows = gate variants, columns = the 9 U-Net stages (second SAGA layer of each block)
    Raw gate and effect panels are min-max stretched per image (the raw gate lives in a narrow band, stated in each panel title)."""
    if not _has_saga(model):
        return
    rng = np.random.default_rng(1); per = max(1, n_cases // 3)
    sel = np.concatenate([rng.permutation(np.where(test.labels == c)[0])[:per] for c in (1, 2, 0)])
    cols = [("Image + GT", None), ("Raw gate\n(mean over channels)", "gate"), ("Raw gate\n(max over channels)", "gate_max"),
            ("Gate effect g*boost\n(no gradient)", "effect"), (f"Gate-effect x gradient\n({variant})", variant),
            ("Grad-CAM\n(post-hoc)", "gradcam"), ("Saliency\n(post-hoc)", "saliency"), ("Sobel edges\n(not learned)", "sobel")]
    names = ["normal", "benign", "malignant"]
    for task in ("seg", "cls"):
        fig, axs = plt.subplots(len(sel), len(cols), figsize=(2.0 * len(cols), 2.1 * len(sel))); axs = np.atleast_2d(axs)
        for r, i in enumerate(sel):
            x, m, y = test.batch(np.array([i]), dev)
            res = explain(model, x, task, with_layers=True); maps = res["maps"]
            lo, hi = min(l["gate_lo"] for l in res["layers"]), max(l["gate_hi"] for l in res["layers"])
            img, gt = x[0, 0].cpu().numpy(), m[0, 0].cpu().numpy()
            for c, (title, key) in enumerate(cols):
                ax = axs[r, c]; ax.imshow(img, cmap="gray")
                if key is not None and key in maps:
                    ax.imshow(maps[key][0, 0].cpu().numpy(), cmap="jet", alpha=0.5, vmin=0, vmax=1)
                _contour(ax, gt); ax.axis("off")
                if r == 0:
                    ax.set_title(title, fontsize=7)
                if key == "gate":
                    ax.text(2, img.shape[0] - 4, f"gate {lo:.2f}-{hi:.2f}", color="white", fontsize=6)
            axs[r, 0].text(2, 10, names[int(y)], color="yellow", fontsize=7)
        fig.suptitle(f"{task}: learned gate vs other tools (green contour = expert lesion mask)", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"gatemaps_{task}.png", dpi=200); fig.savefig(out / f"gatemaps_{task}.pdf"); plt.close(fig)
    lesion = [i for i in sel if test.labels[i] > 0][:1] or [int(sel[0])]
    x, m, _ = test.batch(np.array([lesion[0]]), dev)
    res = explain(model, x, "seg", with_layers=True); lay = [l for l in res["layers"] if l["name"].endswith("act2")]
    rows = [("raw gate (mean)", "gate"), ("raw gate (max)", "gate_max"), ("gate effect", "effect"), ("gate-effect x grad", "gea")]
    fig, axs = plt.subplots(len(rows), len(lay), figsize=(1.9 * len(lay), 1.9 * len(rows))); axs = np.atleast_2d(axs)
    img, gt = x[0, 0].cpu().numpy(), m[0, 0].cpu().numpy()
    for r, (rn, key) in enumerate(rows):
        for c, l in enumerate(lay):
            ax = axs[r, c]; ax.imshow(img, cmap="gray"); ax.imshow(l[key][0, 0].cpu().numpy(), cmap="jet", alpha=0.5, vmin=0, vmax=1)
            _contour(ax, gt); ax.axis("off")
            if r == 0:
                ax.set_title(f"{l['name'].split('.')[0]} (1/{int(l['stride'])})\ngate {l['gate_lo']:.2f}-{l['gate_hi']:.2f}", fontsize=6)
            if c == 0:
                ax.text(2, 12, rn, color="yellow", fontsize=6)
    fig.suptitle("Stage by stage: learned gate (top) to gate-effect attribution (bottom); segmentation task", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "gatemaps_layers.png", dpi=200); fig.savefig(out / "gatemaps_layers.pdf"); plt.close(fig)


def do_normal(model, test, dev, out):
    """Raw (un-normalised) attribution magnitude for EVERY test image (lesion and normal), both tasks.
    Per-image normalised maps always contain a hotspot, so whether a method stays silent on normal tissue can only be judged from raw
    magnitudes. Scale-free summaries (lesion-vs-normal separation) are computed in report.py."""
    rows = []
    for task in ("seg", "cls"):
        for i in range(len(test)):
            x, _, y = test.batch(np.array([i]), dev)
            for v, m in explain(model, x, task)["raw"].items():
                m = m[0, 0]
                rows.append(dict(task=task, variant=v, id=test.ids[i], label=int(y), energy_mean=float(m.mean()), energy_max=float(m.max()),
                                 energy_p99=float(torch.quantile(m.flatten(), 0.99))))
    _csv(out / "normal_response.csv", rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--do", default=",".join(o for o in ORDER if o != "external"))
    p.add_argument("--n_loc", type=int, default=0, help="lesion images for localisation (0 = all test lesion images)")
    p.add_argument("--n_faith", type=int, default=60); p.add_argument("--faith_baselines", default="blur,mean")
    p.add_argument("--n_sanity", type=int, default=30); p.add_argument("--sanity_seeds", type=int, default=3)
    p.add_argument("--K", type=int, default=10); p.add_argument("--n_qual", type=int, default=6)
    p.add_argument("--external", nargs="*", default=[], help="name=path of external folder datasets")
    p.add_argument("--map_variant", default="gea", help="gate-attribution variant drawn in the gatemaps figures (use the one in results/chosen_variant.json)")
    p.add_argument("--n_gatemaps", type=int, default=6)
    p.add_argument("--force", action="store_true", help="recompute analyses already recorded in _done.json")
    p.add_argument("--split", default="test", choices=["test", "val"], help="val: run on validation images, writes analysis_val/")
    a = p.parse_args(argv)
    seed_everything(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
        # --- NEW EXTRACT CODE FOR EXTERNAL DATA OVERRIDE ---
    ext_path = None
    if a.external:
        # Takes the first provided external spec, e.g., "name=/path/to/folder"
        first_spec = a.external[0]
        ext_path = first_spec.split("name=")[-1] if "name=" in first_spec else first_spec.split("=")[-1]

    # Pass the extracted path straight into your updated load_run function
    cfg, model, test = load_run(a.run_dir, dev, a.split, external_path=ext_path)
    # ---------------------------------------------------

    out = Path(a.run_dir) / ("analysis" if a.split == "test" else "analysis_val"); out.mkdir(exist_ok=True)


    #cfg, model, test = load_run(a.run_dir, dev, a.split)
    #out = Path(a.run_dir) / ("analysis" if a.split == "test" else "analysis_val"); out.mkdir(exist_ok=True)
    dpath = out / "_done.json"; done = json.load(open(dpath)) if dpath.exists() else {}
    todo = set(a.do.split(","))
    if a.external:
        todo.add("external")
    jobs = {"speckle": lambda: do_speckle(model, test, dev, out),
            "interp": lambda: do_interp(model, test, dev, out, a.n_loc, a.n_faith, a.K, a.faith_baselines.split(",")),
            "sanity": lambda: do_sanity(model, test, dev, out, a.n_sanity, a.sanity_seeds),
            "stability": lambda: do_stability(model, test, dev, out, a.n_sanity),
            "layers": lambda: do_layers(model, test, dev, out, a.n_sanity),
            "intervene": lambda: do_intervene(model, test, dev, out),
            "efficiency": lambda: do_efficiency(model, cfg, dev, out),
            "qual": lambda: do_qual(model, test, dev, out, a.n_qual),
            "gatemaps": lambda: do_gatemaps(model, test, dev, out, a.n_gatemaps, a.map_variant),
            "normal": lambda: do_normal(model, test, dev, out)}
    for name in ORDER:
        if name not in todo:
            continue
        if name == "external":
            for spec in a.external:
                key = f"external:{spec.split('=')[0]}"
                if a.force or key not in done:
                    do_external(model, cfg, dev, out, spec); done[key] = time.strftime("%F %T"); _save(dpath, done)
            continue
        if a.force or name not in done:
            jobs[name](); done[name] = time.strftime("%F %T"); _save(dpath, done)   # recorded only after the analysis finished
    print("analysis written to", out, "| done:", sorted(done))


if __name__ == "__main__":
    main()
