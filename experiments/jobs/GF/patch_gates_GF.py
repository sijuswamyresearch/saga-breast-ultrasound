p = "/dist_home/siju/AFS/code_GF/gates.py"; t = open(p).read()
o1 = 'acc = {k: [] for k in ("gea", "effect", "gate", "gate_max")}'; assert t.count(o1) == 1
t = t.replace(o1, 'acc = {k: [] for k in ("gea", "effect", "gate", "gate_max", "gea_g1")}')
o2 = '                    "gate_max": (gate.amax(1, keepdim=True), _norm_minmax)}\n'; assert t.count(o2) == 1
t = t.replace(o2, o2 + '            vals["gea_g1"] = (F.relu(((e / gate.clamp_min(1e-6)) * g).sum(1, keepdim=True)), _norm_pos)   # A4.4 control: gate effect with G replaced by one, ReLU(T - x)\n')
o3 = '        a = grads[len(recs)].mean((2, 3), keepdim=True)'; assert t.count(o3) == 1
new = ('        for nm, cond in (("gea_g1_shallow", lambda s: s <= 2), ("gea_g1_mid", lambda s: s == 4), ("gea_g1_deep", lambda s: s >= 8)):\n'
       '            sel = [l["gea_g1"] for l in layers if cond(l["stride"])]\n'
       '            if sel:\n'
       '                maps[nm] = torch.stack(sel).mean(0)\n')
t = t.replace(o3, new + o3)
open(p, "w").write(t); print("patched")
