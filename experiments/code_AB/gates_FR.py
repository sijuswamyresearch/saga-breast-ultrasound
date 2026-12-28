"""A4.6: extend GateTap to FReLU layers (gate = ones). SAGA behaviour is unchanged. Call install() before importing GateTap or explain users."""
import torch
import gates
from saga import SAGA
from models import FReLU

class GateTapFR(gates.GateTap):
    """Records (input, output, gate) of every SAGA layer (as before) and of every FReLU layer (gate fixed to one)."""
    def __enter__(self):
        self.records = []
        for name, m in self.model.named_modules():
            if isinstance(m, (SAGA, FReLU)):
                rec = dict(name=name, x=None, out=None, gate=None); self.records.append(rec)
                def pre(mod, a, r=rec):
                    r["x"] = a[0]
                if isinstance(m, SAGA):
                    self._prev.append((m, m.return_gate)); m.return_gate = True
                    def post(mod, a, o, r=rec):
                        r["out"], r["gate"] = o[0], o[1]
                else:
                    def post(mod, a, o, r=rec):   # FReLU returns a tensor: out = max(x, T) = x + ReLU(T - x), gate fixed to one
                        r["out"], r["gate"] = o, torch.ones_like(o)
                self._h.append(m.register_forward_pre_hook(pre)); self._h.append(m.register_forward_hook(post))
        return self

def install():
    gates.GateTap = GateTapFR
