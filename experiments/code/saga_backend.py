"""Chooses how SAGA is executed on the GPU.
  triton : the package's fused Triton kernel (fast; needs a C compiler AND the Python development headers, Python.h, on the node)
  eager  : the package's plain PyTorch implementation, out = x + sigmoid(G/T) * ReLU(T(x) - x) (same maths; slower, more memory)
Environment variable SAGA_BACKEND = auto (default) | triton (strict: fail if unavailable) | eager.
'auto' probes the Triton path once (forward + backward on a tiny tensor) and falls back to eager if it cannot run, printing one warning.
Use ONE backend for the whole study and report it; it is stored in every run's config (env.saga_backend)."""
from __future__ import annotations
import os
import torch

_state = {"done": False, "backend": "eager", "note": ""}


def configure(verbose=True):
    if _state["done"]:
        return _state["backend"]
    import saga.activation as sa
    mode = os.environ.get("SAGA_BACKEND", "auto").lower()
    if mode not in ("auto", "triton", "eager"):
        raise ValueError("SAGA_BACKEND must be auto, triton or eager")
    if mode == "eager" or not torch.cuda.is_available():
        sa.HAS_TRITON = False
        _state.update(done=True, backend="eager", note="requested" if mode == "eager" else "no CUDA device")
    elif not sa.HAS_TRITON:
        if mode == "triton":
            raise RuntimeError("SAGA_BACKEND=triton but Triton is not installed")
        _state.update(done=True, backend="eager", note="triton not installed")
    else:
        try:  # compile + run both kernels once
            m = sa.SAGA(8).cuda(); x = torch.randn(2, 8, 8, 8, device="cuda", requires_grad=True)
            m(x).sum().backward(); torch.cuda.synchronize()
            _state.update(done=True, backend="triton", note="probe ok")
        except Exception as e:
            if mode == "triton":
                raise
            sa.HAS_TRITON = False
            _state.update(done=True, backend="eager", note=f"triton probe failed: {type(e).__name__}")
            if verbose:
                print("[saga] Triton kernel unavailable on this node (" + str(e).strip().splitlines()[-1][:120] + "). "
                      "Falling back to the eager PyTorch implementation (same maths, slower). On the cluster this usually means "
                      "the Python development headers (Python.h) are missing.", flush=True)
    if verbose:
        print(f"[saga] backend = {_state['backend']} ({_state['note']})", flush=True)
    return _state["backend"]


def current():
    return _state["backend"] if _state["done"] else "unconfigured"
