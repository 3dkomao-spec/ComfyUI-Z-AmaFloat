# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""load_audit.py — v1.2.9 轻量加载阶段时间线 (默认关闭, 零开销). 与 cinfba 包同格式."""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import time

ENABLED = os.environ.get("Z_AMAFLOAT_LOAD_AUDIT", "0").strip().lower() in (
    "1", "true", "yes", "on")
_PATH = (os.environ.get("Z_AMAFLOAT_LOAD_AUDIT_FILE")
         or os.path.join(tempfile.gettempdir(), "amafloat_load_audit.jsonl"))
_LOCK = threading.Lock()
_PID_TAG = os.getpid()


def enabled() -> bool:
    return ENABLED


def record(name: str, t0: float, t1: float, **extra) -> None:
    if not ENABLED:
        return
    rec = {
        "name": name,
        "pid": _PID_TAG,
        "start": round(float(t0), 5),
        "end": round(float(t1), 5),
        "dur_ms": round((float(t1) - float(t0)) * 1000.0, 3),
    }
    if extra:
        rec.update(extra)
    try:
        line = json.dumps(rec, ensure_ascii=False)
        with _LOCK:
            with open(_PATH, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError:
        pass


def mark(name: str, **extra) -> None:
    if not ENABLED:
        return
    now = time.time()
    record(name, now, now, **extra)


@contextlib.contextmanager
def span(name: str, **extra):
    if not ENABLED:
        yield None
        return
    t0 = time.time()
    try:
        yield None
    finally:
        record(name, t0, time.time(), **extra)


_HOOKED = False


def install_comfy_hooks() -> None:
    """在审计模式下包裹 ComfyUI 模型加载入口, 记录 TE/VAE/DiT 的加载与编码阶段."""
    global _HOOKED
    if not ENABLED or _HOOKED:
        return
    try:
        import comfy.model_management as mm
    except Exception:
        return

    def _wrap(obj, name, label, summarize=None):
        try:
            orig = getattr(obj, name)
        except Exception:
            return

        def wrapped(*a, **k):
            t0 = time.time()
            extra = {}
            if summarize is not None:
                try:
                    extra = summarize(a, k) or {}
                except Exception:
                    extra = {}
            try:
                return orig(*a, **k)
            finally:
                record(label, t0, time.time(), **extra)

        try:
            setattr(obj, name, wrapped)
        except Exception:
            pass

    def _sum_models(a, k):
        out = {}
        try:
            models = k.get("models", a[0] if a else None) or []
            names = []
            for m in models:
                inner = getattr(m, "model", m)
                names.append(type(inner).__name__)
            out["models"] = names
        except Exception:
            pass
        return out

    _wrap(mm, "load_models_gpu", "ComfyUI.load_models_gpu", _sum_models)
    _wrap(mm, "load_model_gpu", "ComfyUI.load_model_gpu", _sum_models)

    try:
        import comfy.sd as cds

        def _sum_sd(a, k):
            sd = k.get("sd", a[0] if a else None)
            return {"n_keys": len(sd) if hasattr(sd, "__len__") else 0}

        _wrap(cds, "load_diffusion_model_state_dict", "ComfyUI.load_diffusion_model_state_dict", _sum_sd)
    except Exception:
        pass
    _HOOKED = True
