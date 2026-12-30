# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Use the installed official loader with a private reader for H3 on Windows."""
import builtins
import functools
import logging
from types import FunctionType, SimpleNamespace
from .h3_file import H3File


def _private(fn, **values):
    def imports(name, *args, **kw):
        if name == "safetensors":
            return SimpleNamespace(safe_open=H3File)
        return builtins.__import__(name, *args, **kw)
    env = dict(fn.__globals__, **values)
    env["__builtins__"] = dict(vars(builtins), __import__=imports)
    copy = FunctionType(fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__)
    copy.__kwdefaults__ = fn.__kwdefaults__
    return copy


def _connected():
    from comfy_execution.utils import get_executing_context
    from server import PromptServer
    ctx = get_executing_context()
    if ctx:
        running, _ = PromptServer.instance.prompt_queue.get_current_queue_volatile()
        for item in running:
            if str(item[1]) == str(ctx.prompt_id):
                return any(n.get("class_type") == "L3AmaFloat" and
                           n.get("inputs", {}).get("model") == [str(ctx.node_id), 0]
                           for n in item[2].values())
    return False


def install():
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS.get("AmaFloatLoader")
    if cls is None or getattr(cls.run, "_z_reader", False):
        return
    original = cls.run
    load = original.__globals__["load_compressed"]
    lib = load.__globals__["amafloat"]
    loader = _private(load, amafloat=SimpleNamespace(load=_private(lib.load)),
                      _pin_args=lambda: {"pin_memory": False})
    def stream(path, budget_mb, reserve_mb, host_streaming):
        if not path.lower().endswith(".amaf.safetensors") or budget_mb != 0:
            raise ValueError("Z-L3 requires H3 .amaf.safetensors and budget_mb=0")
        logging.info("[Z-AmaFloat] official AmaFloatLoader: scoped H3 mapping, staged decode")
        patcher = loader(path, 0, reserve_mb, "on")
        patcher.model.diffusion_model._amafloat._z_path = path
        return patcher
    linked = _private(original, load_compressed=stream)
    @functools.wraps(original)
    def run(self, *args, **kw):
        return (linked if _connected() else original)(self, *args, **kw)
    run._z_reader = True
    cls.run = run

