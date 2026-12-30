# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""encode_cache.py — v1.2.9 编码缓存 (MiniMax H3 ReferenceToVideo 条件编码).

仅缓存「决定性」的 Conditioning 编码结果:
    MiniMaxH3ReferenceToVideo.execute(clip, prompt, width, height, length, ...)
其中 `latent` 输出只依赖 width/height/length (纯零填充, 微秒级), 每次重新生成;
重量级的 `cond = clip.tokenize + clip.encode_from_tokens_scheduled (+ ref VAE latents)`
与 length 无关。键只包含真正影响 cond 的输入:
  clip/vae/audio_vae 身份、prompt、width/height/ref_image_size (影响 ref 缩放面积)、
  ref 图像/视频采样帧/音频波形的精确内容哈希。
因此: 同 prompt/同参考/同分辨率, 仅修改视频帧数(length)时可安全命中 (正是 5s→13s 场景);
分辨率或任一参考内容变化则不会命中。
返回前递归 clone cond 张量, 避免下游 in-place 修改污染缓存。
所有结果与未缓存路径逐位一致 (同一计算图输出, 未做任何数值变换)。

环境变量: CINFBA_ENCODE_CACHE=0 关闭; CINFBA_ENCODE_CACHE_MAX=2 条目上限。
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict

import torch

try:
    from . import load_audit
except Exception:  # pragma: no cover
    load_audit = None

_LOCK = threading.Lock()
_CACHE: "OrderedDict[str, tuple]" = OrderedDict()
_HITS = 0
_MISSES = 0
_INSTALLED = False
_MAX_ENTRIES = 2
_ENABLED = True
try:
    import os as _os
    # RC2-R3: default OFF until real-model length/order equivalence is verified
    _ENABLED = _os.environ.get("CINFBA_ENCODE_CACHE", "0").strip().lower() not in (
        "0", "false", "no", "off")
    _MAX_ENTRIES = max(1, int(_os.environ.get("CINFBA_ENCODE_CACHE_MAX", "2")))
except Exception:
    pass


def _span(name, **extra):
    if load_audit is not None and load_audit.ENABLED:
        return load_audit.span(name, **extra)

    class _Noop:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False
    return _Noop()


def _hash_tensor(h, t) -> None:
    """把张量的 dtype/shape/精确字节加入哈希 (非连续先整理; 不修改原张量)."""
    if t is None:
        h.update(b"none;")
        return
    if not torch.is_tensor(t):
        h.update(repr(t).encode("utf-8", "replace"))
        return
    tc = t.detach()
    if tc.device.type != "cpu":
        tc = tc.cpu()
    tc = tc.contiguous()
    h.update(f"{tc.dtype}|{tuple(tc.shape)}|".encode("utf-8"))
    try:
        raw = tc.view(torch.uint8).numpy()
        h.update(raw.tobytes())
    except Exception:
        h.update(repr(tc.tolist()).encode("utf-8", "replace"))
    h.update(b";")


def _hash_audio(h, audio) -> None:
    if audio is None:
        h.update(b"noaudio;")
        return
    if isinstance(audio, dict):
        for k in sorted(audio.keys()):
            h.update(k.encode("utf-8"))
            if k == "waveform" or torch.is_tensor(audio[k]):
                _hash_tensor(h, audio[k])
            else:
                h.update(repr(audio[k]).encode("utf-8", "replace"))
    else:
        _hash_tensor(h, audio)


def _make_key(bound) -> str:
    a = bound.arguments
    h = hashlib.blake2b(digest_size=20)
    h.update(b"h3-ref-encode-v1;")
    for name in ("clip", "vae", "audio_vae"):
        obj = a.get(name)
        h.update(f"{name}:{id(obj) if obj is not None else 0};".encode())
    h.update(f"prompt:{a.get('prompt')!r};".encode("utf-8", "surrogatepass"))
    h.update(f"w:{a.get('width')};h:{a.get('height')};size:{a.get('ref_image_size')};".encode())
    imgs = a.get("ref_images") or {}
    for k in sorted(imgs.keys()):
        img = imgs[k]
        h.update(f"img:{k}:".encode())
        if img is not None:
            # 参考图像仅取第一帧参与编码 (与 nodes_minimax_h3.py 的 img[:1] 一致)
            _hash_tensor(h, img[:1])
    vids = a.get("ref_videos") or {}
    for k in sorted(vids.keys()):
        v = vids[k]
        h.update(f"vid:{k}:".encode())
        if v is not None:
            _hash_tensor(h, v)
    for key in ("ref_video_audios", "ref_audios"):
        ad = a.get(key) or {}
        for k in sorted(ad.keys()):
            h.update(f"{key}:{k}:".encode())
            _hash_audio(h, ad[k])
    return h.hexdigest()


def _clone_cond(obj):
    """递归克隆 conditioning 结构中的张量 (保持 dict/list/tuple 结构)."""
    if torch.is_tensor(obj):
        try:
            return obj.clone()
        except Exception:
            return obj
    if isinstance(obj, dict):
        return {k: _clone_cond(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_cond(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_cond(v) for v in obj)
    return obj


def _cond_tensor_bytes(obj) -> int:
    if torch.is_tensor(obj):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_cond_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_cond_tensor_bytes(v) for v in obj)
    return 0


def _get(key: str):
    with _LOCK:
        item = _CACHE.get(key)
        if item is None:
            return None
        _CACHE.move_to_end(key)
        return item[0]


def _put(key: str, cond) -> None:
    with _LOCK:
        _CACHE.pop(key, None)
        _CACHE[key] = (cond, _cond_tensor_bytes(cond))
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)


def clear_encode_cache() -> int:
    with _LOCK:
        n = len(_CACHE)
        _CACHE.clear()
    return n


def encode_cache_stats() -> dict:
    with _LOCK:
        return {"installed": _INSTALLED, "enabled": _ENABLED, "entries": len(_CACHE),
                "hits": _HITS, "misses": _MISSES, "max_entries": _MAX_ENTRIES,
                "bytes": sum(v[1] for v in _CACHE.values())}


def _wrap_method(obj, name: str, label: str):
    """在对象实例上临时包裹方法以便审计计时; 返回还原函数."""
    if load_audit is None or not load_audit.ENABLED:
        return lambda: None
    try:
        orig = getattr(obj, name)
    except Exception:
        return lambda: None

    def wrapped(*a, **k):
        t0 = time.time()
        try:
            return orig(*a, **k)
        finally:
            load_audit.record(label, t0, time.time())

    try:
        setattr(obj, name, wrapped)
    except Exception:
        return lambda: None

    def restore():
        try:
            delattr(obj, name)
        except Exception:
            try:
                setattr(obj, name, orig)
            except Exception:
                pass
    return restore


def install() -> bool:
    """安装 MiniMaxH3ReferenceToVideo 条件编码缓存 (幂等)."""
    global _INSTALLED
    if _INSTALLED or not _ENABLED:
        return _INSTALLED
    try:
        import inspect
        import comfy_extras.nodes_minimax_h3 as h3nodes
        cls = getattr(h3nodes, "MiniMaxH3ReferenceToVideo", None)
        if cls is None or getattr(cls, "_cinfba_encode_cache", False):
            _INSTALLED = True
            return True
        orig_func = cls.__dict__["execute"].__func__
        sig = inspect.signature(orig_func)

        import functools

        @functools.wraps(orig_func)
        def execute_cached(cls_, *args, **kwargs):
            global _HITS, _MISSES
            try:
                bound = sig.bind(cls_, *args, **kwargs)
                bound.apply_defaults()
                with _span("MiniMaxH3ReferenceToVideo.hash_inputs"):
                    key = _make_key(bound)
            except Exception as exc:  # 键计算失败 -> 直接走原始路径
                bound = None
                key = None
                if load_audit is not None and load_audit.ENABLED:
                    load_audit.mark("encode_cache.key_failed", error=str(exc))
            if key is not None:
                cached = _get(key)
                if cached is not None:
                    _HITS += 1
                    a = bound.arguments
                    # latent 纯零填充, 每次重新生成 (微秒级) 避免下游修改缓存
                    latent = h3nodes._empty_av_latent(
                        a["width"], a["height"], a["length"])
                    cond = _clone_cond(cached)
                    print(f"[cinfba-encode] HIT prompt/refs w={a['width']} h={a['height']} "
                          f"len={a['length']} (key {key[:12]}..., hits={_HITS})", flush=True)
                    return h3nodes.io.NodeOutput(cond, latent)
            # ---- cache miss: 审计拆分 + 原始执行 ----
            restores = []
            a = bound.arguments if bound is not None else {}
            if a:
                clip = a.get("clip")
                vae = a.get("vae")
                audio_vae = a.get("audio_vae")
                if clip is not None:
                    restores.append(_wrap_method(clip, "tokenize", "MiniMaxH3.Reference.tokenize"))
                    restores.append(_wrap_method(clip, "encode_from_tokens_scheduled",
                                                 "MiniMaxH3.Reference.text_encode"))
                    restores.append(_wrap_method(clip, "encode_from_tokens",
                                                 "MiniMaxH3.Reference.text_encode_inner"))
                if vae is not None:
                    restores.append(_wrap_method(vae, "encode", "MiniMaxH3.Reference.vae_encode"))
                if audio_vae is not None:
                    restores.append(_wrap_method(audio_vae, "encode",
                                                 "MiniMaxH3.Reference.audio_vae_encode"))
            t0 = time.time()
            try:
                out = orig_func(cls_, *args, **kwargs)
            finally:
                for r in restores:
                    r()
                if load_audit is not None and load_audit.ENABLED:
                    load_audit.record("MiniMaxH3ReferenceToVideo.execute", t0, time.time(),
                                      cached=False)
            if key is not None:
                _MISSES += 1
                try:
                    res = out.result if hasattr(out, "result") else out
                    if isinstance(res, (tuple, list)) and len(res) > 0:
                        cond_out = res[0]
                    else:
                        cond_out = res
                    if cond_out is not None:
                        _put(key, _clone_cond(cond_out))
                        print(f"[cinfba-encode] MISS cached cond (key {key[:12]}..., "
                              f"entries={len(_CACHE)}, took {time.time()-t0:.1f}s)", flush=True)
                except Exception:
                    pass
            return out

        cls.execute = classmethod(execute_cached)
        cls._cinfba_encode_cache = True
        _INSTALLED = True
        return True
    except Exception as exc:  # pragma: no cover
        if load_audit is not None and load_audit.ENABLED:
            load_audit.mark("encode_cache.install_failed", error=str(exc))
        return False
