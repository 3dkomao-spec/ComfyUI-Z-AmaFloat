# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Scheduling policy for AmaFloat variable-length blocks.

Adapted from ComfyUI-Z-Cinfba_V2.1.0_16GSched_RELEASE_20261225:
  * h3_profiles + capacity tiers (12/16/24/32 GiB) and ram_floor / idle targets
  * prompt-shape auto headroom + capacity-aware VRAM plan
  * unified peak activation-budget L1 schedule (12g/16g/24g)
  * cooperative TE/VAE reclaim before planning and L1 space request
  * one-shot L2 slab-set plan (ACTIVE + PARKED + NEW) with profile coverage caps
  * post-L2 VRAM re-check (shrink only, slab-id set preserved)
  * second-pass detection, pressure-based idle L2 trim, detach / session reuse

AmaFloat differences are isolated here:
  * block blobs are variable-length (``cache.sizes[i]``) instead of a fixed slab;
    all byte budgets consume actual sizes + a small per-block alignment margin.
  * AmaFloat 0.3.0 owns GPU staging + decoded scratch slots, so decode reserve is
    measured from ``cm.staging`` / ``cm.scratch`` instead of cinfba's 617 MB.
  * L3 uses the packed AmaFloat payload file with the original mapping as fallback.
"""
from __future__ import annotations

import gc
import logging
import math
import os
from contextvars import ContextVar
from typing import Any, Optional

import psutil
import torch

from .h3_profiles import (
    PROFILES,
    amafloat_decode_reserve_bytes,
    profile_for,
)
from .tier_allocator import (
    detect_vram_tier,
    plan_capacity_headroom,
)

logger = logging.getLogger("Z-AmaFloat")

GB = 1 << 30
SLAB_EXTRA = 4 << 20  # per-block copy/alignment margin (matches Dev 0.1)
PARK_AVAILABLE_FLOOR = 8 * GB  # below this, parked slabs are released, not reused
PARK_TTL_SEC = 60

try:
    from comfy_execution.utils import current_prompt_id
except ImportError:  # pragma: no cover - CPU replay outside ComfyUI
    current_prompt_id = ContextVar("z_amafloat_prompt", default=None)

try:
    import comfy.model_management as mm
except ImportError:  # pragma: no cover
    mm = None

# ---------------------------------------------------------------------------
# Ports from cinfba nodes.py: auto headroom / prompt shape / auto plan VRAM
# ---------------------------------------------------------------------------

_AUTO_HEADROOM_BASE_GB = 0.8
_AUTO_HEADROOM_16G_BASE_GB = 1.0
_AUTO_HEADROOM_TIER_CONFIG = {
    "12g": {"base": 0.8, "cap": 5.0},
    "16g": {"base": 1.0, "cap": 12.0, "short_base": 0.5, "short_until_teff": 10.0},
    "24g": {"base": 1.0, "cap": 12.0},
}
_AUTO_HEADROOM_PER_EFFECTIVE_SECOND_GB = 0.56
_AUTO_HEADROOM_MIN_GB = 4.0
_AUTO_HEADROOM_MAX_GB = 12.0
_AUTO_HEADROOM_BASELINE_MEGAPIXELS = 0.9
_AUTO_HEADROOM_LOGGED: set = set()
_AUTO_PLAN_LOGGED: set = set()

# Prompt shape provider can be overridden by CPU replay tests.
_prompt_shape_provider = None


def _hardware_vram_bytes(dev):
    """Only the sole visible CUDA card can unambiguously use startup capacity."""
    try:
        if getattr(dev, "type", None) == "cuda" and getattr(dev, "index", -1) in (0, None) \
                and torch.cuda.device_count() == 1 and mm is not None:
            if mm.get_torch_device().type != "cuda":
                return torch.cuda.get_device_properties(dev).total_memory
            total = int(mm.total_vram * (1 << 20))
            if total > 0:
                return total
    except (ImportError, AttributeError, ValueError, TypeError, RuntimeError, OverflowError, AssertionError):
        pass
    return torch.cuda.get_device_properties(dev).total_memory


def _auto_headroom_from_shape(duration_s: float, megapixels: float = 0.9,
                              is_16g: bool = False, tier: Optional[str] = None) -> float:
    try:
        duration = float(duration_s)
        mp = float(megapixels)
    except (TypeError, ValueError):
        return _AUTO_HEADROOM_MIN_GB
    if duration <= 0:
        return _AUTO_HEADROOM_MIN_GB
    if mp <= 0:
        mp = _AUTO_HEADROOM_BASELINE_MEGAPIXELS
    t_eff = duration * (mp / _AUTO_HEADROOM_BASELINE_MEGAPIXELS)
    cfg = _AUTO_HEADROOM_TIER_CONFIG.get(tier) if tier else (
        {"base": _AUTO_HEADROOM_16G_BASE_GB, "cap": _AUTO_HEADROOM_MAX_GB} if is_16g else None)
    base = cfg["base"] if cfg else _AUTO_HEADROOM_BASE_GB
    if cfg and "short_base" in cfg and t_eff <= float(cfg.get("short_until_teff", 0)):
        base = float(cfg["short_base"])
    cap = cfg["cap"] if cfg else _AUTO_HEADROOM_MAX_GB
    raw = base + _AUTO_HEADROOM_PER_EFFECTIVE_SECOND_GB * t_eff
    rounded = math.floor(raw * 2.0 + 0.5) / 2.0
    return max(_AUTO_HEADROOM_MIN_GB, min(cap, rounded))


def _extract_prompt_shape(prompt: Any) -> tuple[Optional[float], Optional[float]]:
    if not isinstance(prompt, dict):
        return None, None
    duration: Optional[float] = None
    widget_mp: Optional[float] = None
    native = []
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type", "") or "")
        meta = node.get("_meta") or {}
        title = str(meta.get("title", "") or "") if isinstance(meta, dict) else ""
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            continue
        low_title, low_type = title.lower(), ctype.lower()
        if ctype in ("MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo", "EmptyMiniMaxH3LatentAV"):
            native.append(inputs)
        if duration is None and "value" in inputs and ("duration" in low_title or "duration" in low_type):
            try:
                v = float(inputs["value"])
            except (TypeError, ValueError):
                v = None
            if v is not None and v > 0:
                duration = v
        if widget_mp is None and "megapixels" in inputs:
            try:
                m = float(inputs["megapixels"])
            except (TypeError, ValueError):
                m = None
            if m is not None and m > 0:
                widget_mp = m
    # Native H3 uses the next 17k+5 frame grid at 24 fps. Avoid guessing
    # which latent is active in graphs with several independent sources.
    native_mp: Optional[float] = None
    if len(native) == 1:
        def dim(key):
            value = native[0].get(key)
            if isinstance(value, list) and len(value) == 2 and value[1] == 0:
                ref = prompt.get(str(value[0]))
                args = ref.get("inputs") if isinstance(ref, dict) else None
                value = args.get("value") if isinstance(args, dict) else None
            return value if type(value) is int and 0 < value <= 65536 else None
        w, h, frames = map(dim, ("width", "height", "length"))
        if w and h:
            native_mp = w * h / 1e6
        if w and h and frames and duration is None:
            duration = (frames + (5 - frames) % 17) / 24
    if duration is None:
        return None, None
    # 独立挂在工作流里的 ResolutionSelector 仍保留自己的默认值（如 0.9 MP），
    # H3 节点实际尺寸来自 width/height 时以原生尺寸为准，避免低估激活与余量。
    megapixels = native_mp if native_mp is not None else widget_mp
    return duration, (megapixels if megapixels is not None else _AUTO_HEADROOM_BASELINE_MEGAPIXELS)


def _comfy_prompt_shape() -> tuple[Optional[float], Optional[float]]:
    try:
        from server import PromptServer
        pq = getattr(getattr(PromptServer, "instance", None), "prompt_queue", None)
        if pq is None:
            return None, None
        running, _queued = pq.get_current_queue_volatile()
    except Exception:
        return None, None
    if not running:
        return None, None
    want_id = None
    try:
        from comfy_execution.utils import get_executing_context
        want_id = getattr(get_executing_context(), "prompt_id", None)
    except Exception:
        pass
    candidates = []
    for item in running:
        try:
            if isinstance(item, (list, tuple)) and len(item) > 2 and isinstance(item[2], dict):
                candidates.append((item[1], item[2]))
        except Exception:
            continue
    if want_id is not None:
        matched = [c for c in candidates if c[0] == want_id]
        if matched:
            candidates = matched
    for _pid, prompt in candidates:
        duration, megapixels = _extract_prompt_shape(prompt)
        if duration is not None:
            return duration, megapixels
    return None, None


def _current_prompt_shape() -> tuple[Optional[float], Optional[float]]:
    if _prompt_shape_provider is not None:
        return _prompt_shape_provider()
    return _comfy_prompt_shape()


def _resolve_cinfba_auto_headroom_gb(log_tag: str,
                                     is_16g: bool = False, tier: Optional[str] = None) -> float:
    duration, megapixels = _current_prompt_shape()
    if duration is None:
        key = ("fallback", log_tag)
        if key not in _AUTO_HEADROOM_LOGGED:
            _AUTO_HEADROOM_LOGGED.add(key)
            logger.info("[Z-AmaFloat][auto-headroom] no Duration node in active prompt; static floor")
        return 0.0
    auto_gb = _auto_headroom_from_shape(duration, megapixels, is_16g=is_16g, tier=tier)
    t_eff = duration * (megapixels / _AUTO_HEADROOM_BASELINE_MEGAPIXELS)
    key = ("auto", round(duration, 2), round(megapixels, 2), auto_gb)
    if key not in _AUTO_HEADROOM_LOGGED:
        _AUTO_HEADROOM_LOGGED.add(key)
        logger.info("[Z-AmaFloat][auto-headroom] duration=%.2fs megapixels=%.2f (t_eff=%.2fs) base=%.1f GiB before stage adjustment",
                    duration, megapixels, t_eff, auto_gb)
    return auto_gb


def _auto_plan_vram(patcher: Any, dm_name_l: str, shape_estimate_gb: float,
                    log_tag: str, *, capacity_auto: bool = False,
                    unload_confirmed: bool = False, bounded_cooperative: bool = False) -> float:
    dev = getattr(patcher, "load_device", None)
    is_video = any(h in dm_name_l for h in ("minimax", "wan", "ltx", "hunyuanvideo", "cogvideo", "cosmos"))
    floor_gb = 8.0 if is_video else 4.0
    manual_gb = max(0.0, float(shape_estimate_gb or 0))
    eff_floor_gb = min(floor_gb, manual_gb) if manual_gb > 0 else floor_gb

    usable_b = 0
    try:
        usable_b = int(patcher.get_free_memory(dev))
    except Exception:
        pass

    other_live_b = 0
    try:
        my_model = getattr(patcher, "model", None)
        for lm in list(getattr(mm, "current_loaded_models", [])):
            try:
                if getattr(lm, "device", None) != dev:
                    continue
                other = lm.model
                if other is my_model or other.is_clone(my_model):
                    continue
                other_live_b += int(other.loaded_size())
            except Exception:
                continue
    except Exception:
        pass

    reclaimable_b = 0
    try:
        import comfy_aimdo.model_vbar as _vbar
        idx = getattr(dev, "index", None) if dev is not None else None
        if idx is not None:
            reclaimable_b = int(_vbar.vbars_analyze(idx))
    except Exception:
        pass
    non_reclaimable_b = max(0, other_live_b - reclaimable_b)
    legacy_gb = max(eff_floor_gb, manual_gb, non_reclaimable_b / GB)

    if capacity_auto:
        total_gb = 0.0
        try:
            if dev is not None and getattr(dev, "type", "cuda") == "cuda":
                total_gb = _hardware_vram_bytes(dev) / GB
        except Exception:
            pass
        cp = plan_capacity_headroom(
            total_vram_gb=total_gb, activation_floor_gb=eff_floor_gb,
            manual_gb=manual_gb, other_live_gb=other_live_b / GB,
            reclaimable_gb=reclaimable_b / GB, capacity_auto=True,
            unload_confirmed=unload_confirmed,
            bounded_cooperative=bounded_cooperative,
        )
        headroom_gb = cp.headroom_gb
        if log_tag not in _AUTO_PLAN_LOGGED:
            _AUTO_PLAN_LOGGED.add(log_tag)
            logger.info("[Z-AmaFloat] auto_config: %s", cp.describe())
    else:
        headroom_gb = legacy_gb
    return headroom_gb


# ---------------------------------------------------------------------------
# Ports from cinfba tiered_nodes.py: activation budget, VRAM accounting, reclaim
# ---------------------------------------------------------------------------

_R4_ACT_PTS_16G = ((5.17, 4.55), (8.0, 5.17), (10.0, 6.66),
                   (13.0, 7.20), (14.0, 7.65), (15.0, 7.85))
_R4_ACT_BUDGET_CFG = {
    "12g": {"act_scale": 1.15, "max_step": 8,
            "second_pass_extra_gib": 1.73},
    "16g": {"act_scale": 1.00, "max_step": 8,
            "second_pass_extra_gib": 1.50},
    "24g": {"act_scale": 1.00, "max_step": 8,
            "second_pass_extra_gib": 1.50},
}


def _r4_activation_gib(t_eff: float, act_scale: float = 1.0) -> float:
    pts = _R4_ACT_PTS_16G
    if t_eff <= pts[0][0]:
        act = pts[0][1]
    elif t_eff >= pts[-1][0]:
        act = pts[-1][1] + 0.90 * (t_eff - pts[-1][0])
    else:
        act = pts[0][1]
        for a, b in zip(pts, pts[1:]):
            if a[0] <= t_eff <= b[0]:
                act = a[1] + (b[1] - a[1]) * (t_eff - a[0]) / (b[0] - a[0])
                break
    return act * float(act_scale)


def _resolve_system_ram_mode(mode):
    if mode != "auto":
        return "32 GB RAM" if mode == "32 GB RAM" else "standard"
    try:
        mib = float(mm.total_ram)
    except (AttributeError, TypeError, ValueError, OverflowError):
        try:
            mib = psutil.virtual_memory().total / (1 << 20)
        except Exception:
            return "standard"
    return "32 GB RAM" if 28 * 1024 <= mib <= 33 * 1024 else "standard"


def _usable_vram_bytes(patcher, dev, cache=None, phase=None):
    """Count allocator cache once, then deduct AmaFloat's decode/staging reserve."""
    try:
        raw, total = torch.cuda.mem_get_info(dev)
        free = max(0, int(raw))
    except (RuntimeError, ValueError, AssertionError):
        return 0
    try:
        free += max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
    except (RuntimeError, ValueError, AssertionError):
        pass
    try:
        budget = max(0, int(patcher.get_free_memory(dev)))
    except Exception:
        budget = None
    usable = free if budget is None else min(free, budget)
    reserve_dec = unallocated_decode(getattr(cache, "cm", None) if cache else None)
    usable = max(0, usable - reserve_dec)
    if phase:
        nvml = "n/a"
        try:
            nvml = f"{torch.cuda.device_memory_used(dev) / GB:.2f}"
        except Exception:
            pass
        logger.info("[Z-AmaFloat][VRAM] %s total=%.2f cuda_free=%.2f patcher=%s usable=%.2f "
                    "(decode/staging reserve %.2f) nvml_used=%s",
                    phase, total / GB, raw / GB,
                    "unknown" if budget is None else f"{budget / GB:.2f}",
                    usable / GB, reserve_dec / GB, nvml)
    return usable


def _settle_vram(patcher, dev, log_stats):
    if getattr(dev, "type", None) != "cuda":
        return
    if log_stats:
        _usable_vram_bytes(patcher, dev, phase="after_handoff")
    gc.collect()
    with torch.cuda.device(dev):
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    if log_stats:
        _usable_vram_bytes(patcher, dev, phase="after_trim")


def _eligible_model(inner, dev, te, vae, owner=None):
    pins = getattr(inner, "dynamic_pins", {}).get(dev, {})
    name = type(inner).__name__.rstrip("_")
    current = getattr(inner, "current_patcher", None)
    vae_owner = vae and name.endswith("VAE") and current is owner
    if ((current is not None and not vae_owner)
            or pins.get("prompt_refs", 0) > 1 or pins.get("writable", False)):
        return False
    return ((te and name.endswith(("TEModel", "TextEncoder", "CLIPModel", "ClipModel")))
            or (vae and name.endswith("VAE")))


def _reclaim_before_sampling(patcher, source, dev, te, vae, log_stats):
    if not (te or vae) or getattr(dev, "type", None) != "cuda" or mm is None:
        return
    seen = {id(getattr(patcher, "model", None)), id(getattr(source, "model", None))}
    for loaded in list(getattr(mm, "current_loaded_models", ())):
        name = "unknown"
        try:
            other = loaded.model
            inner = getattr(other, "model", None)
            if inner is None or id(inner) in seen or not _eligible_model(inner, dev, te, vae, other):
                continue
            if loaded.device != dev or other.load_device != dev or not other.is_dynamic():
                continue
            name = type(inner).__name__
            seen.add(id(inner))
            release_ram = getattr(other, "partially_unload_ram", None)
            if not callable(release_ram) or not callable(getattr(other, "loaded_ram_size", None)):
                continue
            vram = int(other.loaded_size())
            host = int(other.loaded_ram_size())
            if host > 0 and getattr(inner, "current_patcher", None) is other:
                torch.cuda.synchronize(dev)
            if vram > 0:
                other.partially_unload(other.offload_device, vram)
            if host > 0:
                release_ram(host)
            if log_stats and (host or vram):
                logger.info("[Z-AmaFloat] %s reclaim GiB: VRAM %.2f -> %.2f, host %.2f -> %.2f",
                            name, vram / GB, other.loaded_size() / GB,
                            host / GB, other.loaded_ram_size() / GB)
        except Exception as exc:
            logger.warning("[Z-AmaFloat] %s reclaim incomplete (%s). Rechecking budgets.", name, exc)


def _request_l1_space(patcher, source, dev, cache, free, reserve, limit, te, vae, ring_bytes):
    """Ask dynamic ComfyUI patchers for the gap to a whole-block target."""
    if getattr(dev, "type", None) != "cuda" or not (te or vae) or mm is None:
        return free
    sizes = cache.sizes
    try:
        base = reserve + ring_bytes
        maximum = min(len(sizes), limit) if limit > 0 else len(sizes)
        if free <= 0 or free >= base + _bytes_variable(sizes, maximum):
            return free
        budget = int(patcher.get_free_memory(dev))
        if budget <= free:
            return free
        candidates, seen = [], {id(patcher.model), id(source.model)}
        for loaded in list(mm.current_loaded_models):
            if loaded.device != dev:
                continue
            other = loaded.model
            inner = getattr(other, "model", None)
            if inner is None or id(inner) in seen:
                continue
            if not _eligible_model(inner, dev, te, vae, other):
                continue
            if not other.is_dynamic() or other.load_device != dev:
                continue
            size = int(other.loaded_size())
            if size > 0:
                seen.add(id(inner))
                candidates.append((other, size))
        eligible = sum(size for _, size in candidates)
        available = min(budget, free + eligible)
        count = _fit_variable(sizes, available - base, maximum)
        target = _bytes_variable(sizes, count)
        if not target or base + target <= free:
            return free
        before = free
        for other, size in candidates:
            if free >= base + target or free <= 0:
                break
            other.partially_unload(other.offload_device, min(size, base + target - free))
            free = _usable_vram_bytes(patcher, dev, cache)
        logger.info("[Z-AmaFloat] L1 request: torch available %.2f -> %.2f GiB",
                    before / GB, free / GB)
        return free
    except Exception as exc:
        logger.warning("[Z-AmaFloat] Cooperative reclaim stopped (%s), rechecking available VRAM.", exc)
        return _usable_vram_bytes(patcher, dev, cache)


# ---------------------------------------------------------------------------
# Variable-length block budget helpers (Cinfba semantics on real byte sizes)
# ---------------------------------------------------------------------------

def _cost(sizes, i):
    return int(sizes[i]) + SLAB_EXTRA


def _fit_variable(sizes, budget_bytes, max_blocks=None):
    """Number of leading blocks whose cumulative cost fits budget_bytes."""
    used, count = 0, 0
    limit = len(sizes) if max_blocks is None else min(len(sizes), max(0, int(max_blocks)))
    for i in range(limit):
        c = _cost(sizes, i)
        if used + c > budget_bytes:
            break
        used += c
        count += 1
    return count


def _bytes_variable(sizes, count):
    return sum(_cost(sizes, i) for i in range(min(count, len(sizes))))


def _resolve_profile(dev, h3_auto):
    if not h3_auto or getattr(dev, "type", None) != "cuda" or len(PROFILES) == 0:
        return None
    try:
        return profile_for(_hardware_vram_bytes(dev))
    except Exception:
        return None


def _h3_coverage_enabled(dev, l2_cap):
    """Only default and automatic L2 settings opt into the 32 GiB policy."""
    if l2_cap not in (0, 26) or getattr(dev, "type", None) != "cuda":
        return False
    try:
        return 31 <= _hardware_vram_bytes(dev) / GB <= 33
    except Exception:
        return False


def _resolve_l2_cap(dev, profile, l2_slabs_max, h3_auto, vram_tier):
    """Cinfba coverage / initial_cap / 16G cap rules, returning (initial_cap, final_cap)."""
    cap = max(0, int(l2_slabs_max))
    coverage = (cap in (0, 26) if profile else h3_auto and _h3_coverage_enabled(dev, cap))
    initial = (profile.initial_cap if profile else 26) if coverage else cap
    if vram_tier == "16g" and initial > 20:
        initial = 20
    final = (profile.max_l2 if profile is not None else 28) if coverage else (cap or 0)
    return initial, final


def _l2_plan_variable(sizes, resident_ids, active_ids, parked_ids,
                      available_bytes, ram_floor_bytes, l2_cap):
    """Plan L2 ownership and new allocations by compressed block size.

    ACTIVE and PARKED slabs carry zero physical allocation cost (ownership
    transfer); only NEW slabs consume ``available_bytes - ram_floor_bytes``
    using real block sizes. ``available_bytes`` already excludes ACTIVE/PARKED
    pinned memory, so charging them here would double-count and reject reuse.
    """
    streamed = sorted(set(range(len(sizes))) - set(int(i) for i in resident_ids))
    active = sorted(set(int(i) for i in active_ids) & set(streamed))
    parked = sorted((set(int(i) for i in parked_ids) & set(streamed)) - set(active))
    budget = max(0, int(available_bytes) - max(0, int(ram_floor_bytes)))
    cap = len(streamed) if not l2_cap or int(l2_cap) <= 0 else min(int(l2_cap), len(streamed))

    reusable = set(active) | set(parked)
    new_slots, used = 0, 0
    for i in streamed:
        if i in reusable:
            continue
        c = _cost(sizes, i)
        if used + c > budget:
            continue
        used += c
        new_slots += 1
    capacity = len(active) + len(parked) + new_slots
    target = min(capacity, cap)

    kept_active = active[:target]
    need = target - len(kept_active)
    kept_parked = parked[:max(0, need)]
    need -= len(kept_parked)
    taken = set(kept_active) | set(kept_parked)
    fresh, fresh_used = [], 0
    if need > 0:
        for i in streamed:
            if i in taken:
                continue
            c = _cost(sizes, i)
            if fresh_used + c > budget:
                continue
            fresh.append(i)
            fresh_used += c
            if len(fresh) >= need:
                break
    return {
        "indices": sorted(taken | set(fresh)),
        "active_ids": kept_active,
        "eligible_parked_ids": kept_parked,
        "new_ids": fresh,
        "available_bytes": int(available_bytes),
        "ram_floor_bytes": int(ram_floor_bytes),
        "new_budget_bytes": budget,
        "new_slots": new_slots,
        "capacity": capacity,
        "limited_by": ("cap" if capacity >= cap else
                       ("streamed" if len(streamed) <= capacity else "budget")),
    }


# ---------------------------------------------------------------------------
# Second pass / idle trim / detach recycling
# ---------------------------------------------------------------------------

def _second_pass(prompt, state):
    prev, count = state.get("_pass", (None, 0))
    count = count + 1 if prompt and prev == prompt else 1
    state["_pass"] = (prompt, count)
    return count == 2


def _resolve_system_ram_mode_safe(mode):
    return _resolve_system_ram_mode(mode)


def _idle_target_gib():
    """Shared idle RAM target for L2 trimming and session parking."""
    try:
        value = float(os.environ.get("L3_DECODE_MIN_FREE_GB", "12"))
    except ValueError:
        return 12.0
    return value if math.isfinite(value) and value >= 0 else 12.0


def session_pool_limit(resident, available, floor):
    """Existing slabs are already charged to physical memory. Release only the deficit."""
    if available < PARK_AVAILABLE_FLOOR:
        return 0
    limit = max(0, resident - max(0, floor - available))
    cap = os.getenv("L3_SESSION_POOL_GB", "").strip()
    if cap:
        try:
            limit = min(limit, max(0, int(float(cap) * GB)))
        except (ValueError, OverflowError):
            logger.warning("[Z-AmaFloat] invalid L3_SESSION_POOL_GB=%r, using dynamic limit", cap)
    return limit


def _trim_idle_l2(cache, available):
    """Release idle L2 blocks only to recover the configured RAM floor."""
    target_gib = _idle_target_gib()
    floor_bytes = int(round(target_gib * GB))
    if available <= 0:
        return 0
    deficit = floor_bytes - int(available)
    if deficit <= 0:
        logger.info("[Z-AmaFloat] decode headroom OK: available %.2f GiB >= %.1f GiB floor, keep L2 %d",
                    available / GB, target_gib, len(cache.ram))
        return 0
    keys = sorted(cache.ram)
    drop = 0
    for i in keys:
        if deficit <= 0:
            break
        deficit -= _cost(cache.sizes, i)
        drop += 1
    if not drop:
        return 0
    cache._free_ram(keys[:drop])
    gc.collect()
    logger.info("[Z-AmaFloat] after sampling (memory pressure): available %.2f GiB < %.1f GiB floor, "
                "idle L2 %d -> %d (released %d slabs for decode)",
                available / GB, target_gib, len(keys), len(cache.ram), drop)
    return drop


def _free_l2_on_detach(cache):
    """Honor L3_KEEP_L2_ON_CLEANUP / L3_SESSION_REUSE on model detach.

    Cinfba parks L2 slabs into a session pool on detach and only releases its
    L3 streaming pool buffers. The caller clears the disk ring separately,
    so ``cache.parked`` *is* the session pool and must survive detach when
    L3_SESSION_REUSE is enabled.
    """
    if os.environ.get("L3_KEEP_L2_ON_CLEANUP", "0").strip().lower() in ("1", "true", "yes"):
        return 0
    released = len(cache.ram)
    if os.environ.get("L3_SESSION_REUSE", "1").strip().lower() not in ("0", "false", "no", "off"):
        if released:
            cache.restore(park=True)
        return released
    cache.restore(park=False)
    cache.take(None, force=True)
    return released

def final_floor(measure, release, resident, sizes, reserve):
    """Shrink only. Recheck physical free bytes after each batch of releases."""
    free = measure()
    pending = sorted(resident, reverse=True)
    victims = []
    while free < reserve and pending:
        batch = []
        recovered = 0
        while pending and free + recovered < reserve:
            i = pending.pop(0)
            batch.append(i)
            recovered += sizes[i]
        release(batch)
        victims.extend(batch)
        free = measure()
    if free < reserve:
        raise RuntimeError(f"Z-AmaFloat: sampling stopped, usable VRAM {free/GB:.2f} GiB below floor {reserve/GB:.2f} GiB")
    return victims, free


def peak_reserve(estimated, target):
    """One shared margin for system, preview and transients."""
    return estimated + target


def unallocated_decode(cm):
    if cm is not None and getattr(cm,"staging",None) and getattr(cm,"scratch",None):
        return 0
    return amafloat_decode_reserve_bytes(cm)
