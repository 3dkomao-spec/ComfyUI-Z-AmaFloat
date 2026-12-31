# SPDX-License-Identifier: Apache-2.0
"""Host-only L2 admission for automatic H3 caches. Provisional until measured."""
import logging
import math
from . import scheduler as sch

G = 1 << 30
log = logging.getLogger("Z-AmaFloat")


def native_shape(cache):
    try:
        from server import PromptServer
        running, _ = PromptServer.instance.prompt_queue.get_current_queue_volatile()
        prompts = [row[2] for row in running if len(row) > 2
                   and (not cache.prompt or str(row[1]) == str(cache.prompt))]
        if len(prompts) != 1:
            return None
        seconds, mp = sch._extract_prompt_shape(prompts[0], l2_native=True)
    except (ImportError, AttributeError, ValueError, TypeError, IndexError, KeyError):
        return None
    if not mp or round(mp * 1e6) in (1344*768, 1920*1088):
        return None
    manual = getattr(cache, "duration_seconds", 0)
    if manual and manual > 0:
        seconds = manual
    if not seconds or not math.isfinite(seconds) or seconds <= 0:
        return None
    return seconds, mp


def admission(cache, parked, available, original, seconds, mp):
    # 13s reference workspace includes streaming. Use max, never sum the
    # full ring and that estimate. Keep the original admission as a lower bound.
    area = mp / 1.032192
    frames = math.ceil(seconds * 24 - 1e-6)
    frames += (5 - frames) % 17
    workload = frames / 328
    # Lower VRAM tiers can leave more blocks on the host. Use the 16G
    # large-area curve there and the 32G linear curve on 24G/32G.
    space = area ** 2 if cache.vram_tier in ("12g", "16g") and area > 1 else area
    workspace = (4.5 if cache.pass_count == 1 else 7.5) * space * workload
    slab = max(cache.sizes)
    margin = math.ceil(slab * max(1., workload))
    floor = max(original, math.ceil((6.5 + workspace) * G)) + margin
    missing = set(range(len(cache.sizes))) - cache.gpu.keys() - cache.ram.keys() - parked.keys()
    cost = sum(sch._cost(cache.sizes, i) for i in missing)
    # If all blocks fit there is no disk ring to allocate. Otherwise reserve
    # at least the actual configured number of slots above the host target.
    ring_floor = 8*G
    if cache.vram_tier in ("12g", "24g"):
        from .profiles768 import TABLE, second_ram
        # Keep each tier's calibrated host minimum. For a streaming pass
        # leave room for all ring slots, even if the old plan used fewer.
        host_min = TABLE[cache.vram_tier][2][cache.pass_count-1]
        floor = max(floor, math.ceil(host_min * G))
        if cache.pass_count == 2:
            ring_floor = max(original, second_ram(cache.vram_tier))
        else:
            ring_floor = max(original, ring_floor)
    elif cache.disk and cache.pass_count == 2:
        from . import profile16, profile32
        policy = profile16 if cache.vram_tier == "16g" else profile32
        # Apply the anchor's fully-covered vs streaming rule after accounting
        # for the extra shape reserve. The measured workspace includes the ring.
        _, base = policy.second_pass_ram(available, cost, slab, cache.n_buffers)
        extra = max(0, floor - base - slab * cache.n_buffers)
        required, ring_floor = policy.second_pass_ram(
            available - extra, cost, slab, cache.n_buffers)
        floor = max(floor, required + extra)
    elif cache.disk and cache.vram_tier == "32g":
        from . import profile32
        floor = max(floor, profile32.hd_admission(
            available, cost, int(profile32.FIRST_RAM*G)))
    if cache.disk and available < floor + cost:
        floor = max(floor, ring_floor + slab * cache.n_buffers + margin)
    log.info("[L2-shape] tier=%s pass=%d seconds=%.3f mp=%.6f available=%.3f "
             "old_floor=%.3f floor=%.3f new_budget=%.3f GiB",
             cache.vram_tier, cache.pass_count, seconds, mp, available/G,
             original/G, floor/G, max(0, available-floor)/G)
    return floor, ring_floor
