# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Opt-in boundary snapshots. No tensor references survive the call."""
import json
import logging
import os

import torch

log = logging.getLogger("Z-AmaFloat")


def compare_l2(cache, scheduler, sizes, parked, available, current_floor, cap):
    """Project L2 from the same pre-trim snapshot. Do not release or allocate slabs."""
    try:
        gib = 1 << 30
        resident, active, held = set(cache.gpu), set(cache.ram), set(parked)
        streamed = set(range(len(sizes))) - resident
        ring = max(sizes) * cache.n_buffers
        def plan(floor):
            return scheduler._l2_plan_variable(
                sizes, resident_ids=resident, active_ids=active, parked_ids=held,
                available_bytes=available, ram_floor_bytes=floor, l2_cap=cap)

        for target in (None, 6, 7, 8):
            floor, ring_bytes = current_floor, ring
            if target is not None:
                floor = target * gib + (768 << 20)
                if set(plan(floor)["indices"]) == streamed:
                    ring_bytes = 0
                floor += ring_bytes
            row = dict(target_gib=target, available=available, floor=floor,
                       ring=ring_bytes, parked_before=len(held), pass_count=cache.pass_count,
                       cache_id=id(cache), status="estimate")
            if available < scheduler.PARK_AVAILABLE_FLOOR:
                row["status"] = "parking_guard"
            elif available < floor:
                row["status"] = "needs_reclaim"
                row["deficit"] = floor - available
            else:
                result = plan(floor)
                cost = sum(scheduler._cost(sizes, i) for i in result["new_ids"])
                row.update(reused=len(result["eligible_parked_ids"]),
                           new=len(result["new_ids"]), l2=len(result["indices"]),
                           l3=len(streamed - set(result["indices"])),
                           remaining=available - cost - ring_bytes)
            log.info("[Z-AmaFloat][L2-SHADOW] %s", json.dumps(row, sort_keys=True))
    except Exception as exc:
        log.warning("[Z-AmaFloat][L2-SHADOW] unavailable: %s", exc)


def snapshot(cache, phase):
    if os.getenv("TEST_ZAMAF_VRAM_AUDIT") != "1":
        return
    try:
        cm = cache.cm
        dev = cm.device
        if dev.type != "cuda" or not torch.cuda.is_initialized():
            return
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        row = dict(phase=phase, pass_count=cache.pass_count, device=index,
                   on_gpu=cm.on_gpu, cache_id=id(cache), l1_blocks=len(cache.gpu),
                   adopted_blocks=sum(cache._adopted.get(i) == buf.data_ptr()
                                      for i, buf in cache.gpu.items())
                   if phase == "sampling_ready" else None)
        for name, read in (("allocated", torch.cuda.memory_allocated),
                           ("reserved", torch.cuda.memory_reserved),
                           ("board_used", getattr(torch.cuda, "device_memory_used", None))):
            try:
                row[name] = int(read(index))
            except Exception:
                row[name] = None

        # First owner wins. In particular, entry blobs may alias a whole L1 block.
        seen = set()
        def account(name, tensors):
            if tensors is None:
                row[name] = None
                return
            size = 0
            for t in tensors:
                if t is None or not t.is_cuda or t.device.index != index:
                    continue
                store = t.untyped_storage()
                ptr = store.data_ptr()
                if ptr and ptr not in seen:
                    seen.add(ptr)
                    size += store.nbytes()
            row[name] = size

        for name in ("staging", "scratch"):
            slots = getattr(cm, name, None)
            row[name + "_slots"] = len(slots) if slots is not None else None
            account(name, slots)
        account("l1", cache.gpu.values())
        account("partial", cache._partial.values())
        if cache.guard.acquire(blocking=False):
            try:
                held = cache._held
                row["parked_blocks"] = len(held[1]) if held else 0
                account("parked_l1", held[1].values() if held else ())
            finally:
                cache.guard.release()
        else:
            row["parked_blocks"] = None
            row["parked_l1"] = None
        for name in ("dense", "blob", "exc_idx", "exc_val"):
            entries = getattr(cm, "entries", None)
            if entries is None or any(not hasattr(e, name) for e in entries):
                row[name] = None
            else:
                account(name, (getattr(e, name) for e in entries))
        row["tracked_bytes"] = sum(row[k] or 0 for k in (
            "staging", "scratch", "l1", "partial", "parked_l1",
            "dense", "blob", "exc_idx", "exc_val"))
        log.info("[Z-AmaFloat][VRAM-AUDIT] %s", json.dumps(row, sort_keys=True))
    except Exception as exc:
        log.warning("[Z-AmaFloat][VRAM-AUDIT] %s unavailable: %s", phase, exc)
