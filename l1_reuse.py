# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Short-lived compressed L1 slabs for two passes of one H3 prompt."""
import logging
import os
import threading
import torch

G = 1 << 30
log = logging.getLogger("Z-AmaFloat")


def select_prefix(gpu, free, reserve, limit=0):
    if limit < 0:
        return {}
    budget = free + sum(b.numel() for b in gpu.values()) - reserve
    keep = {}
    for i in sorted(gpu):
        if (limit and len(keep) >= limit) or i != len(keep) or gpu[i].numel() > budget:
            break
        keep[i] = gpu[i]
        budget -= gpu[i].numel()
    return keep


def split_graph(graph, node_id):
    # Only retain memory for the verified two-stage H3 path.
    for node in graph.values():
        if node.get("class_type") != "SelfLiftSplitTransitionH3":
            continue
        todo = [(node, False)]
        seen = set()
        while todo:
            cur, low = todo.pop()
            low = low or cur.get("class_type") == "SelfLiftSplitLowH3"
            for link in cur.get("inputs", {}).values():
                if not isinstance(link, (tuple, list)) or len(link) != 2:
                    continue
                key = str(link[0])
                if low and key == str(node_id):
                    return True
                if key in graph and (key, low) not in seen:
                    seen.add((key, low))
                    todo.append((graph[key], low))
    return False


def eligible(c):
    if (c.l1_reuse_blocks < 0 or not c.dynamic or not c.disk or not c.prompt
            or c.pass_count != 1 or not c.gpu or not c.free_vram_after_sampling
            or c.cm.device.type != "cuda"
            or os.getenv("L3_SESSION_REUSE","1").strip().lower() in ("0","false","no","off")):
        return False
    return active_split(c)


def active_split(c, reduced=False):
    try:
        from server import PromptServer
        running, _ = PromptServer.instance.prompt_queue.get_current_queue_volatile()
        for item in running:
            if str(item[1]) != str(c.prompt) or not split_graph(item[2], c.node_id):
                continue
            if not reduced:
                return True
            scales = [float(n["inputs"]["lowres_scale"]) for n in item[2].values()
                      if n.get("class_type") == "SelfLiftSplitLowH3"]
            return bool(scales) and all(0 < scale <= 0.75 for scale in scales)
        return False
    except Exception:
        log.debug("No active split graph", exc_info=True)
        return False


def signature(c):
    return (c.prompt, id(c.cm), id(c.disk), str(c.cm.device),
            tuple((id(e), b.data_ptr(), b.numel()) for group in c.blocks for e,b in group))


def discard_locked(c):
    if c._held:
        c._held[2].cancel()
        c._held = None


def expire(c, token):
    with c.guard:
        if c._held and c._held[3] is token:
            discard_locked(c)
            log.info("[Z-AmaFloat] L1 reuse expired")


def park(c):
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(c.cm.device)
    reserve = round((2.5 + c.peak_free_vram_gb) * G)
    held = select_prefix(c.gpu, free, reserve, c.l1_reuse_blocks)
    if held:
        token = object()
        timer = threading.Timer(30, expire, (c, token))
        timer.daemon = True
        with c.guard:
            discard_locked(c)
            c._held = (signature(c), held, timer, token)
            timer.start()
    log.info("[Z-AmaFloat] L1 keep=%d/%d limit=%d held=%.3f GiB free=%.3f GiB reserve=%.3f GiB",
             len(held), len(c.gpu), c.l1_reuse_blocks, sum(x.numel() for x in held.values())/G,
             free/G, reserve/G)
    return reserve


def recheck(c, reserve):
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info(c.cm.device)[0]
    with c.guard:
        if c._held and free < reserve:
            pool = c._held[1]
            keep = select_prefix(pool, free, reserve)
            pool.clear()
            pool.update(keep)
            log.info("[Z-AmaFloat] L1 pressure, kept %d",len(pool))
            if not pool:
                discard_locked(c)


def adopt(c):
    with c.guard:
        item, c._held = c._held, None
    old = {}
    if item:
        key, held, timer, _ = item
        timer.cancel()
        if c.pass_count == 2 and not c.gpu and key == signature(c):
            for i in sorted(held):
                old[i] = held[i].data_ptr()
                c.fill(i, True, existing=held.pop(i))
        held.clear()
    return old
