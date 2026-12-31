# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""H3 16 GiB only. Estimates exclude the user-specified shared margin."""
from types import SimpleNamespace
import logging
import math


def second_pass_ram(available, missing_cost, largest, buffers):
    """Available excludes parked slabs. Only reserve a ring if L3 is needed."""
    target = 6 << 30
    transient = 768 << 20
    workspace = target + transient
    ring = 0 if available >= workspace + missing_cost else largest * buffers
    return workspace + ring, workspace


def extra_parked_slabs(available, slab_cost, target_gib=6.0, margin_gib=0.25, count=1):
    """P1: keep bounded extra parked slabs instead of trimming to the legacy 12 GiB idle line.

    Only the 6 GiB second-pass policy calls this, and only while available RAM
    stays above target + margin. Default keeps at most one extra block.
    """
    try:
        room = int(available - (float(target_gib) + float(margin_gib)) * (1 << 30))
        cost = int(slab_cost)
        keep = int(count)
    except (TypeError, ValueError, OverflowError):
        return 0
    if room <= 0 or cost <= 0 or keep <= 0:
        return 0
    return max(0, min(keep, room // cost))


def partial_entries(group, slack):
    """Select whole projections within half a block; never split Huffman data."""
    slack = min(slack - (256 << 20), sum(b.numel() for _, b in group)//2)
    for e, b in group:
        if b.numel() <= slack:
            yield e
            slack -= b.numel()

# 1344x768 SelfLift 6+3, GiB before shared margin. Provisional interior points.
H3_BUDGETS = [(124,4.0,4.4),(175,4.8,5.4),(226,5.5,6.4),
              (277,6.3,7.4),(328,7.0,8.4),(362,7.5,9.0)]


def duration_budget(seconds, stage):
    n = math.ceil(seconds * 24 - 1e-6)
    f = n + (5 - n) % 17
    for a, b in zip(H3_BUDGETS, H3_BUDGETS[1:]):
        if a[0] <= f <= b[0]:
            return a[stage] + (b[stage]-a[stage]) * (f-a[0]) / (b[0]-a[0])
    return 0.


def hd15_plan(seconds, mp, stage, reduced):
    """Experimental 16G/64G SelfLift: L1 cap, activation GiB, host admission GiB."""
    if not reduced or abs(mp - 2.08896) > 1e-6 or not 15 <= seconds <= 362/24 + 1e-6:
        return None
    return {1: (0, 11.0, 14.0), 2: (1, 9.65, 14.5)}.get(stage)


_LOW_ANCHOR_MP = 1.032192   # 1344x768, calibrated by upstream (15 s -> 7.35 GiB)
_LOW_ANCHOR_S = 13.0
_LOW_ANCHOR_GIB = 7.75      # measured 13 s @1344x768 working set on 16 GiB (7.73-7.8)


def predict16(seconds, mp, stage, reduced, previous, grouped=False):
    ratio = seconds * mp / (15 * 1.032192)
    low = reduced and stage == 1
    demand = (7.35 if low else 8.85) * ratio
    if reduced and not grouped and low and mp > 0:
        # Measured 13 s working set: 1344x768 ~ 7.73-7.8 GiB, 1536x832 = 9.856 GiB.
        # The linear area curve 7.75 * (mp/1.032192) gives 9.66 GiB there, which
        # leaves the 1.4 GiB shared margin intact and lets the planner keep two
        # L1 blocks instead of one (free VRAM then sits near the margin rather
        # than ~2-3 GiB above it). Use it instead of the 7.35*ratio curve (7.89).
        shape = mp / _LOW_ANCHOR_MP
        demand = max(demand, _LOW_ANCHOR_GIB * (seconds / _LOW_ANCHOR_S) * shape)
    if reduced and stage == 2:
        demand = max(demand, previous + 1.5 * ratio)
    if reduced and not grouped and stage in (1, 2) and abs(mp-1.032192)<1e-6:
        demand = max(demand, duration_budget(seconds, stage))
    if grouped:
        scale = seconds * mp / (15 * 2.08896)
        demand = max(7.35 if low else 8.85, (10.35 if low else 10.55) * scale)
    return max(4., demand)


def _mlp(original):
    def forward(x):
        if len(x) <= 16384:
            return original(x)
        y = x.new_empty(x.shape)
        for a in range(0, len(x), 16384):
            y[a:a+16384].copy_(original(x[a:a+16384]))
        return y
    return forward


def _heads(attn, x, rope, options, sparse=None):
    """Keep the full sequence. Select each group AFTER native AmaFloat/LoRA projection."""
    n, width = len(x), attn.heads * attn.head_dim
    group = attn.heads // (2 if n < 155000 else 4)
    span = group * attn.head_dim
    # Stage large concatenations on host, not alongside the attention arena.
    host = n >= 155000
    full = x.new_empty((n, width), device="cpu" if host else x.device)
    for start in range(0, width, span):
        def selected(rows):
            qkv = rows.new_empty(len(rows), 3, span)
            for a in range(0, len(rows), 4096):
                part = attn.qkv_proj(rows[a:a+4096]).view(-1, 3, width)
                qkv[a:a+4096].copy_(part[:, :, start:start+span])
                del part
            return qkv.flatten(1)
        proxy = SimpleNamespace(heads=group, head_dim=attn.head_dim,
            q_norm=attn.q_norm, k_norm=attn.k_norm, comfy_attention=attn.comfy_attention,
            qkv_proj=selected, out_proj=lambda out: out)
        if sparse is None:
            result = type(attn).forward(proxy, x, rope, options)
        else:
            fn, patch, index = sparse
            # Separate K mean and V scale history for each group.
            result = fn(proxy, x, rope, options, patch, (index, group, start))
        if host:
            result = result.cpu()
        full[:, start:start+span].copy_(result)
        del result
    if not host:
        return attn.out_proj(full)
    # H3 supplies a fresh modulated tensor, consumed only by attention.
    for a in range(0, n, 8192):
        x[a:a+8192].copy_(attn.out_proj(full[a:a+8192].to(x.device)))
    return x


def _block(block):
    original = block.forward
    def forward(x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        options = {} if transformer_options is None else transformer_options
        sparse = None
        if attention is not None:
            names = getattr(getattr(attention, "__code__", None), "co_freevars", ())
            fields = dict(zip(names, (c.cell_contents for c in getattr(attention, "__closure__", ()) or ())))
            fn = getattr(attention, "__globals__", {}).get("h3_sparse_attention")
            patch = fields.get("patch")
            if (not callable(fn) or fields.get("block") is not block or "block_index" not in fields
                    or getattr(patch, "vsa", True)):
                raise RuntimeError("16 GiB grouped H3 requires stock dense or non-VSA H3 attention")
            sparse = fn, patch, fields["block_index"]
        def grouped(h, rope_freqs=None, transformer_options=None):
            return _heads(block.attn, h, rope_freqs, transformer_options, sparse)
        return original(x, t_emb, mod_segments, rope_freqs, options, grouped)
    return forward


def _project(original, width):
    def forward(rows):
        # Comfy H3 immediately casts this FP32 projection to the context dtype.
        if len(rows) < 100000:
            return original(rows)
        import torch
        out = rows.new_empty((len(rows), width), dtype=torch.bfloat16)
        for i in range(0, len(rows), 8192):
            out[i:i+8192].copy_(original(rows[i:i+8192]))
        return out
    return forward


def _final(original):
    def forward(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        a, b, row = video_seg
        if b-a < 100000:
            return original(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)
        import torch
        parts = []
        for i in range(a, b, 8192):
            r = row[i-a:i-a+8192] if getattr(row, "ndim", 0) else row
            chunk = (i, min(i+8192,b), r)
            result = original(x, t_emb, chunk, audio_seg, sigma, sample_sigmas,
                              grids if i == a else grids[:1])
            if i == a:
                audio = result[1:]
            parts.append(result[0])
        return [torch.cat(parts), *audio]
    return forward


def install(root):
    blocks = getattr(root, "blocks", None)
    if not blocks or not all(type(b).__name__ == "DiTBlock" and
            type(b).__module__.endswith("minimax.model") and b.attn.heads == 56
            and b.attn.head_dim == 128 and "forward" not in vars(b.attn) for b in blocks):
        return []
    changes = []
    try:
        if hasattr(root, "video_patch_proj") and hasattr(root, "final_layer"):
            proj, final = root.video_patch_proj, root.final_layer
            for module, wrapper in ((proj, _project(proj.forward, proj.out_features)),
                                    (final, _final(final.forward))):
                changes.append((module, vars(module).get("forward"), wrapper))
                module.forward = wrapper
        for b in blocks:
            for module, wrapper in ((b, _block(b)), (b.mlp, _mlp(b.mlp.forward))):
                changes.append((module, vars(module).get("forward"), wrapper))
                module.forward = wrapper
    except BaseException:
        restore(changes)
        raise
    logging.info("[Z-AmaFloat] 16g grouped H3 attention, MLP chunk=16384, blocks=%d", len(blocks))
    return changes


def restore(changes):
    for module, old, wrapper in reversed(changes):
        if vars(module).get("forward") is wrapper:
            if old is None:
                del module.forward
            else:
                module.forward = old
    changes.clear()
