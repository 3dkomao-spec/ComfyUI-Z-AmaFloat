# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""H3 memory tiers and AmaFloat decode scratch sizing."""
from __future__ import annotations

from dataclasses import dataclass

GIB = 1 << 30


@dataclass(frozen=True)
class H3Profile:
    capacity: int
    initial_cap: int = 35
    # None disables post-plan top-up, including when the initial cache is partial.
    max_l2: int | None = None
    ram_floor_gib: int = 8

    def matches(self, total):
        return abs(total - self.capacity * GIB) <= GIB


H3_12 = H3Profile(12, max_l2=35)
H3_16 = H3Profile(16, max_l2=36)
H3_24 = H3Profile(24, max_l2=36)
H3_32 = H3Profile(32, max_l2=38)

PROFILES = (H3_12, H3_16, H3_24, H3_32)


def profile_for(total_bytes):
    return next((p for p in PROFILES if p.matches(total_bytes)), None)


def decode_reserve_bytes(n_layers: int = 50) -> int:
    """cinfba 专用: forward 时 dequantize() 的瞬时 buffer 上限.

    Z-L3 原节点不知道压缩态需要解码, 按压缩态大小规划 L1 会低估显存.
    这里按最大单层 BF16 (28672 x 5376 x 2 B) 预留, 双槽 ping-pong 再翻倍.
    """
    max_layer_bf16 = 28672 * 5376 * 2          # 308 MB
    return max_layer_bf16 * 2                   # 双槽


def amafloat_decode_reserve_bytes(cm=None) -> int:
    """AmaFloat adaptation: reserve the official double-buffered decode scratch.

    AmaFloat 0.3.0 owns its own staging + decoded scratch slots (no cinfba 617 MB
    decode reserve is needed). After ``cm.onload()`` the exact byte count is
    observable in ``cm.staging`` and ``cm.scratch``; fall back to the Cinfba
    upper bound before the first onload.
    """
    if cm is not None:
        try:
            staging = sum(int(t.numel()) * int(t.element_size()) for t in (getattr(cm, "staging", None) or ()))
            scratch = sum(int(t.numel()) * int(t.element_size()) for t in (getattr(cm, "scratch", None) or ()))
            if staging or scratch:
                return int(staging + scratch)
        except Exception:
            pass
        # Before onload, reserve at least the largest BF16 matrix per slot.
        from math import prod
        largest = max((prod(e.shape)*2 for e in getattr(cm,"entries",()) if getattr(e,"shape",None)),default=0)
        return max(decode_reserve_bytes(),largest*int(getattr(cm,"nslots",2)))
    return decode_reserve_bytes()
