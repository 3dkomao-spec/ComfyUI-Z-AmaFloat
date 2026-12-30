# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Device tiers and capacity headroom policy derived from ComfyUI-Z-L3."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class CapacityHeadroomPlan:
    """Capacity headroom before per-stage prediction and shared margin."""

    total_vram_gb: float
    tier: str
    activation_floor_gb: float
    manual_gb: float
    other_live_gb: float
    reclaimable_gb: float
    non_reclaimable_gb: float
    legacy_headroom_gb: float
    capacity_cap_gb: Optional[float]
    headroom_gb: float
    capped: bool
    notes: list = field(default_factory=list)

    def describe(self) -> str:
        cap = "off" if self.capacity_cap_gb is None else f"{self.capacity_cap_gb:.1f} GB"
        return (
            f"{self.tier} ({self.total_vram_gb:.1f} GB) headroom "
            f"{self.headroom_gb:.1f} GB (legacy {self.legacy_headroom_gb:.1f} GB, "
            f"cap {cap}, capped={self.capped})"
        )


# Policy ceilings for the other-model term only. These are not measured peaks.
# Cooperative planning separately limits allocations to torch-visible space.
VRAM_TIERS: tuple[tuple[str, float, float, float], ...] = (
    ("12g", 0.0, 14.0, 12.0),
    ("16g", 14.0, 20.0, 13.0),
    ("24g", 20.0, 28.0, 12.0),
    ("32g", 28.0, float("inf"), 11.0),
)


def detect_vram_tier(total_vram_gb: float) -> str:
    """Map a GPU's total VRAM (GB) to one of the four capacity tiers."""
    v = max(0.0, float(total_vram_gb))
    for name, lo, hi, _cap in VRAM_TIERS:
        if lo <= v < hi:
            return name
    return VRAM_TIERS[-1][0]


def capacity_cap_for_tier(tier: str) -> Optional[float]:
    """Return the headroom ceiling for a tier name, or None if unknown."""
    for name, _lo, _hi, cap in VRAM_TIERS:
        if name == tier:
            return cap
    return None


def plan_capacity_headroom(
    *,
    total_vram_gb: float,
    activation_floor_gb: float,
    manual_gb: float,
    other_live_gb: float,
    reclaimable_gb: float,
    capacity_auto: bool = True,
    unload_confirmed: bool = False,
    bounded_cooperative: bool = False,
) -> CapacityHeadroomPlan:
    """Cap only other-model demand on confirmed unload or torch-bounded plans."""
    floor = max(0.0, float(activation_floor_gb))
    manual = max(0.0, float(manual_gb))
    other = max(0.0, float(other_live_gb))
    reclaim = max(0.0, float(reclaimable_gb))
    non_reclaimable = max(0.0, other - reclaim)
    legacy = max(floor, manual, non_reclaimable)

    tier = detect_vram_tier(total_vram_gb)
    cap = capacity_cap_for_tier(tier) if bool(capacity_auto) else None
    notes: list[str] = []

    if cap is None:
        effective = legacy
        notes.append("capacity adaptation off -> legacy headroom")
    elif not (unload_confirmed or (bounded_cooperative and total_vram_gb > 0)):
        effective = legacy
        notes.append("TE/VAE unload not confirmed -> legacy headroom (safe)")
    else:
        # Clamp only the model-occupancy term; floor and manual stay intact.
        effective = max(floor, manual, min(non_reclaimable, cap))
        if effective < legacy - 1e-6:
            notes.append(f"non-reclaimable {non_reclaimable:.1f} GB clamped to {cap:.1f} GB cap")
        else:
            notes.append("cap does not bind -> legacy headroom retained")

    capped = cap is not None and effective < legacy - 1e-6
    return CapacityHeadroomPlan(
        total_vram_gb=max(0.0, float(total_vram_gb)),
        tier=tier,
        activation_floor_gb=floor,
        manual_gb=manual,
        other_live_gb=other,
        reclaimable_gb=reclaim,
        non_reclaimable_gb=non_reclaimable,
        legacy_headroom_gb=legacy,
        capacity_cap_gb=cap,
        headroom_gb=effective,
        capped=capped,
        notes=notes,
    )
