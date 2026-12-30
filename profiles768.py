# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Experimental Everworld 768p split schedules. Each pair is low/full."""
G=1<<30
MIN12=(7*G+9)//10
WARN12=G
TARGET12=round(1.4*G)

def zero_l1_floor(tier, target, requested, predicted, resident, available):
    """Only a zero-L1 plan can use the 12G fallback. Keep explicit overrides."""
    if tier != "12g" or resident or requested != TARGET12 or available >= target:
        return target
    # Round down to 0.05 GiB steps so a small telemetry change is tolerated.
    steps = max(0, available - predicted) * 20 // G
    return min(target, predicted + max(MIN12, steps*G//20))
import math
# 16G frame anchors and 32G 768p activation estimates. GiB, before margin.
FRAMES=(124,175,226,277,328,362)
REFERENCE16=((4.,4.4),(4.8,5.4),(5.5,6.4),(6.3,7.4),(7.,8.4),(7.5,9.))
def midpoint24(i):
    w=i/5
    ref32=(4.5+3.5*w,5.+4.5*w)
    return tuple(max(legacy,(a+b)/2+0.5) for a,b,legacy in
                 zip(REFERENCE16[i],ref32,(4.5+3.75*w,5.25+4.5*w)))

# 12G: preserve calibrated short anchors and conservative long allowances.
# 24G: midpoint plus uncertainty allowance, bounded by dev14 policy.
BOARD={
    "12g": ((4.,4.5),(4.8,5.45),(5.5,6.),(6.3,6.7),(7.,8.4),(7.75,9.25)),
    "24g": tuple(midpoint24(i) for i in range(6)),
}
# short CUDA, long CUDA, host floors, board guard
TABLE={
    "24g": ((2.,2.25),(3.,3.5),(11.,13.),0.5),
    "12g": ((2.25,2.5),(3.5,4.),(12.,14.),0.375),
}

def second_ram(tier):
    return 6*G + ((768 if tier=="12g" else 1152) << 20)

def policy(tier,duration,mp,stage,reduced):
    if tier not in TABLE or not reduced or stage not in (1,2) or not duration or not mp:
        return None
    if not 5<=duration<=15 or abs(mp-1.032192)>1e-6:
        return None
    c,d,h,guard=TABLE[tier]
    i=stage-1
    n=math.ceil(duration*24-1e-6)
    f=n+(5-n)%17
    j=next(k for k in range(5) if f<=FRAMES[k+1])
    t=(f-FRAMES[j])/(FRAMES[j+1]-FRAMES[j])
    w=(j+t)/5
    a,b=BOARD[tier][j:j+2]
    return (a[i]*(1-t)+b[i]*t,c[i]*(1-w)+d[i]*w,h[i],guard)

def available(dev,capacity,guard):
    import torch
    try:
        total=min(capacity*G,torch.cuda.get_device_properties(dev).total_memory)
        used=torch.cuda.device_memory_used(dev)
        if used>0:
            return max(0,int(total-used-guard*G))
    except (RuntimeError,ImportError,AttributeError,ValueError):
        pass
    return None
