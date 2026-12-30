# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Everworld H3, 32 GiB + 64 GiB host. Shared user margin is separate."""
G = 1 << 30
# Seconds, board activation allowances, CUDA incremental allowances.
# The latter apply only when both telemetry sources are available.
POINTS = [(5, (4.5,5.0), (1.5,1.75)), (15,(8.0,9.5),(2.25,2.75))]
# 1920 x 1088 SelfLift 0.75. Each pair is (low, full) before the shared margin.
# The CUDA allowance applies only when board capacity is also checked.
HD_MP = 2.08896
HD_POINTS = [(124, (7.50, 8.50), (3.50, 3.50)),
             (362, (14.75, 17.00), (6.50, 8.50))]


def is_hd(mp):
    return mp is not None and abs(mp-HD_MP) < 1e-6


def hd_predict(seconds, stage):
    import math
    frames = math.ceil(seconds * 24 - 1e-7)
    frames += (5 - frames) % 17
    a,b = HD_POINTS
    if not (a[0] <= frames <= b[0] and stage in (1, 2)):
        raise ValueError("Outside calibrated 1088p range")
    w = (frames-a[0])/(b[0]-a[0])
    return tuple(a[k][stage-1]*(1-w)+b[k][stage-1]*w for k in (1,2))


FIRST_RAM = 11.75
SECOND_WORKSPACE = 1.5
RAM_TARGET = 6
EXTRA_KEEP = 2
PREFETCH = 3

def predict(seconds, stage):
    a,b=POINTS
    w=max(0.,min(1.,(seconds-a[0])/(b[0]-a[0])))
    return tuple(a[k][stage-1]*(1-w)+b[k][stage-1]*w for k in (1,2))

def board_free(dev):
    import torch
    try:
        total=torch.cuda.get_device_properties(dev).total_memory
        used=torch.cuda.device_memory_used(dev)
        if 31*G <= total <= 33*G and 0 < used < total:
            return max(0,total-used-(512<<20))
    except Exception:
        pass
    return None

def second_pass_ram(available, missing_cost, largest, buffers):
    workspace=int((RAM_TARGET + SECOND_WORKSPACE)*G)
    ring=0 if available >= workspace+missing_cost else largest*buffers
    return workspace+ring, workspace


def read_one(disk, index, slab):
    """Worker-local completion tracking. Model reads share a locked source."""
    import copy,threading
    reader=copy.copy(disk)
    reader.lock=threading.RLock()
    reader.verified=set(disk.verified)
    import torch
    with torch.inference_mode():
        reader.fill(index, slab)
    return index in reader.verified


def graph_key(graph):
    import hashlib,json
    items={}
    for k,node in graph.items():
        cls=node["class_type"]
        args=dict(node["inputs"])
        for name in {"SaveVideo":("filename_prefix",),"RepeatSeed":("iteration","seed"),
                     "SelfLiftSplitLowH3":("seed",)}.get(cls,()):
            if isinstance(args.get(name),(str,int)):
                args.pop(name,None)
        # Validation coerces numeric widgets (e.g. 24 -> 24.0).
        for name,value in args.items():
            if isinstance(value,float) and value.is_integer():
                args[name]=int(value)
        items[k]=(cls,args)
    return hashlib.sha256(json.dumps(items,sort_keys=True).encode()).digest()


def park_next(c):
    import logging,os,threading,torch
    from . import l1_reuse as reuse
    if (not c.gpu or c.l1_reuse_blocks<0 or not c.ram or
        os.getenv("AMAF_L1_QUEUE","1")!="1" or not reuse.active_split(c,reduced=True)):
        return
    try:
        from server import PromptServer
        running,queued=PromptServer.instance.prompt_queue.get_current_queue_volatile()
        if not queued or len(running)!=1 or running[0][1]!=c.prompt:
            return
        target=min(queued,key=lambda q:q[0])
        if target[1]==c.prompt or graph_key(target[2])!=graph_key(running[0][2]):
            return
        board=board_free(c.cm.device)
        if board is None:
            return
        free=min(board,torch.cuda.mem_get_info(c.cm.device)[0])
        reserve=round((7.5+c.peak_free_vram_gb)*G)
        keep=reuse.select_prefix(c.gpu,free,reserve,c.l1_reuse_blocks)
        if not keep:
            return
        token=object()
        timer=threading.Timer(55,reuse.expire,(c,token))
        timer.daemon=True
        key=(target[1],)+reuse.signature(c)[1:]
        with c.guard:
            reuse.discard_locked(c)
            c._held=(key,keep,timer,token)
            c._next_token=token
            timer.start()
        logging.info("[Dev32] queue L1 parked=%d reserve=%.2f",len(keep),reserve/G)
    except Exception:
        logging.warning("[Dev32] queue L1 skipped",exc_info=True)


def adopt_next(c):
    from . import l1_reuse as reuse
    with c.guard:
        item,c._held=c._held,None
        if not item:
            return {}
        key,held,timer,token=item
        timer.cancel()
        if token is not getattr(c,"_next_token",None) or key!=reuse.signature(c) or c.gpu:
            return {}
        old={}
        for i in sorted(held):
            old[i]=held[i].data_ptr()
            c.fill(i,True,existing=held.pop(i))
        return old


def hd_admission(available, missing_cost, standard):
    # A fully covered pass needs no L3 ring. Keep 8 GiB plus host workspace.
    covered = int(9.5*G)
    return covered if available >= missing_cost+covered else standard
