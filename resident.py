# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""L1-only descriptors for AmaFloat torch 0.3.0. No global patches."""
from types import SimpleNamespace
import logging
import time

import torch

log = logging.getLogger('Z-AmaFloat')


class ResidentPath:
    def __init__(self, cm, blocks, gpu, direct, timing):
        self.live = {}
        self.events = []
        self.calls = self.amount = 0
        self.direct, self.timing = direct, timing
        self.proxy = None
        self.args = cm.launch_args
        self.units = cm.units
        self.original = cm._z_original[2]
        if (not cm.host_streaming or cm.weight_transform is not None
                or getattr(self.original, '__self__', None) is not cm
                or not hasattr(self.original,'__func__')):
            return
        owned = {id(e) for i in gpu for e,_ in blocks[i]}
        table, offsets = bytearray(), {}
        for u, unit in enumerate(cm.units):
            if not unit or not all(id(e) in owned and e.src == 'bf16' and e.grid is None
                    and e.blob.is_cuda and e.blob.device == cm.scratch[0].device
                    and e.blob.dtype == torch.uint8 and e.blob.is_contiguous()
                    and e.blob.data_ptr() % 256 == 0 for e in unit):
                continue
            slots = cm.launch_args[u]
            if any(len(arg)!=7 or arg[1]!=len(unit) or arg[3] or arg[5] or arg[6] for arg in slots):
                continue
            self.live[u] = (tuple(e.blob for e in unit), sum(e.blob.numel() for e in unit))
            if not direct:
                continue
            offsets[u] = []
            for s, arg in enumerate(slots):
                block, start = 0, len(table)
                for e in unit:
                    table.extend(cm._desc(e,e.blob.data_ptr(),cm.scratch[s].data_ptr()+e.pos,block,e.fmt()))
                    block += cm._blocks(e)
                if block != arg[2]:
                    raise ValueError('Unexpected AmaFloat block count')
                offsets[u].append((start,len(unit),block))
        if table:
            self.table = torch.frombuffer(table, dtype=torch.uint8).to(cm.device)
            base = self.table.data_ptr()
            args = {u:[(base+off,n,b,(),0,0,0) for off,n,b in slots] for u,slots in offsets.items()}
            # Only this read-only view bypasses staging. The official launch
            # function still performs decoding and exception fixups.
            self.proxy = SimpleNamespace(host_streaming=False, launch_args=args,
                units=cm.units, block=cm.block, fixups=cm.fixups, weight_transform=None)

    def run(self, cm, u, slot, stream, grid):
        blobs, size = self.live[u]
        if (cm.launch_args is not self.args or cm.units is not self.units
                or cm.weight_transform is not None or self.original is not cm._z_original[2]
                or len(blobs)!=len(cm.units[u])
                or any(e.blob is not b for e,b in zip(cm.units[u],blobs))):
            return cm._z_original[2](u,slot,stream,grid)
        if self.timing:
            start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record(stream)
        if self.direct:
            self.table.record_stream(stream)
            for b in blobs:
                b.record_stream(stream)
            result = self.original.__func__(self.proxy,u,slot,stream,grid)
        else:
            result = self.original(u,slot,stream,grid)
        if self.timing:
            end.record(stream)
            self.events.append((start,end))
        self.calls += 1
        self.amount += size
        return result

    def finish(self, stage):
        if self.events:
            for _,end in self.events:
                end.synchronize()
        ms = sum(a.elapsed_time(b) for a,b in self.events)
        log.info('[Z-AmaFloat] L1 path pass=%d direct=%d units=%d calls=%d payload_GiB=%.4f avoided_GiB=%.4f launch_ms=%.3f timed=%d',
                 stage,self.direct,len(self.live),self.calls,self.amount/2**30,
                 self.amount/2**30 if self.direct else 0,ms,self.timing)
        self.live.clear()
        self.events.clear()
        self.proxy = None
