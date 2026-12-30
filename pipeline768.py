# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""32 GiB 768p optional read/H2D overlap, isolated per worker."""
import copy
import threading
import logging
import torch

def read_async(disk,index,slab,allocated):
    from .profile32 import read_one
    reader=copy.copy(disk)
    reader.lock=threading.RLock()
    reader.verified=set(disk.verified)
    with torch.inference_mode(), torch.cuda.device(slab.device):
        tile=16<<20
        try:
            host=torch.empty((2,tile),dtype=torch.uint8,device="cpu",pin_memory=True)
        except RuntimeError as exc:
            logging.warning("[P12] pin fallback %s",exc)
            allocated.synchronize()
            return read_one(disk,index,slab)
        stream=torch.cuda.Stream(device=slab.device)
        stream.wait_event(allocated)
        slab.record_stream(stream)
        events=[torch.cuda.Event(),torch.cuda.Event()]
        sequence = 0
        def transfer(dst, offset, size):
            nonlocal sequence
            for pos in range(0, size, tile):
                slot = sequence % 2
                if sequence >= 2:
                    events[slot].synchronize()
                n = min(size-pos, tile)
                buf = host[slot, :n]
                disk.source.copy_to(buf, offset+pos, n)
                dst[pos:pos+n].copy_(buf, non_blocking=True)
                events[slot].record(stream)
                sequence += 1
        try:
            with torch.cuda.stream(stream):
                reader.fill(index, slab, transfer=transfer)
        finally:
            stream.synchronize()
        return index in reader.verified
