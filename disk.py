# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Prefetch compressed model blocks into the existing RAM ring."""
import logging
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor
import torch
import psutil
from .host import host_buffer


def system_cache_mib():
    """Windows global system cache, not a model-specific hit counter."""
    if os.name != 'nt':
        return -1
    import ctypes as ct
    class Info(ct.Structure):
        _fields_ = [('cb', ct.c_ulong)] + [(k, ct.c_size_t) for k in
            'commit limit peak total available cache kernel paged nonpaged page'.split()] + [
            (k,ct.c_ulong) for k in ('handles','processes','threads')]
    info = Info()
    if ct.windll.psapi.GetPerformanceInfo(ct.byref(info),ct.sizeof(info)):
        return info.cache * info.page // (1 << 20)
    return -1


class DiskRing:
    """Bounded pinned L3 slots. Events protect copies on the compute and prefetch streams."""
    def __init__(self, cache):
        self.cache = cache
        self.slots = {}
        self.reads = 0
        self.pending = {}
        self.worker = None
        self.wait_s = self.io_s = 0.
        self.hits = 0
        # P0 telemetry: split synchronous foreground reads from overlapped prefetch
        # reads and track Windows system file-cache pressure per physical read.
        self._stat_lock = threading.Lock()
        self.sync_read_s = self.prefetch_read_s = 0.
        self.prefetch_issued = self.prefetch_wasted = 0
        self.read_samples = 0
        self.cache_mib_first = -1
        self.cache_mib_min = 1 << 60
        self.cache_mib_max = -1
        self.available_mib_min = 1 << 60
        self._order = []
        self._ahead_extra = self._ready_run = 0

    def _sample_pressure(self):
        cache_mib = system_cache_mib()
        available_mib = psutil.virtual_memory().available >> 20
        with self._stat_lock:
            self.read_samples += 1
            if cache_mib >= 0:
                if self.cache_mib_first < 0:
                    self.cache_mib_first = cache_mib
                self.cache_mib_min = min(self.cache_mib_min, cache_mib)
                self.cache_mib_max = max(self.cache_mib_max, cache_mib)
            self.available_mib_min = min(self.available_mib_min, available_mib)

    def _read_slot(self, i, slab):
        start = time.perf_counter()
        self.cache.disk.fill(i, slab[:self.cache.sizes[i]])
        elapsed = time.perf_counter() - start
        self._sample_pressure()
        return elapsed

    def _ensure(self, i, protected, ahead=False):
        c = self.cache
        if i not in self.slots:
            size = max(c.sizes)
            if len(self.slots) >= c.n_buffers or psutil.virtual_memory().available < c.ram_floor + size:
                victim = next((j for j,(_,ev) in self.slots.items()
                               if j not in protected and j not in self.pending
                               and (not ahead or all(e.query() for e in ev.values()))), None)
                if victim is None:
                    return False
                slab, events = self.slots.pop(victim)
                for event in events.values():
                    event.synchronize()
            else:
                slab = host_buffer(size, pin=False)
            if ahead:
                if self.worker is None:
                    self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='AmaL3')
                def tracked():
                    elapsed = self._read_slot(i, slab)
                    with self._stat_lock:
                        self.prefetch_read_s += elapsed
                    return elapsed
                self.pending[i] = self.worker.submit(tracked)
                self.prefetch_issued += 1
            else:
                elapsed = self._read_slot(i, slab)
                with self._stat_lock:
                    self.io_s += elapsed
                    self.wait_s += elapsed
                    self.sync_read_s += elapsed
            self.slots[i] = slab, {}
            self.reads += 1
        if not ahead and i in self.pending:
            start = time.perf_counter()
            # Never publish failed or partially filled buffers.
            elapsed = self.pending[i].result()
            del self.pending[i]
            waited = time.perf_counter() - start
            if 'AMAF_L3_PREFETCH_DEPTH' not in os.environ:
                # Only actual blocking counts. Recover gradually after eight
                # consecutive ready blocks; never allocate beyond n_buffers.
                if waited >= max(.002, elapsed * .10):
                    self._ahead_extra, self._ready_run = 1, 0
                elif self._ahead_extra:
                    self._ready_run += 1
                    if self._ready_run >= 8:
                        self._ahead_extra = self._ready_run = 0
            with self._stat_lock:
                self.wait_s += waited
                self.io_s += elapsed
                self.hits += 1
            logging.info("[Z-AmaFloat] L3 block=%d read_ms=%.1f wait_ms=%.1f cache_MiB=%d available_MiB=%d",
                         i, elapsed*1000, waited*1000, system_cache_mib(), psutil.virtual_memory().available >> 20)
        return True

    def _prefetch_candidates(self, current, cache):
        """Upcoming L3 blocks in observed forward order, wrapping across steps."""
        last = max(current)
        nonresident = [i for i in range(len(cache.blocks))
                       if i not in cache.gpu and i not in cache.ram]
        # During the first traversal, unseen forward blocks precede wraparound.
        if last in self._order and set(nonresident).issubset(self._order):
            pos = self._order.index(last)
            order = self._order[pos + 1:] + self._order[:pos]
        else:
            order = []
        seen = set(order)
        order += [i for i in range(last + 1, len(cache.blocks)) if i not in seen]
        seen.update(order)
        order += [i for i in nonresident if i not in seen]
        return order

    def _prefetch(self, current, cache):
        if not current or cache.n_buffers < 3:
            return
        if os.getenv('AMAF_L3_PREFETCH', '1') != '1':
            return
        if not getattr(cache,'_small768',False) and (getattr(cache, 'pass_count', 0) != 2 or getattr(cache, 'vram_tier', '') not in ('16g','32g')):
            return
        try:
            default = 2
            if cache.vram_tier == '32g':
                from .profile32 import PREFETCH
                default = PREFETCH
            depth = int(os.getenv('AMAF_L3_PREFETCH_DEPTH', str(default + self._ahead_extra)))
        except ValueError:
            depth = 2
        depth = max(1, min(depth, cache.n_buffers - 1))
        slots = depth - len(self.pending)
        if slots <= 0:
            return
        window = [j for j in self._prefetch_candidates(current, cache)
                  if j not in current and j not in cache.gpu and j not in cache.ram][:depth]
        protected = current.union(window)
        for j in window:
            if slots <= 0:
                break
            if j in cache.gpu or j in cache.ram or j in self.slots or j in self.pending:
                continue
            # Always leave at least one non-pending slot for foreground demand.
            non_pending = sum(1 for k in self.slots if k not in self.pending)
            if len(self.slots) >= cache.n_buffers and non_pending <= 1:
                break
            if self._ensure(j, protected, ahead=True):
                slots -= 1

    def stage(self, unit, stream, launch):
        cache = self.cache
        restore, used = [], {}
        current = {int(e.name.split('.')[1]) for e in unit
                   if getattr(e,'name','').startswith('blocks.')}
        if current:
            first = min(current)
            if first not in self._order:
                self._order.append(first)
        try:
            if (current and cache.n_buffers >= 3
                    and os.getenv('AMAF_L3_PREFETCH_EARLY', '1') == '1'):
                self._prefetch(current, cache)
            for e in unit:
                name = getattr(e,"name","")
                if not name.startswith("blocks."):
                    continue
                i = int(name.split(".")[1])
                if i in cache.gpu or i in cache.ram:
                    continue
                if not self._ensure(i, current):
                    continue
                slab, events = self.slots[i]
                used[i] = events
                offset = 0
                for entry,base in cache.blocks[i]:
                    if entry is e:
                        restore.append((e,e.blob))
                        e.blob = slab[offset:offset+base.numel()].view_as(base)
                        break
                    offset += base.numel()
            result = launch()
            if cache.n_buffers >= 3:
                self._prefetch(current, cache)
            elif (current and cache.n_buffers >= 2 and not self.pending
                    and getattr(cache,'pass_count',0)==2 and getattr(cache,'vram_tier','') in ('16g','32g')
                    and os.getenv('AMAF_L3_PREFETCH','1')=='1'):
                j = max(current) + 1
                if j < len(cache.blocks) and j not in cache.gpu and j not in cache.ram and j not in self.slots:
                    self._ensure(j, current, ahead=True)
            return result
        finally:
            for e,old in restore:
                e.blob = old
            for events in used.values():
                key = stream.cuda_stream
                if key not in events:
                    events[key] = torch.cuda.Event()
                events[key].record(stream)

    def clear(self):
        if self.worker is not None:
            self.worker.shutdown(wait=True)
            self.worker = None
        for i, future in self.pending.items():
            if future.exception():
                logging.error("[Z-AmaFloat] unused prefetch failed block=%d: %s",i,future.exception())
            self.prefetch_wasted += 1
        self.pending.clear()
        for _,events in self.slots.values():
            for event in events.values():
                event.synchronize()
        if self.slots:
            logging.info("[Z-AmaFloat] disk buffers=%d reads=%d",len(self.slots),self.reads)
            logging.info("[Z-AmaFloat] L3 consumed_prefetch=%d read_s=%.4f foreground_wait_s=%.4f "
                         "sync_read_s=%.4f prefetch_read_s=%.4f issued=%d wasted=%d",
                         self.hits,self.io_s,self.wait_s,self.sync_read_s,self.prefetch_read_s,
                         self.prefetch_issued,self.prefetch_wasted)
            if self.read_samples and self.cache_mib_first >= 0:
                logging.info("[Z-AmaFloat] L3 file-cache pressure: reads=%d cache_MiB_first=%d "
                             "cache_MiB_min=%d cache_MiB_max=%d drop_MiB=%d available_MiB_min=%d",
                             self.read_samples,self.cache_mib_first,self.cache_mib_min,
                             self.cache_mib_max,self.cache_mib_first-self.cache_mib_min,
                             self.available_mib_min if self.available_mib_min < (1 << 60) else -1)
        self.slots.clear()
        self._order.clear()
        self._ahead_extra = self._ready_run = 0
        self.reads = self.hits = 0
        self.wait_s = self.io_s = 0.
        self.sync_read_s = self.prefetch_read_s = 0.
        self.prefetch_issued = self.prefetch_wasted = 0
        self.read_samples = 0
        self.cache_mib_first = -1
        self.cache_mib_min = 1 << 60
        self.cache_mib_max = -1
        self.available_mib_min = 1 << 60

