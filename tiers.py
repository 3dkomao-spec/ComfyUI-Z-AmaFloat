# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""H3 variable-layout AmaFloat tiered cache driven by the full Cinfba V2.1.0 scheduling chain.

Keeps the official staging addresses, changes their copy sources. Cinfba's policy
(profile tiers, floors, auto headroom, activation budget, cooperative reclaim,
one-shot L2 plan, post-L2 recheck, second pass, pressure trim, detach recycling)
lives in ``scheduler.py``; this module maps those decisions onto AmaFloat's
variable-length compressed blocks and restores ``e.blob`` on every tier move.
"""
from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import threading
import time

import psutil
import torch

from . import scheduler as sch, l1_reuse, activation
from .disk import DiskRing
from .host import host_buffer
from .vram_audit import snapshot, compare_l2

G = 1 << 30
CB_KEY = "zamafloat"
logger = logging.getLogger("Z-AmaFloat")


class Cache:
    def __init__(self, cm, **opts):
        if cm.on_gpu or getattr(cm,"host_buf",None) is not None:
            raise ValueError("Expected offloaded unpinned AmaFloat 0.3.0 model")
        self.cm = cm
        self.dynamic = bool(opts.get("dynamic_alloc", True))
        self.capacity_auto = bool(opts.get("capacity_auto", True))
        self.cooperative = bool(opts.get("cooperative_schedule", True))
        self.system_ram_mode = "auto"  # Always use automatic host scheduling.
        self.vram_headroom_gb = float(opts.get("vram_headroom_gb", 0.0))
        if not 0 <= self.vram_headroom_gb <= 256:
            raise ValueError("vram_headroom_gb must be between 0 and 256 GiB")
        self.peak_free_vram_gb = float(opts.get("peak_free_vram_gb",1.4))
        if not 0 <= self.peak_free_vram_gb <= 32:
            raise ValueError("peak_free_vram_gb must be between 0 and 32 GiB")
        self.l1_max = int(opts.get("l1_slabs_max", 0))
        self.l2_max = int(opts.get("l2_slabs_max", 0))
        self.unload_te = bool(opts.get("unload_te", True))
        self.unload_vae = bool(opts.get("unload_vae", True))
        self.log_stats = bool(opts.get("log_stats", False))
        self.free_vram_after_sampling = bool(opts.get("free_vram_after_sampling", True))

        ids = {int(e.name.split(".")[1]) for e in cm.entries if getattr(e,"name","").startswith("blocks.")}
        if not ids or ids != set(range(len(ids))):
            raise ValueError("Expected contiguous H3 blocks starting at 0")
        self.blocks = [[] for _ in ids]
        for e in cm.entries:
            if getattr(e,"name","").startswith("blocks."):
                self.blocks[int(e.name.split(".")[1])].append((e, e.blob))
        expected = {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"}
        allowed = expected | {"adaln_proj.linear"}
        for group in self.blocks:
            names = {e.name.split(".", 2)[2] for e, _ in group}
            if not expected <= names <= allowed or len(group) != len(names):
                raise ValueError("Expected H3 attention/MLP projections and optional compressed AdaLN")
            if any(e.src != "bf16" or b.dtype != torch.uint8 or not b.is_contiguous() for e, b in group):
                raise ValueError("Expected BF16 AmaFloat U8 blobs")
        self.sizes = [sum(b.numel() for _, b in group) for group in self.blocks]
        self.gpu, self.ram = {}, {}
        self._partial = {}
        self._resident_path = None
        self.parked = {}
        self._cross_pool = None
        self.guard = threading.Lock()
        self.l1_reuse_blocks = int(opts.get("l1_reuse_blocks", 0))
        if self.l1_reuse_blocks < -1:
            raise ValueError("l1_reuse_blocks must be >= -1")
        self._held = None
        self._monitor = None
        self._first_demand = 0.0
        self._observed = {}
        self._adopted, self._moved = {}, {}
        self.prompt = None
        self.pass_count = 0
        self.timer = None
        self.patcher = None
        self.profile = None
        self.vram_tier = ""
        self._state = {}
        self._pending = {}
        self._worker = None
        self._attached = False
        self.disk = None
        self.ring = DiskRing(self)
        self.n_buffers = int(opts.get("n_buffers",4))
        self.ram_floor = 8*G
        self.ram_gb = float(opts.get("ram_cache_gb",0))
        self.node_id = opts.get("unique_id")
        # The official loader keeps the safetensors mapping with host_streaming=off.
        # Enable staged decoding only after construction, without pinning the whole file.
        cm.host_streaming, cm.pin_memory = True, False
        if not hasattr(cm, "_z_original"):
            cm._z_original = cm.onload, cm.offload, getattr(cm,"_launch",None)
            cm.zcache = self
            def staged(u, slot, stream, grid=0):
                active = cm.zcache
                path = getattr(active, "_resident_path", None)
                if path is not None and u in path.live:
                    return path.run(cm, u, slot, stream, grid)
                if active and active._pending:
                    for e in cm.units[u]:
                        if getattr(e,"name","").startswith("blocks."):
                            active._wait(int(e.name.split(".")[1]))
                def launch():
                    if not active or not active._partial:
                        return cm._z_original[2](u, slot, stream, grid)
                    restore = []
                    try:
                        for e in cm.units[u]:
                            buf = active._partial.get(id(e))
                            if buf is not None:
                                if getattr(active,"_count_partial",False):
                                    active._projection_hits += 1
                                    active._projection_bytes += buf.numel()
                                buf.record_stream(stream)
                                restore.append((e,e.blob))
                                e.blob = buf
                        return cm._z_original[2](u, slot, stream, grid)
                    finally:
                        for e, old in restore:
                            e.blob = old
                if active and active.disk and len(active.gpu)+len(active.ram)<len(active.blocks):
                    return active.ring.stage(cm.units[u], stream, launch)
                return launch()
            def offload():
                if cm.zcache is not None:
                    return cm.zcache.offload()
                return cm._z_original[1]()
            cm._launch, cm.offload = staged, offload
        self.load, self.unload = cm._z_original[:2]

    def publish(self, phase):
        if self.node_id is None:
            return
        try:
            from server import PromptServer
            server = PromptServer.instance
            held = self._held
            l1 = len(self.gpu) or (len(held[1]) if held else 0)
            l2 = len(self.ram) + len(self.parked)
            data = dict(node_id=str(self.node_id), phase=phase, l1=l1, l2=l2,
                        l3=len(self.blocks)-l1-l2, total=len(self.blocks), pending=sum(not f.done() for f in self._pending.values()),
                        parked=len(self.parked), allocated=l2)
            server.send_sync("z_amafloat_status", data, getattr(server, "client_id", None))
        except Exception:
            logger.debug("Status delivery unavailable", exc_info=True)

    # ------------------------------------------------------------------
    # Lifecycle / parked reuse (same semantics as Codex Dev 0.1)
    # ------------------------------------------------------------------

    def _p10(self):
        return bool(self._local32() and abs(self._profile_key[2]-1.032192)<1e-6)

    def _local32(self):
        return (self.vram_tier == "32g" and self.dynamic and self.capacity_auto
                and not self.vram_headroom_gb and self.system_ram_mode == "auto"
                and self.ram_gb == 0 and self.l2_max == 0
                and getattr(self,"_profile_key",None) and self._profile_key[4]
                and ((abs(self._profile_key[2]-1.032192)<1e-6 and 5 <= self._profile_key[1] <= 15)
                     or (abs(self._profile_key[2]-2.08896)<1e-6 and 5 <= self._profile_key[1] <= 362/24))
                and 60*G <= psutil.virtual_memory().total <= 68*G)

    def _cross_enabled(self):
        return (os.getenv("AMAF_L2_CROSS_PROMPT", "1") == "1"
                and os.getenv("L3_SESSION_REUSE","1").strip().lower() not in ("0","false","no","off")
                and self.pass_count == 2 and self.dynamic and self.ram_gb == 0
                and (self.vram_tier == "16g" or self._local32()) and self.disk is not None
                and self.cm.zcache is self and self.free_vram_after_sampling)

    def _queue_state(self, owner, key=None):
        """Queue hints only. Actual reuse still requires identical cache ownership."""
        try:
            from server import PromptServer
            running, queued = PromptServer.instance.prompt_queue.get_current_queue_volatile()
            def signature(item):
                graph = item[2]
                node = graph[str(self.node_id)]
                loader = graph[str(node["inputs"]["model"][0])]
                name = loader["inputs"]["unet_name"]
                if loader["class_type"] != "AmaFloatLoader" or not isinstance(name,str) or not name:
                    raise ValueError("unknown model")
                return node["class_type"], name
            if key is None:
                key = signature(next(x for x in running if x[1] == owner))
            other = next((x for x in running if x[1] != owner), None)
            target = other or (queued[0] if queued else None)
            if target is None:
                return key, "idle"
            return key, "same" if signature(target) == key else "switch"
        except Exception:
            return key, "unknown"

    def _watch_pool(self, pool, owner, stop):
        deadline = time.monotonic() + sch.PARK_TTL_SEC
        key = idle = None
        while not stop.is_set():
            key, state = self._queue_state(owner, key)
            now = time.monotonic()
            idle = None if state == "same" else (now if idle is None else idle)
            if psutil.virtual_memory().available < sch.PARK_AVAILABLE_FLOOR:
                reason = "pressure"
            elif state in ("switch", "unknown"):
                reason = state
            elif now >= deadline:
                reason = "ttl"
            elif idle is not None and now-idle >= 8:
                reason = "idle"
            else:
                stop.wait(0.5)
                continue
            self.expire(pool, reason)
            return

    def expire(self, pool, reason="ttl"):
        with self.guard:
            if self.parked is pool:
                logger.info("Z-AmaFloat expired %d parked blocks reason=%s", len(pool), reason)
                if self._held and self._held[3] is getattr(self,"_next_token",None):
                    l1_reuse.discard_locked(self)
                self._audit_l2("expire_" + str(reason), self.parked)
                self.parked.clear()
                self._cross_pool = None
                self.timer = None
                self.publish("expired")

    def _audit_l2(self, phase, pool):
        if os.getenv("TEST_ZAMAF_VRAM_AUDIT") == "1" and self.vram_tier == "12g":
            logger.info("[Z-AmaFloat][L2-FLOW] cache=%d pass=%d phase=%s count=%d ids=%s",
                        id(self), self.pass_count, phase, len(pool), ",".join(map(str, sorted(pool))))

    def take(self, prompt, force=False):
        with self.guard:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            pool, self.parked = self.parked, {}
            self._audit_l2("take_input", pool)
            low_ram = psutil.virtual_memory().available < sch.PARK_AVAILABLE_FLOOR
            changed = bool(prompt is not None and self.prompt is not None and prompt != self.prompt)
            cross = pool is self._cross_pool
            self._cross_pool = None
            matching = (changed and cross and self._held and self._local32()
                        and self._held[3] is getattr(self,"_next_token",None)
                        and self._held[0][0] == prompt and self._cross_enabled())
            if force or low_ram or (changed and not matching):
                l1_reuse.discard_locked(self)
            if (force or low_ram or (changed and not cross)
                    or (cross and not (changed and self._cross_enabled()))):
                pool.clear()
            logger.info("Z-AmaFloat take prompt=%s self.prompt=%s pool=%d low_ram=%s changed=%s force=%s",
                        prompt, self.prompt, len(pool), low_ram, changed, force)
            self._audit_l2("take_output", pool)
            return pool

    def _wait(self,i):
        job = self._pending.pop(i,None)
        if job is not None:
            job.result()
            self.publish("filling" if self._pending else "active")

    def _finish(self):
        if self._worker is not None:
            self._worker.shutdown(wait=True)
            self._worker = None
        for i in list(self._pending):
            self._wait(i)

    @staticmethod
    @torch.inference_mode()
    def _copy(pairs):
        for dst,src in pairs:
            source=getattr(src,"_amaf_source",None)
            if source is None:
                dst.copy_(src)
            else:
                reader,offset,size=source
                reader.copy_to(dst,offset,size)

    def restore(self, park=False, cross=False):
        self._finish_resident()
        self._partial.clear()
        self._finish()
        self.ring.clear()
        if self.gpu or self.ram:
            torch.cuda.synchronize(self.cm.device)
            for group in self.blocks:
                for e, b in group:
                    e.blob = b
            if cross and self._local32():
                from .profile32 import park_next
                park_next(self)
            # Preserve a dropped prefix tail only from the same split, after
            # all readers have drained. Existing L2 slabs always have priority.
            if (park and not cross and self._held and self.vram_tier == "16g"
                    and self.pass_count == 1 and self.ram and self.capacity_auto
                    and self.ram_gb == 0 and self.system_ram_mode == "auto"
                    and self.l2_max == 0 and self.l1_reuse_blocks == 0
                    and os.getenv("AMAF_L2_REUSE", "1") == "1"
                    and not os.getenv("L3_SESSION_POOL_GB", "").strip()):
                with self.guard:
                    held = set(self._held[1]) if self._held else set()
                for idx in sorted(self.gpu.keys() - held - self.ram.keys() - self.parked.keys())[:2]:
                    floor = max(12*G, self.ram_floor, round(sch._idle_target_gib()*G))
                    if not held or psutil.virtual_memory().available < floor + self.sizes[idx] + (256 << 20):
                        break
                    try:
                        buf = host_buffer(self.sizes[idx], pin=False)
                    except (MemoryError, RuntimeError, OSError):
                        break
                    buf.copy_(self.gpu[idx], non_blocking=False)
                    self.ram[idx] = buf
                    del buf
                    logger.info("[StrataRing] preserved L1 tail in L2 block=%d", idx)
            self.gpu.clear()
            if park and self.ram:
                with self.guard:
                    merged = dict(self.parked)
                    merged.update(self.ram)
                    resident = sum(slab.numel() for slab in merged.values())
                    available = psutil.virtual_memory().available
                    floor = sch._idle_target_gib()
                    if cross:
                        floor = max(floor, 18)
                    limit = sch.session_pool_limit(resident, available, round(floor * G))
                    # P1: with the 16g 6 GiB second-pass target, keep bounded extra
                    # parked slabs instead of trimming to the legacy 12 GiB idle line.
                    if (limit > 0 and self.pass_count == 1 and merged and self.dynamic and self.ram_gb == 0
                            and self.capacity_auto and self.system_ram_mode == "auto"
                            and self.l2_max == 0 and self.disk and (self.vram_tier == "16g" or self._local32())
                            and os.getenv("AMAF_L2_REUSE", "1") == "1"):
                        try:
                            from .profile16 import extra_parked_slabs
                            keep_n = max(0, min(2, int(os.getenv("AMAF_L2_EXTRA_KEEP", "1"))))
                            if self.vram_tier == "32g":
                                from .profile32 import EXTRA_KEEP
                                keep_n = max(0,min(2,int(os.getenv("AMAF_L2_EXTRA_KEEP",str(EXTRA_KEEP)))))
                            slab_cost = max(s.numel() for s in merged.values())
                            extra = extra_parked_slabs(available, slab_cost, count=keep_n)
                            if extra:
                                old_limit = limit
                                limit += extra * slab_cost
                                logger.info("[Z-AmaFloat] L2 extra keep=%d slab=%.2f GiB pool_limit %.2f -> %.2f GiB "
                                            "available=%.2f GiB target=6 GiB workspace=%s GiB",
                                            extra, slab_cost / G, old_limit / G, limit / G, available / G, "1.5" if self.vram_tier=="32g" else "0.75")
                        except Exception as exc:
                            logger.debug("[Z-AmaFloat] L2 extra keep skipped: %s", exc)
                    before = len(merged)
                    self._audit_l2("park_input", merged)
                    used = 0
                    for key in list(merged):
                        cost = merged[key].numel()
                        if used + cost > limit:
                            del merged[key]
                        else:
                            used += cost
                            region = getattr(merged[key], "_host_region", None)
                            if region:
                                region.unregister()
                    self.parked, self.ram = merged, {}
                    self._audit_l2("park_output", merged)
                    self._cross_pool = merged if cross and merged else None
                    if self.timer:
                        self.timer.cancel()
                    logger.info("[Z-AmaFloat] session pool %d -> %d blocks, %.2f/%.2f GiB held, "
                                "available %.2f GiB, floor %.2f GiB, cap=%s",
                                before, len(merged), used / G, resident / G, available / G,
                                floor, os.getenv("L3_SESSION_POOL_GB", "").strip() or "auto")
                    if not merged:
                        self.timer = None
                        return
                    if cross:
                        stop = threading.Event()
                        self.timer = threading.Thread(target=self._watch_pool,
                            args=(self.parked,self.prompt,stop),name="AmaFloatIdle")
                        self.timer.cancel = stop.set
                    else:
                        self.timer = threading.Timer(sch.PARK_TTL_SEC, self.expire, (self.parked,))
                    self.timer.daemon = True
                    self.timer.start()
                    logging.info("Z-AmaFloat parked=%d", len(self.parked))
            self.ram.clear()

    def fill(self, i, gpu, existing=None, background=False):
        copies=[]
        if existing is not None:
            slab = existing
        elif gpu:
            slab = torch.empty(self.sizes[i], dtype=torch.uint8, device=self.cm.device)
        else:
            slab = host_buffer(self.sizes[i], pin=not getattr(self, "_pageable", False))
        offset = 0
        for e, b in self.blocks[i]:
            dst = slab.narrow(0, offset, b.numel()).view_as(b)
            if existing is None:
                copies.append((dst,b))
            e.blob = dst
            offset += b.numel()
        (self.gpu if gpu else self.ram)[i] = slab
        if background:
            if self._worker is None:
                self._worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="AmaL2")
            self._pending[i] = (self._worker.submit(self.disk.fill,i,slab) if self.disk
                                else self._worker.submit(self._copy,copies))
        elif existing is None:
            if self.disk:
                self.disk.fill(i,slab)
            else:
                self._copy(copies)

        if gpu and len(self.gpu) % 4 == 0:
            self.publish("filling")

    def _report_host(self, phase):
        if not self.log_stats:
            return
        mem = psutil.Process().memory_info()
        pool = list(self.parked.values())
        active = list(self.ram.values())
        pinned = sum(s.numel() for s in active+pool if getattr(getattr(s,"_host_region",None),"registered",False))
        logger.info("[Z-AmaFloat] %s GiB RSS=%.2f private=%.2f available=%.2f active_L2=%.2f pending_subset=%.2f parked=%.2f registered_subset=%.2f ring=%.2f",
            phase,mem.rss/G,getattr(mem,"private",0)/G,psutil.virtual_memory().available/G,
            self._ram_bytes()/G,sum(self.sizes[i] for i,f in self._pending.items() if not f.done())/G,
            sum(s.numel() for s in pool)/G,pinned/G,sum(s.numel() for s,_ in self.ring.slots.values())/G)

    def _protect_host(self, measure, reserve):
        # Planning runs before any layer can read these views. Drain the
        # reader and the device before downgrading a registered slab in place.
        if measure() >= reserve:
            return
        self._pageable = True
        torch.cuda.synchronize(self.cm.device)
        for i in reversed(self.ram):
            region = getattr(self.ram[i], "_host_region", None)
            if region and region.registered:
                self._wait(i)
                region.unregister()
                if measure() >= reserve:
                    break
        self._report_host("registration pressure")

    def _gpu_bytes(self):
        return sum(int(s.numel()) for s in self.gpu.values())

    def _ram_bytes(self):
        return sum(int(s.numel()) for s in self.ram.values())

    def _demote_l1(self, ids, parked):
        for i in ids:
            if i in parked or i not in self._adopted or self._adopted[i]!=self.gpu[i].data_ptr():
                continue
            size=self.gpu[i].numel()
            floor = max(12*G, self.ram_floor, sch._idle_target_gib()*G)
            if self.ram_gb != 0 or psutil.virtual_memory().available < floor + size:
                continue
            t=time.perf_counter()
            try:
                slab=host_buffer(size,pin=False)
            except (MemoryError, RuntimeError, OSError):
                logger.warning("[Z-AmaFloat] L1 transfer allocation failed, using normal L2 plan")
                continue
            slab.copy_(self.gpu[i],non_blocking=False)
            parked[i]=slab
            self._moved[i]=slab.data_ptr()
            logger.info("[Z-AmaFloat] L1 to L2 block=%d bytes=%d time=%.3fs", i, size, time.perf_counter()-t)

    def _release_gpu(self, ids):
        for i in ids:
            if i in self.gpu:
                self._adopted.pop(i,None)
                for e,b in self.blocks[i]:
                    e.blob = b
                del self.gpu[i]
        if ids:
            gc.collect()

    def _free_ram(self, ids):
        for i in ids:
            self._wait(i)
            if i in self.ram:
                for e,b in self.blocks[i]:
                    e.blob = b
                del self.ram[i]
        if ids:
            gc.collect()

    # ------------------------------------------------------------------
    # ComfyUI callback attachment (Cinfba ON_PRE_RUN / ON_CLEANUP / ON_DETACH)
    # ------------------------------------------------------------------

    def attach(self, patcher):
        """Install authoritative pre-run / cleanup / detach callbacks.

        AmaFloat's own backend callbacks are registered first (in loader), so
        these run after them and observe the final post-handoff state.
        """
        self.patcher = patcher
        try:
            from comfy.patcher_extension import CallbacksMP
        except ImportError:
            return
        self._attached = True
        def on_pre_run(mp):
            previous = self.cm.zcache
            if previous is not self:
                if previous is not None:
                    previous.restore()
                    previous.take(None, force=True)
                self.cm.zcache = self
            self.patcher = mp
            prompt = sch.current_prompt_id.get()
            token = (prompt, self.pass_count)
            if self.cm.on_gpu and self._state.get("_plan_token") == token:
                return
            self.onload(pre_run=True)

        def on_cleanup(mp):
            if self.cm.zcache is not self:
                return
            self._on_cleanup()

        def on_detach(mp, *args, **kw):
            if self.cm.zcache is not self:
                return
            self.ring.clear()
            self._stop_monitor()
            sch._free_l2_on_detach(self)
            self.publish("detach")

        for ctype, fn in ((CallbacksMP.ON_PRE_RUN, on_pre_run),
                          (CallbacksMP.ON_CLEANUP, on_cleanup),
                          (CallbacksMP.ON_DETACH, on_detach)):
            patcher.remove_callbacks_with_key(ctype, CB_KEY)
            patcher.add_callback_with_key(ctype, CB_KEY, fn)
        snapshot(self, "plugin_attached")

    def _finish_resident(self):
        path = getattr(self, "_resident_path", None)
        if path is not None:
            self._resident_path = None
            path.finish(self.pass_count)

    def _stop_monitor(self):
        self._finish_resident()
        if getattr(self,"_count_partial",False):
            logger.info("[P11] pass=%d hits=%d resident_read_bytes=%d",self.pass_count,self._projection_hits,self._projection_bytes)
            self._count_partial=False
        if getattr(self, "_grouped16", None):
            from .profile16 import restore
            restore(self._grouped16)
        monitor, self._monitor = self._monitor, None
        if monitor is None:
            return
        demand = monitor.finish()
        if monitor.stage == 1:
            self._first_demand = demand
        if self._profile_key:
            self._observed[self._profile_key] = max(demand, self._observed.get(self._profile_key, 0.0))

    def _on_cleanup(self):
        self._stop_monitor()
        self._finish()
        self.ring.clear()
        self._state.pop("_plan_token",None)
        torch.cuda.synchronize(self.cm.device)
        self._audit_l2("cleanup_input", self.ram)
        sch._trim_idle_l2(self, psutil.virtual_memory().available)
        self._audit_l2("cleanup_output", self.ram)
        # Cleanup can occur without a subsequent detach. Do not leave
        # registered host pages waiting for a later prompt or a VAE load.
        if self.free_vram_after_sampling:
            # If AmaFloat's outer on_cleanup already ran offload(), the L1 prefix was
            # parked there before restore() cleared self.gpu; keep that _held intact.
            if self._held is None:
                with self.guard:
                    l1_reuse.discard_locked(self)
                try:
                    reserve = l1_reuse.park(self) if l1_reuse.eligible(self) else None
                    cross = bool(self.prompt and self.prompt == sch.current_prompt_id.get()
                                 and self._cross_enabled())
                    self.restore(park=cross or bool(self.prompt and self.pass_count == 1), cross=cross)
                    if reserve is not None:
                        l1_reuse.recheck(self, reserve)
                except BaseException:
                    with self.guard:
                        l1_reuse.discard_locked(self)
                    raise
        else:
            for slab in self.ram.values():
                region = getattr(slab, "_host_region", None)
                if region:
                    region.unregister()
        snapshot(self, "cleanup")
        self._report_host("cleanup")
        self.publish("cleanup")

    # ------------------------------------------------------------------
    # Main entry points (cm.onload / cm.offload)
    # ------------------------------------------------------------------

    def offload(self):
        self._stop_monitor()
        park = bool(self.prompt and self.prompt == sch.current_prompt_id.get()
                    and self.pass_count == 1)
        reserve = None
        if park and self.free_vram_after_sampling:
            # AmaFloat's outer on_cleanup runs before the L3 on_cleanup and calls
            # offload() first. Park the L1 prefix before restore() clears self.gpu.
            with self.guard:
                l1_reuse.discard_locked(self)
            try:
                reserve = l1_reuse.park(self) if l1_reuse.eligible(self) else None
            except BaseException:
                with self.guard:
                    l1_reuse.discard_locked(self)
                raise
        cross = bool(self.prompt and self.prompt == sch.current_prompt_id.get()
                     and self._cross_enabled())
        self.restore(park or cross, cross=cross)
        if reserve is not None:
            l1_reuse.recheck(self, reserve)
        if not (park or cross) and sch.current_prompt_id.get() is not None:
            self.take(None, force=True)
        self.unload()
        snapshot(self, "offloaded")
        self._report_host("offload")
        self.publish("offload")

    def onload(self,pre_run=False):
        if self._attached and not pre_run:
            self._state.pop("_plan_token",None)
            snapshot(self, "attached_before")
            self.load()
            snapshot(self, "attached_after")
            return
        t = time.perf_counter()
        prompt = sch.current_prompt_id.get()
        # Park leftover L2 from the previous pass even if offload() was skipped.
        self.restore(bool(prompt and self.prompt == prompt and self.pass_count == 1))
        self._stop_monitor()
        parked = self.take(prompt)
        self.pass_count = self.pass_count + 1 if prompt and prompt == self.prompt else 1
        self.prompt = prompt
        if self.pass_count == 1:
            self._first_demand = 0.0
        snapshot(self, "before_load")
        if not self._attached or not self.cm.on_gpu:
            self.load()
            snapshot(self, "after_load")
        else:
            snapshot(self, "already_loaded")
        try:
            if self.pass_count == 1 and getattr(self,"_next_token",None) is not None and self._held:
                from .profile32 import adopt_next
                self._adopted = adopt_next(self)
            else:
                self._adopted = l1_reuse.adopt(self)
            self._moved = {}
            host = {i:id(b) for i,b in parked.items()}
            self.plan(parked)
            direct = os.getenv("AMAF_L1_DIRECT","1") == "1"
            timing = os.getenv("AMAF_L1_TIMING","0") == "1"
            if (direct or timing) and self.gpu and (not self._partial or self._p10()):
                from .resident import ResidentPath
                try:
                    self._resident_path = ResidentPath(self.cm,self.blocks,self.gpu,direct,timing)
                except (AttributeError, TypeError, ValueError, IndexError, torch.cuda.OutOfMemoryError) as err:
                    logger.warning("[Z-AmaFloat] L1 descriptor setup skipped: %s", err)
            logger.info("[Z-AmaFloat] reuse pass=%d same_gpu=%d same_ram=%d moved=%d",
                        self.pass_count,
                        sum(i in self._adopted and self._adopted[i]==b.data_ptr() for i,b in self.gpu.items()),
                        sum(host.get(i)==id(b) for i,b in self.ram.items()),
                        sum(i in self._moved and self._moved[i]==b.data_ptr() for i,b in self.ram.items()))
            second = sch._second_pass(prompt, self._state)
            self.publish("filling" if self._pending else "active")
            self._report_host("sampling_ready")
            self._state["_plan_token"] = (prompt, self.pass_count)
            logging.info("Z-AmaFloat pass=%d second=%d setup=%.3fs L1=%d L2=%d mmap=%d",
                         self.pass_count, int(second), time.perf_counter() - t,
                         len(self.gpu), len(self.ram), len(self.blocks) - len(self.gpu) - len(self.ram))
            torch.cuda.synchronize(self.cm.device)
            snapshot(self, "sampling_ready")
            if self._attached and self.cm.device.type == "cuda" and torch.cuda.is_initialized():
                self._monitor = activation.PassMonitor(self.cm.device,self.pass_count,self.log_stats)
        except BaseException:
            if getattr(self, "_grouped16", None):
                self._stop_monitor()
            self.restore()
            self.unload()
            snapshot(self, "failed_offload")
            raise

    def plan(self, parked):
        """One authoritative three-tier plan for the current run (ON_PRE_RUN)."""
        self._partial.clear()
        dev = self.cm.device
        sizes = self.sizes
        n = len(sizes)
        patcher = self.patcher or (getattr(self.cm, "_comfy_patcher", None) and self.cm._comfy_patcher())
        is_cuda = getattr(dev, "type", None) == "cuda"
        self.vram_tier = sch.detect_vram_tier(sch._hardware_vram_bytes(dev) / G) if is_cuda else ""
        is_16g = self.vram_tier == "16g"
        h3_auto = bool(self.dynamic and self.capacity_auto and self.ram_gb == 0)
        self.profile = sch._resolve_profile(dev, h3_auto)
        profile = self.profile
        mode = sch._resolve_system_ram_mode_safe(self.system_ram_mode)

        self._profile_key = None
        small = None
        self._small768=False
        board_delta = 0
        intermediate_board_gate = False
        hd32 = False
        hd16_plan = None
        if self.vram_headroom_gb > 0:
            effective_headroom = self.vram_headroom_gb
        else:
            resolved_headroom = sch._resolve_cinfba_auto_headroom_gb(
                "tiered:AmaFloat", is_16g=is_16g, tier=self.vram_tier)
            effective_headroom = sch._auto_plan_vram(
                patcher, "minimaxh3model", resolved_headroom, "tiered:AmaFloat",
                capacity_auto=self.capacity_auto,
                bounded_cooperative=bool(self.cooperative and self.dynamic),
                unload_confirmed=not self.cooperative and self.unload_te and self.unload_vae,
            )

        if is_cuda and self.dynamic and self.cooperative:
            sch._settle_vram(patcher, dev, self.log_stats)
            sch._reclaim_before_sampling(patcher, patcher, dev,
                                         self.unload_te, self.unload_vae, self.log_stats)

        if self.dynamic and not self.vram_headroom_gb and is_cuda:
            duration, mp = sch._current_prompt_shape()
            if getattr(self, "duration_seconds", 0) > 0:
                duration = self.duration_seconds
                mp = mp or 1.032192
            reduced = l1_reuse.active_split(self, reduced=True)
            stage = self.pass_count
            if duration and mp:
                self._profile_key = (str(dev), duration, mp, stage, reduced)
            observed = self._observed.get(self._profile_key, 0.0)
            base = effective_headroom
            effective_headroom = max(observed, activation.predict(
                base, duration, mp, stage, reduced, self._first_demand))
            if self._local32() and stage in (1,2):
                from . import profile32
                hd32 = profile32.is_hd(mp)
                predict32 = profile32.hd_predict if hd32 else profile32.predict
                physical, increment = predict32(duration, stage)
                raw = torch.cuda.mem_get_info(dev)[0]
                board = profile32.board_free(dev)
                effective_headroom = max(observed, physical)
                if hd32 and board is not None:
                    # Neither indication alone is sufficient on WDDM. guarded()
                    # intersects raw CUDA free with the board budget at each gate.
                    effective_headroom = max(observed, increment)
                    board_delta = max(0,round((physical-effective_headroom)*G))
                    logger.info("[P9] native HD stage=%d board_free=%.3f cuda_free=%.3f",
                                stage, board/G, raw/G)
                elif board is not None and board-raw >= physical*G:
                    effective_headroom = max(observed,increment)
                    board_delta = max(0,round((physical-effective_headroom)*G))
                elif stage == 2 and board is not None and self.gpu:
                    # With inherited slabs WDDM can report a flat CUDA budget
                    # even as resident slabs are released. Enforce both gates.
                    effective_headroom = max(observed,physical-0.5)
                    board_delta = max(0,round((physical-effective_headroom)*G))
                logger.info("[Dev32] physical=%.2f cuda=%.2f delta=%.2f GiB before shared margin",
                            physical,effective_headroom,board_delta/G)
            elif (self.vram_tier == "32g" and h3_auto and reduced and stage in (1, 2)
                  and self.system_ram_mode == "auto" and self.l2_max == 0
                  and duration and 5 <= duration <= 362/24 and mp
                  and 1.032193 < mp < 2.088959 and 60*G <= psutil.virtual_memory().total <= 68*G):
                # When the CUDA allocation budget cannot cover a physical
                # estimate, apply the HD dual gate. Keep the full physical
                # requirement and the shared margin on the board.
                from . import profile32
                raw = torch.cuda.mem_get_info(dev)[0]
                board = profile32.board_free(dev)
                physical = effective_headroom
                if board is not None and raw < (physical + self.peak_free_vram_gb)*G <= board:
                    _, increment = profile32.hd_predict(duration, stage)
                    effective_headroom = min(physical, max(observed, increment))
                    board_delta = max(0, round((physical-effective_headroom)*G))
                    intermediate_board_gate = board_delta > 0
                    logger.info("[L2-shape] dual gate board=%.3f cuda=%.3f physical=%.3f incremental=%.3f",
                                board/G, raw/G, physical, effective_headroom)
            if profile and self.capacity_auto and self.system_ram_mode=="auto" and self.ram_gb==0 and self.vram_tier in ("12g","24g"):
                from .profiles768 import policy,available as read_board
                small=policy(self.vram_tier,duration,mp,stage,reduced)
                if small:
                    physical,increment,host_floor,guard=small
                    self._small768=True
                    audit12 = self.vram_tier == "12g" and os.getenv("TEST_ZAMAF_VRAM_AUDIT") == "1"
                    def board_available(device, capacity, margin):
                        for attempt in range(2):
                            try:
                                result = read_board(device, capacity, margin)
                            except Exception as exc:
                                logger.warning("[Z-AmaFloat][GATE12] board read failed: %s", exc)
                                result = None
                            if result is not None:
                                return result
                        logger.error("[Z-AmaFloat][GATE12] board_unavailable pass=%d", self.pass_count)
                        raise RuntimeError(f"{capacity}G sampling stopped: board usage unavailable after two reads")
                    board=board_available(dev,profile.capacity,guard)
                    effective_headroom=max(observed,physical if board is None else increment)
                    board_delta=max(0,round((physical-effective_headroom)*G))
                    logger.info("[768] tier=%s stage=%d physical=%.3f cuda=%.3f host=%.1f",self.vram_tier,stage,physical,effective_headroom,host_floor)
            if is_16g and duration and mp:
                from .profile16 import install, predict16
                self._grouped16 = install(self.cm.root) if duration * mp > 18 else []
                effective_headroom = max(observed, predict16(duration, mp, stage, reduced, self._first_demand, bool(self._grouped16)))
                if (self._grouped16 and h3_auto and self.cooperative and self.disk
                        and self.system_ram_mode == "auto" and self.l2_max == 0
                        and not self.l1_max and self.n_buffers == 4
                        and 60*G <= psutil.virtual_memory().total <= 68*G):
                    from .profile16 import hd15_plan
                    hd16_plan = hd15_plan(duration, mp, stage, reduced)
                    if hd16_plan:
                        effective_headroom = max(observed, hd16_plan[1])
                        logger.info("[HD16] stage=%d L1_cap=%d activation=%.2f host=%.2f",
                                    stage, hd16_plan[0], effective_headroom, hd16_plan[2])
            logger.info("[Z-AmaFloat] activation pass=%d reduced_path=%s duration=%s mp=%s base=%.2f first=%.2f observed=%.2f predicted=%.2f GiB",
                        stage,reduced,duration,mp,base,self._first_demand,observed,effective_headroom)
        headroom_b = int(effective_headroom * G)
        target_b = round(self.peak_free_vram_gb * G)
        estimated = headroom_b
        reserve_b = sch.peak_reserve(estimated, target_b)
        if self.log_stats:
            logger.info("[Z-AmaFloat] pass=%d peak estimate=%.2f GiB shared_margin=%.2f GiB preflight=%.2f GiB mode=%s",
                        self.pass_count,estimated/G,target_b/G,reserve_b/G,
                        "manual" if self.vram_headroom_gb else "auto")
        eff_headroom_b = reserve_b

        # AmaFloat owns staging + decoded scratch: measured after self.load().
        decode_b = sch.unallocated_decode(self.cm) if is_cuda else 0


        gpu_bytes = self._gpu_bytes()
        vram_free_b = (sch._usable_vram_bytes(patcher, dev, self, "pre_run" if self.log_stats else None)
                       + gpu_bytes) if is_cuda else 0
        if self.dynamic and self.cooperative and is_cuda:
            vram_free_b = sch._request_l1_space(
                patcher, patcher, dev, self, vram_free_b, reserve_b, self.l1_max,
                self.unload_te, self.unload_vae, 0)

        # --- Unified peak activation-budget L1 (12g/16g/24g; 32g untouched) ---
        cfg_act = sch._R4_ACT_BUDGET_CFG.get(self.vram_tier) if self.dynamic and os.getenv("L3_ACT_BUDGET","1").strip().lower() not in ("0","false","no","off") else None
        if small or (is_16g and self.dynamic and not self.vram_headroom_gb and self._profile_key):
            cfg_act = None  # estimate already includes the stage and shape
        act_l1_cap = hd16_plan[0] if hd16_plan else n
        if cfg_act:
            try:
                dur, mp = sch._current_prompt_shape()
                if getattr(self, "duration_seconds", 0) > 0:
                    dur, mp = self.duration_seconds, mp or 1.032192
                if dur is not None:
                    t_eff = float(dur) * (float(mp or 0.9) / 0.9)
                    act_gib = (sch._r4_activation_gib(t_eff, cfg_act["act_scale"])
                               + (float(cfg_act["second_pass_extra_gib"]) if self.pass_count > 1 or not l1_reuse.active_split(self, reduced=True) else 0.0))
                    tier_up = self.vram_tier.upper()
                    target_free_b = target_b
                    max_step = int(os.environ.get("L3_%s_ACT_MAX_STEP" % tier_up, cfg_act["max_step"]))
                    avail_b = vram_free_b
                    budget_l1 = sch._fit_variable(sizes, avail_b - int(act_gib * G) - target_free_b)
                    if self.l1_max > 0:
                        budget_l1 = min(budget_l1, self.l1_max)
                    act_l1_cap = min(budget_l1, len(self.gpu) + max_step)
                    eff_headroom_b = max(0, avail_b - sch._bytes_variable(sizes, act_l1_cap)
                                         - int(0.1 * max(sizes)))
                    logger.info("[Z-AmaFloat] %s activation-budget L1 schedule: t_eff=%.2fs act=%.2fGiB "
                                "target_free=%.1fGiB L1 %d->%d",
                                self.vram_tier, t_eff, act_gib, target_free_b / G,
                                len(self.gpu), act_l1_cap)
            except Exception as exc:
                logger.warning("[Z-AmaFloat] activation-budget schedule skipped: %s", exc)

        def guarded(value, final_check=False):
            if small:
                board=board_available(dev,profile.capacity,guard)
                if audit12 and final_check:
                    cuda_gap = eff_headroom_b - value
                    board_gap = eff_headroom_b + board_delta + decode_b - board
                    logger.info("[Z-AmaFloat][GATE12] pass=%d l1=%d cuda_gap_bytes=%d board_gap_bytes=%d",
                                self.pass_count, len(self.gpu), cuda_gap, board_gap)
                return max(0,min(value,(value if board is None else board)-board_delta-decode_b))
            if not board_delta:
                return value
            board = profile32.board_free(dev)
            if intermediate_board_gate and board is None:
                # Without independent telemetry revert to the full CUDA gate.
                return max(0, value - board_delta)
            return max(0,min(value,(value if board is None else board)-board_delta-decode_b))
        if small or board_delta:
            vram_free_b = guarded(vram_free_b-gpu_bytes)+gpu_bytes
        # --- L1: fit variable blocks above headroom + safety + ring ---
        eff_headroom_b = max(eff_headroom_b, reserve_b)
        l1_budget = vram_free_b - eff_headroom_b
        l1_target = sch._fit_variable(sizes, l1_budget)
        if self.l1_max > 0:
            l1_target = min(l1_target, self.l1_max)
        l1_target = min(l1_target, act_l1_cap)
        # Preserve resident slab-id set; never evict/re-adopt just to rebuild a prefix.
        keep = [i for i in range(min(l1_target, n)) if i in self.gpu]
        for i in sorted(self.gpu):
            if len(keep) >= min(l1_target, len(self.gpu)):
                break
            if i not in keep:
                keep.append(i)
        keep = sorted(set(keep))
        victims=[i for i in self.gpu if i not in keep]
        self._demote_l1(victims,parked)
        self._release_gpu(victims)
        def load_resident(i):
            reuse16 = (is_16g and self.pass_count == 2 and self.dynamic
                       and os.getenv("AMAF_L2_REUSE","1") == "1")
            if (self._local32() or refill24 or reuse16) and i in parked and i not in self.ram:
                device_slab = parked[i].to(dev, non_blocking=False)
                self.fill(i, True, device_slab)
                logger.info("[StrataRing] L2 to L1 block=%d",i)
            else:
                self.fill(i, True)

        refill24 = bool(small and self.vram_tier=="24g" and board_delta and self.disk)
        if refill24:
            from . import profile32
        parallel = bool(board_delta and (self._local32() or refill24) and self.disk and self.pass_count==1)
        pool = ThreadPoolExecutor(max_workers=3,thread_name_prefix="Dev32Read") if parallel else None
        if parallel:
            read_worker = profile32.read_one
            if self._p10() and os.getenv("AMAF_768_PIPELINE","0")=="1" and psutil.virtual_memory().available>13*G:
                from .pipeline768 import read_async
                read_worker = read_async
                logger.info("[P12] async double buffer enabled")
        pending32 = []
        def drain_one():
            idx,job = pending32.pop(0)
            if not job.result():
                raise RuntimeError("Dev32 unverified resident block")
            self.disk.verified.add(idx)
        def stage(i):
            if not parallel or i in parked:
                return load_resident(i)
            if len(pending32) >= 3:
                drain_one()
            slab = torch.empty(self.sizes[i],dtype=torch.uint8,device=dev)
            self.fill(i,True,slab)
            extra = () if read_worker is profile32.read_one else (torch.cuda.current_stream(dev).record_event(),)
            pending32.append((i,pool.submit(read_worker,self.disk,i,slab,*extra)))
        try:
            for i in range(n):
                if i < l1_target and i not in self.gpu:
                    stage(i)
            # Recheck before L2 admission, never grow after the final gate.
            if refill24 or (board_delta and self._local32() and self.disk):
                # Leave room for the next pass, including the latent transition.
                cap=min(n,act_l1_cap,self.l1_max if self.l1_max>0 else n)
                cushion = 384 << 20
                if self.pass_count == 1:
                    if refill24:
                        full2 = policy(self.vram_tier,duration,mp,2,reduced)[0]
                    else:
                        full2,_ = predict32(duration,2)
                    transition = 0.5 if hd32 else 0.75
                    cushion += round((max(0.,full2-physical)+transition)*G)
                for i in range(n):
                    if len(self.gpu)>=cap:
                        break
                    if i in self.gpu or i in self.ram:
                        continue
                    torch.cuda.synchronize(dev)
                    raw=min(torch.cuda.mem_get_info(dev)[0]-decode_b,
                            sch._usable_vram_bytes(patcher,dev,self))
                    if hd32:
                        # The transition allowance is physical, not a second
                        # charge against the unrelated CUDA allocator limit.
                        free_board = profile32.board_free(dev)
                        if (free_board is None or
                                free_board-decode_b < board_delta+eff_headroom_b+sizes[i]+cushion or
                                raw < eff_headroom_b+sizes[i]+(384 << 20)):
                            break
                    elif guarded(raw) < eff_headroom_b+sizes[i]+cushion:
                        break
                    try:
                        stage(i)
                    except torch.cuda.OutOfMemoryError:
                        self._release_gpu([i])
                        torch.cuda.empty_cache()
                        break
                logger.info("[Dev32] pre-L2 L1 initial=%d filled=%d",l1_target,len(self.gpu))
            while pending32:
                drain_one()
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        # No L1 views are consumed by sampling before all reads complete.
        # Trim if live measurements show the budget was overestimated.
        if is_cuda:
            def refreshed_free():
                if board_delta:
                    torch.cuda.synchronize(dev)
                    with torch.cuda.device(dev):
                        torch.cuda.empty_cache()
                return sch._usable_vram_bytes(patcher,dev,self)
            free_now = refreshed_free()
            while self.gpu and guarded(free_now) < eff_headroom_b:
                victim = max(self.gpu)
                self._demote_l1([victim],parked)
                self._release_gpu([victim])
                free_now = refreshed_free()

        # Never buy additional L1 blocks with the fallback allowance.
        if is_cuda and small and self.vram_tier == "12g" and not self.gpu and not self._partial:
            from .profiles768 import zero_l1_floor, WARN12
            room = guarded(min(max(0,torch.cuda.mem_get_info(dev)[0]-decode_b),free_now))
            new_floor = zero_l1_floor(self.vram_tier, eff_headroom_b, target_b,
                                      estimated, len(self.gpu), room)
            if new_floor < eff_headroom_b:
                eff_headroom_b = new_floor
                margin = new_floor - estimated
                logger.warning("[Z-AmaFloat][12G] zero L1 margin=%.3f GiB low_margin=%s",
                               margin/G, margin < WARN12)

        # Skip new disk fills only for a cold, zero-residency 12G audit.
        # A parked/registered slab may still release memory during adoption.
        if (is_cuda and small and audit12 and self.disk and not self.gpu
                and not self.ram and not parked and not self._pending and not self._held):
            for attempt in (1, 2):
                if attempt == 2:
                    time.sleep(0.25)
                torch.cuda.synchronize(dev)
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()
                available = sch._usable_vram_bytes(patcher, dev, self)
                early = guarded(available, final_check=True)
                logger.info("[Z-AmaFloat][PRE-L2] pass=%d attempt=%d usable=%.4f floor=%.4f GiB",
                            self.pass_count, attempt, early/G, eff_headroom_b/G)
                if early >= eff_headroom_b:
                    break
            else:
                raise RuntimeError(
                    f"Z-AmaFloat: pre-L2 zero-residency gate stopped pass {self.pass_count}, "
                    f"usable {early/G:.4f} GiB below floor {eff_headroom_b/G:.4f} GiB")

        # --- L2: one-shot ACTIVE + PARKED + NEW slab-set plan ---
        initial_cap, final_cap = sch._resolve_l2_cap(dev, profile, self.l2_max,
                                                     h3_auto, self.vram_tier)
        if self.dynamic and self.l2_max == 0:
            initial_cap = final_cap = n
        available_ram = psutil.virtual_memory().available
        second_ring_floor = None
        ram_floor_b = (profile.ram_floor_gib if profile else 12) * G
        if small:
            ram_floor_b=max(ram_floor_b,round(host_floor*G))
            if self.vram_tier in ("12g","24g"):
                second_ring_floor=8*G
                if self.vram_tier=="12g":
                    ram_floor_b+=max(sizes)*self.n_buffers
                self._audit_l2("admission_input", parked)
                if (self.pass_count == 2 and self.disk
                        and self.l2_max == 0):
                    if audit12:
                        compare_l2(self, sch, sizes, parked, available_ram,
                                   max(ram_floor_b, int(available_ram * .20)), final_cap)
                    if 60*G <= psutil.virtual_memory().total <= 68*G:
                        from .profiles768 import second_ram
                        # Retain the full ring budget even if L1 later shrinks.
                        old_floor = ram_floor_b
                        second_ring_floor = second_ram(self.vram_tier)
                        missing = set(range(n)) - self.gpu.keys() - self.ram.keys() - parked.keys()
                        cost = sum(sch._cost(sizes, i) for i in missing)
                        ring = max(sizes)*self.n_buffers
                        if self.vram_tier=="24g" and available_ram >= max(
                                second_ring_floor, int(available_ram*.20)) + cost:
                            ring = 0
                        ram_floor_b = max(second_ring_floor + ring,
                                          int(available_ram * .20))
                        logger.info("[Z-AmaFloat][L2-6G] admission %.3f -> %.3f GiB "
                                    "available=%.3f target=6 GiB ring_floor=%.3f GiB",
                                    old_floor/G, ram_floor_b/G, available_ram/G,second_ring_floor/G)
                deficit=ram_floor_b-available_ram
                for idx in sorted(parked,reverse=True):
                    if deficit<=0:
                        break
                    deficit-=parked.pop(idx).numel()
                self._audit_l2("admission_output", parked)
                available_ram=psutil.virtual_memory().available
        if self.vram_tier in ("12g", "16g"):
            ram_floor_b = max(ram_floor_b, int(available_ram * 0.20))
        if is_16g and self.dynamic and self.ram_gb == 0:
            # Allow for host workspace during sampling, after L2 admission.
            # Workspace grows with token area (host staging in the 16 GiB grouped
            # path): 13 s @1344x768 measures ~4.5 GiB pass 1 / ~7.5 GiB pass 2,
            # 13 s @1536x832 measures ~7.1 GiB in pass 1. Scale it quadratically
            # so 6 GiB of system RAM stays free after the workspace.
            _dur, _mp = sch._current_prompt_shape()
            _big = bool(_mp and _mp > 1.032192)
            _scale = (_mp / 1.032192) ** 2 if _big else 1.0
            _ws = (4.5 if self.pass_count == 1 else 7.5) * _scale
            _keep = 6.5 if _big else 6.0  # 0.5 GiB headroom for shapes above 1344x768
            ram_floor_b = max(ram_floor_b, int((_keep + _ws) * G))
            if getattr(self, "_grouped16", None):
                host_gib = hd16_plan[2] if hd16_plan else (14 if self.pass_count == 1 else 18)
                ram_floor_b = max(ram_floor_b, round(host_gib * G))
            elif (self.pass_count == 2 and self.system_ram_mode == "auto"
                  and self.capacity_auto and self.l2_max == 0 and self.disk
                  and self._profile_key and self._profile_key[4]
                  and abs(self._profile_key[2]-1.032192)<1e-6
                  and 15*G <= torch.cuda.get_device_properties(dev).total_memory <= 17*G
                  and 60*G <= psutil.virtual_memory().total <= 68*G
                  and os.getenv("AMAF_L2_REUSE","1") == "1"):
                from .profile16 import second_pass_ram
                old_floor = ram_floor_b
                missing = set(range(n)) - self.gpu.keys() - self.ram.keys() - parked.keys()
                missing_cost = sum(sch._cost(sizes, i) for i in missing)
                ram_floor_b, second_ring_floor = second_pass_ram(
                    available_ram, missing_cost, max(sizes), self.n_buffers)
                logger.info("[Z-AmaFloat] L2 admission %.3f -> %.3f GiB parked=%d "
                            "missing=%.3f GiB ring=%.3f GiB target=6 GiB workspace=0.75 GiB",
                            old_floor/G, ram_floor_b/G, len(parked), missing_cost/G,
                            (ram_floor_b-second_ring_floor)/G)
            # Reclaim idle slabs before adoption, without double charging them.
            deficit = ram_floor_b - available_ram
            for idx in sorted(parked, reverse=True):
                if deficit <= 0:
                    break
                deficit -= parked.pop(idx).numel()
            available_ram = psutil.virtual_memory().available
        if self._local32() and self.pass_count == 1:
            from .profile32 import FIRST_RAM
            ram_floor_b = max(ram_floor_b,int(FIRST_RAM*G))
            second_ring_floor = 8*G
            if hd32 and self.disk:
                missing = set(range(n)) - self.gpu.keys() - self.ram.keys() - parked.keys()
                cost = sum(sch._cost(sizes,i) for i in missing)
                ram_floor_b = profile32.hd_admission(available_ram,cost,ram_floor_b)
                logger.info("[P9] RAM available=%.3f missing=%.3f admission=%.3f GiB",
                            available_ram/G, cost/G, ram_floor_b/G)
        if (self._local32() and self.disk and self.pass_count == 2
                and os.getenv("AMAF_L2_REUSE","1") == "1"):
            from .profile32 import second_pass_ram
            missing = set(range(n)) - self.gpu.keys() - self.ram.keys() - parked.keys()
            cost = sum(sch._cost(sizes,i) for i in missing)
            ram_floor_b, second_ring_floor = second_pass_ram(available_ram,cost,max(sizes),self.n_buffers)
            deficit = ram_floor_b - available_ram
            for idx in sorted(parked,reverse=True):
                if deficit <= 0:
                    break
                deficit -= parked.pop(idx).numel()
            available_ram = psutil.virtual_memory().available
            logger.info("[Dev32] second RAM admission %.2f GiB",ram_floor_b/G)
        if (self.vram_tier in ("12g", "16g", "24g", "32g") and self.dynamic and self.ram_gb == 0
                and self.system_ram_mode == "auto" and self.pass_count in (1, 2)
                and self.l2_max == 0 and n):
            from .l2_shape import native_shape, admission, retention_floor
            shape = native_shape(self)
            if shape:
                # A cold 12G pass cannot recover VRAM by demoting any more
                # blocks. Confirm persistent CUDA pressure before filling L2.
                if (self.vram_tier == "12g" and self.disk and not small
                        and not self.vram_headroom_gb and not self.gpu and not self.ram
                        and not parked and not self._pending and not self._held
                        and torch.cuda.mem_get_info(dev)[0] - decode_b < eff_headroom_b):
                    torch.cuda.synchronize(dev)
                    with torch.cuda.device(dev):
                        torch.cuda.empty_cache()
                    free_cuda = max(0, torch.cuda.mem_get_info(dev)[0] - decode_b)
                    if free_cuda < eff_headroom_b:
                        raise RuntimeError(
                            f"Z-AmaFloat 12G: pass {self.pass_count} stopped before L2, "
                            f"usable VRAM {free_cuda/G:.2f} GiB below floor "
                            f"{eff_headroom_b/G:.2f} GiB with L1=0. "
                            "Reduce duration or resolution.")
                # Release duplicate parked copies before counting reusable L2.
                for idx in set(parked).intersection(self.gpu.keys() | self.ram.keys()):
                    parked.pop(idx)
                available_ram = psutil.virtual_memory().available
                minimum = ram_floor_b
                if self.vram_tier in ("12g", "24g"):
                    from .profiles768 import TABLE
                    minimum = max(minimum, round(TABLE[self.vram_tier][2][self.pass_count-1]*G))
                ram_floor_b, ring_floor = admission(self, parked, available_ram, ram_floor_b, *shape)
                keep_floor = retention_floor(self, parked, available_ram, ram_floor_b, minimum, ring_floor)
                for idx in sorted(parked, reverse=True):
                    if psutil.virtual_memory().available >= keep_floor:
                        break
                    # Any eviction breaks coverage. Restore the streaming floor.
                    keep_floor = ram_floor_b
                    parked.pop(idx)
                available_ram = psutil.virtual_memory().available
                # Like the existing 16G path, let L3 use the reserved slots.
                if self.disk:
                    second_ring_floor = ring_floor
        # Reserve host workspace at admission, but allow the bounded L3 ring
        # to spend part of it. Direct mmap would fault every missing slab.
        self.ram_floor = (max(8 * G, int(available_ram * .20))
                          if is_16g and self.dynamic and self.ram_gb == 0 else ram_floor_b)
        if second_ring_floor is not None:
            self.ram_floor = second_ring_floor
        fixed = int(self.ram_gb*G)
        left = max(0,fixed)
        if self.ram_gb < 0:
            parked.clear()
            available_ram = 0
        elif self.ram_gb > 0:
            kept = 0
            for i in sorted(list(parked)):
                if i in self.gpu or sizes[i] > left or (final_cap and kept >= final_cap):
                    parked.pop(i)
                else:
                    left -= sizes[i]
                    kept += 1

        l2_plan = sch._l2_plan_variable(
            sizes, resident_ids=self.gpu, active_ids=self.ram, parked_ids=list(parked),
            available_bytes=available_ram, ram_floor_bytes=ram_floor_b,
            l2_cap=final_cap if final_cap else initial_cap)
        reused = 0
        if psutil.virtual_memory().available < sch.PARK_AVAILABLE_FLOOR:
            parked.clear()
        self._audit_l2("adoption_input", parked)
        def live(final_check=False):
            return guarded(min(max(0,torch.cuda.mem_get_info(dev)[0]-decode_b),
                       sch._usable_vram_bytes(patcher,dev,self)), final_check=final_check)
        self._pageable = False
        if is_cuda:
            self._protect_host(live,eff_headroom_b)
        for i in l2_plan["eligible_parked_ids"]:
            if i in parked:
                self.fill(i, False, parked.pop(i))
                reused += 1
                region = getattr(self.ram[i], "_host_region", None)
                if is_cuda and region and not self._pageable:
                    region.register(sizes[i])
                    if reused % 2 == 0:
                        self._protect_host(live,eff_headroom_b)
        self._audit_l2("not_adopted", parked)
        parked.clear()
        if is_cuda and reused % 2:
            self._protect_host(live,eff_headroom_b)
        bg = self._attached and os.getenv("L3_ASYNC_L2_FILL","1").strip().lower() not in ("0","false","no","off")
        try:
            prefix = max(0,int(os.getenv("L3_ASYNC_L2_PREFIX","2")))
        except ValueError:
            prefix = 2
        # A ready L1/L2 prefix already covers the first consumers. Each
        # asynchronous fill still passes through _wait before its first use.
        if (bg and is_16g and self.disk and self.dynamic
                and "L3_ASYNC_L2_PREFIX" not in os.environ
                and all(k in self.gpu or k in self.ram for k in (0, 1))):
            prefix = 0
            logger.info("[StrataRing] ready prefix, overlap L2 fills pass=%d", self.pass_count)
        for j,i in enumerate(l2_plan["new_ids"]):
            if fixed > 0:
                if sizes[i] > left:
                    continue
                left -= sizes[i]
            if i in self.ram or i in self.gpu:
                continue
            cost = sch._cost(sizes, i)
            if psutil.virtual_memory().available < ram_floor_b + cost:
                break
            self.fill(i,False,background=bg and j>=prefix)
            if is_cuda and ((j+1)%2==0 or j+1==len(l2_plan["new_ids"])):
                self._protect_host(live,eff_headroom_b)
                self.publish("filling")
        logger.info("Z-AmaFloat L2 async queued=%d prefix=%d",len(self._pending),prefix)
        if mode == "32 GB RAM" and psutil.virtual_memory().available < ram_floor_b:
            logger.warning("[Z-AmaFloat] 32 GB RAM mode: available RAM %.2f GiB below floor %.2f GiB",
                           psutil.virtual_memory().available / G, ram_floor_b / G)

        # No late probe growth, including the second pass. CUDA free is
        # authoritative after returning unused allocator pages to the driver.
        if is_cuda:
            def measure():
                torch.cuda.synchronize(dev)
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()
                value = live(final_check=True)
                if self.log_stats:
                    logger.info("[Z-AmaFloat] gate raw=%.2f allocated=%.2f reserved=%.2f decode=%.2f usable=%.2f floor=%.2f GiB",
                        torch.cuda.mem_get_info(dev)[0]/G,torch.cuda.memory_allocated(dev)/G,
                        torch.cuda.memory_reserved(dev)/G,decode_b/G,value/G,eff_headroom_b/G)
                return value
            self._protect_host(measure,eff_headroom_b)
            victims, ready = sch.final_floor(measure,self._release_gpu,self.gpu,sizes,eff_headroom_b)
            if victims:
                self._pageable = True
                for i in reversed(victims):
                    if self.ram_gb < 0 or (final_cap and len(self.ram)>=final_cap):
                        break
                    if fixed>0 and self._ram_bytes()+sizes[i]>fixed:
                        continue
                    if psutil.virtual_memory().available >= ram_floor_b+sch._cost(sizes,i):
                        self.fill(i,False)
                _, ready = sch.final_floor(measure,self._release_gpu,self.gpu,sizes,eff_headroom_b)
            p11 = self._p10() and os.getenv("AMAF_768_PARTIAL","0")=="1"
            if p11 or ((is_16g or self._local32()) and self.dynamic and self.pass_count == 2 and not self.vram_headroom_gb
                    and os.getenv("AMAF_PARTIAL_L1","0") == "1"):
                self._count_partial=p11
                self._projection_hits=self._projection_bytes=0
                from .profile16 import partial_entries
                for idx in sorted(self.ram):
                    if idx in self._pending:
                        continue
                    try:
                        for e in partial_entries(self.blocks[idx], ready-eff_headroom_b):
                            self._partial[id(e)] = e.blob.to(dev)
                    except torch.cuda.OutOfMemoryError:
                        self._partial.clear()
                        torch.cuda.empty_cache()
                    if self._partial and measure() < eff_headroom_b:
                        self._partial.clear()
                        torch.cuda.empty_cache()
                    ready = measure()
                    if ready < eff_headroom_b:
                        raise RuntimeError("Insufficient headroom after partial L1 rollback")
                    logger.info("[Z-AmaFloat] partial L1 projections=%d", len(self._partial))
                    break
            logger.info("[Z-AmaFloat] sampling_ready pass=%d usable=%.2f floor=%.2f GiB",
                        self.pass_count,ready/G,eff_headroom_b/G)
        torch.cuda.synchronize(dev)
        logger.info("[Z-AmaFloat] dynamic tier plan: tier=%s profile=%s headroom=%.2fGiB "
                    "headroom_eff=%.2fGiB reserve=%.2fGiB decode=%.2fGiB | "
                    "L1=%d L2=%d mmap=%d reused=%d L2plan(active=%d parked=%d new=%d limited_by=%s) "
                    "free_ram=%.2fGiB",
                    self.vram_tier or "none", profile.capacity if profile else 0,
                    headroom_b / G, eff_headroom_b / G, reserve_b / G, decode_b / G,
                    len(self.gpu), len(self.ram), n - len(self.gpu) - len(self.ram), reused,
                    len(l2_plan["active_ids"]), len(l2_plan["eligible_parked_ids"]),
                    len(l2_plan["new_ids"]), l2_plan["limited_by"],
                    psutil.virtual_memory().available / G)


