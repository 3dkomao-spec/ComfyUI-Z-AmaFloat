# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Per-pass H3 working set, in GiB. No shared margin in these estimates."""
import logging
import threading
import math
import time
import torch

G = 1 << 30
log = logging.getLogger("Z-AmaFloat")


def predict(base, duration, mp, stage, split, previous=0.0):
    # Keep the established small-shape curve. Beyond the old saturation point
    # use separate slopes for the reduced and full resolution stages.
    if not duration or not mp or mp <= 1.1:
        return base
    excess = duration * mp / 0.9 - 20
    if not math.isfinite(excess) or excess <= 0:
        return base
    # 15 s, 2.089 MP, 0.75x first stage: observed ~13.7 GiB before margin.
    reduced = stage == 1 and split
    # 15 s at 1920x1088: 13.69 / 16.29 GiB measured. Round up in 0.5 GiB
    # steps, before the shared free-memory target. Above the calibration
    # point extrapolate in proportion to the full workload.
    anchor = 15 * 2.08896 / 0.9
    peak = 14.5 if reduced else 17.5
    fraction = min(1.0, excess / (anchor - 20))
    scale = max(1.0, (20 + excess) / anchor)
    demand = (12 + fraction * (peak - 12)) * scale
    if stage == 2 and split and previous > 0:
        demand = max(demand, previous + 3.0 * fraction * scale)
    # Let the existing preflight guard reject impossible shapes instead
    # of clipping high-resolution predictions back to a low static cap.
    return max(base, math.ceil(demand * 2 - 1e-9) / 2)


class PassMonitor:
    def __init__(self, device, stage, verbose):
        self.dev, self.stage, self.verbose = device, stage, verbose
        self.stop = threading.Event()
        self.free0 = self.minimum = torch.cuda.mem_get_info(device)[0]
        self.alloc0 = self.peak = torch.cuda.memory_allocated(device)
        self.max_reserved = torch.cuda.memory_reserved(device)
        self.last = 0
        self.worker = threading.Thread(target=self.run, daemon=True, name="AmaFloatStats")
        self.worker.start()

    def run(self):
        nv = handle = None
        initialized = False
        if self.verbose:
            try:
                import pynvml as nv
                nv.nvmlInit()
                initialized = True
                uuid = getattr(torch.cuda.get_device_properties(self.dev), "uuid", None)
                if uuid:
                    try:
                        handle = nv.nvmlDeviceGetHandleByUUID(str(uuid))
                    except Exception:
                        if nv.nvmlDeviceGetCount() == 1:
                            handle = nv.nvmlDeviceGetHandleByIndex(0)
                elif nv.nvmlDeviceGetCount() == 1:
                    handle = nv.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                log.debug("NVML unavailable", exc_info=True)
        try:
            while not self.stop.is_set():
                free = torch.cuda.mem_get_info(self.dev)[0]
                a = torch.cuda.memory_allocated(self.dev)
                r = torch.cuda.memory_reserved(self.dev)
                self.minimum = min(free, self.minimum)
                self.peak = max(a, self.peak)
                self.max_reserved = max(r, self.max_reserved)
                now = time.monotonic()
                if self.verbose and now - self.last >= 2:
                    self.last = now
                    link = "n/a"
                    if handle is not None:
                        try:
                            rx = nv.nvmlDeviceGetPcieThroughput(handle, nv.NVML_PCIE_UTIL_RX_BYTES)
                            tx = nv.nvmlDeviceGetPcieThroughput(handle, nv.NVML_PCIE_UTIL_TX_BYTES)
                            link = "%.1f/%.1f" % (rx/1000, tx/1000)
                        except Exception:
                            handle = None
                    log.info("[Z-AmaFloat] live pass=%d free=%.3f allocated=%.3f reserved=%.3f unused=%.3f GiB PCIe_RX/TX_MBps=%s",
                             self.stage, free/G, a/G, r/G, max(0,r-a)/G, link)
                self.stop.wait(0.2)
        except Exception:
            log.warning("[Z-AmaFloat] live telemetry stopped",exc_info=True)
        finally:
            if initialized:
                try:
                    nv.nvmlShutdown()
                except Exception:
                    pass

    def finish(self):
        self.stop.set()
        self.worker.join(timeout=1)
        delta = max(self.free0-self.minimum, self.peak-self.alloc0, 0)/G
        log.info("[Z-AmaFloat] measured pass=%d demand=%.3f min_free=%.3f peak_alloc=%.3f peak_reserved=%.3f GiB",
                 self.stage, delta, self.minimum/G, self.peak/G, self.max_reserved/G)
        return delta
