# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Page-backed host buffers. Keep ownership on the buffer shared by all views."""
import ctypes
import logging
import os
import weakref
import torch

log = logging.getLogger("Z-AmaFloat")
if os.name == "nt":
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    kernel.VirtualAlloc.restype = ctypes.c_void_p
    kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
    kernel.VirtualFree.restype = ctypes.c_int


class Region:
    def __init__(self, ptr):
        self.ptr = ptr
        self.registered = False

    def register(self, size):
        if not self.registered:
            code = torch.cuda.cudart().cudaHostRegister(self.ptr, size, 0)
            self.registered = getattr(code, "value", code) == 0
            if not self.registered:
                log.warning("CUDA registration failed (%s), using pageable RAM",code)

    def unregister(self):
        if self.registered:
            result = torch.cuda.cudart().cudaHostUnregister(self.ptr)
            if getattr(result, "value", result) != 0:
                raise RuntimeError(f"cudaHostUnregister failed {result}")
            self.registered = False

    def release(self):
        try:
            self.unregister()
        except Exception:
            log.exception("Retaining host memory after failed CUDA unregister")
            return
        if not kernel.VirtualFree(self.ptr, 0, 0x8000):
            log.error("VirtualFree failed %s", ctypes.get_last_error())


def host_buffer(size, pin=True):
    if os.name != "nt" or not torch.cuda.is_initialized():
        return torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=pin and torch.cuda.is_initialized())
    ptr = kernel.VirtualAlloc(None, size, 0x3000, 4)
    if not ptr:
        raise MemoryError(f"VirtualAlloc failed for {size} bytes")
    region = Region(ptr)
    buf = (ctypes.c_ubyte * size).from_address(ptr)
    weakref.finalize(buf, region.release).atexit = False
    result = torch.frombuffer(buf, dtype=torch.uint8)
    result._host_region = region
    if pin:
        region.register(size)
    return result
