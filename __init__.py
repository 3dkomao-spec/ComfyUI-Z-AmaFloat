# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
__version__ = "1.1.1"
from .tiers import Cache
from .model_blocks import ModelBlocks

WEB_DIRECTORY = "./web"


import logging
import weakref
from typing import Any, Optional
from . import load_audit, encode_cache
logger = logging.getLogger("Z-AmaFloat")
_live = weakref.WeakSet()
encode_cache.install()
load_audit.install_comfy_hooks()


class L3AmaFloat:
    """Three-tier VRAM/RAM/disk offload with direct model reads."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from .bridge import install
        install()
        inputs = {
            "required": {
                "model": ("MODEL", {"tooltip": (
                                                 "Connect the AmaFloat loader output here. Set budget_mb to 0 and host_streaming to off. Apply LoRAs after this node."
                                                 "\n中文简注：连接 AmaFloat 加载器的模型输出。将 budget_mb 设为 0，关闭 host_streaming。LoRA 接在本节点之后。"
                                               )}),
                "peak_free_vram_gb": ("FLOAT", {
                    "default": 1.4, "min": 0.0, "max": 32.0, "step": 0.1,
                    "tooltip": (
                        (
                          "Target free VRAM during sampling. The system and previews share this reserve (default 1.4 GiB). A larger reserve leaves less room for L1. At 0, memory checks still run."
                          "\n中文简注：采样时希望保留的空闲显存，默认 1.4 GiB，由系统和预览共用。调高会减少 L1 可用空间。设为 0 仍检查显存。"
                        )
                    ),
                }),
                "ram_cache_gb": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 120.0,
                        "step": 1.0,
                        "tooltip": (
                            (
                              "L2 cache budget in system RAM. 0 = automatic, -1 = off. A positive value sets the maximum in GiB."
                              "\n中文简注：L2 缓存可占用的系统内存。0 自动，-1 关闭，正数指定上限（GiB）。"
                            )
                        ),
                    },
                ),
                "dynamic_alloc": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            (
                              "On by default. Adjusts how many blocks use VRAM (L1), RAM (L2) and disk (L3) based on available memory. Turn off to skip dynamic planning."
                              "\n中文简注：默认开启。根据可用显存和内存分配 L1 显存块、L2 内存块和 L3 磁盘块。关闭后跳过动态规划。"
                            )
                        ),
                    },
                ),
                "l2_slabs_max": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 999,
                        "step": 1,
                        "tooltip": (
                            (
                              "Maximum blocks kept in system RAM. Only 0 (default) is automatic. A positive value such as 26 allows at most that many blocks."
                              "\n中文简注：L2 内存缓存块数上限。默认 0，只有 0 表示自动。正整数指定上限，例如 26 表示最多缓存 26 块。"
                            )
                        ),
                    },
                ),
                "n_buffers": (
                    "INT",
                    {
                        "default": 4,
                        "min": 3,
                        "max": 16,
                        "step": 1,
                        "tooltip": (
                                     "Number of buffers for reading L3 blocks from disk. Each holds one block in RAM. More buffers use more RAM. Default 4, minimum 3."
                                     "\n中文简注：从磁盘读取 L3 数据时使用的缓冲区数量。每个缓冲区占用一块内存，数量越多，内存占用越高。默认 4，最少 3。"
                                   ),
                    },
                ),
                "free_vram_after_sampling": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                                     "Release L1 blocks after sampling. H3 SelfLift can retain blocks between passes. Set L1_reuse_blocks to -1 to release them after each pass."
                                     "\n中文简注：采样结束后释放 L1 显存块。H3 SelfLift 双采可在两次采样之间保留部分块。将 L1_reuse_blocks 设为 -1 可每次释放。"
                                   ),
                    },
                ),
                "log_stats": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                                     "Off by default. Enable for detailed memory statistics and periodic VRAM and PCIe logs. Memory checks and scheduling stay active when off."
                                     "\n中文简注：默认关闭。开启后显示详细内存统计，并定期输出显存用量和 PCIe 收发速率。关闭不影响显存检查和自动调度。"
                                   ),
                    },
                ),
                "unload_te": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            (
                              "Ask ComfyUI to release text encoder VRAM and RAM before sampling. The next encoding step may reload the model. Turning this off skips the request."
                              "\n中文简注：采样前请求 ComfyUI 释放文本编码器占用的显存和内存。下次编码可能需要重载模型。关闭后本节点跳过该请求。"
                            )
                        ),
                    },
                ),
                "unload_vae": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            (
                              "Ask ComfyUI to release VAE VRAM and RAM before sampling. Decoding may reload the VAE. Turning this off skips the request."
                              "\n中文简注：采样前请求 ComfyUI 释放 VAE 占用的显存和内存。解码时可能需要重载 VAE。关闭后本节点跳过该请求。"
                            )
                        ),
                    },
                ),
                "capacity_auto": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            (
                              "Choose a scheduling profile based on GPU memory (12, 16, 24 or 32 GiB). Manual memory limits still apply."
                              "\n中文简注：按显卡容量自动选择 12、16、24 或 32 GiB 调度档位。手动设置的内存限制仍然生效。"
                            )
                        ),
                    },
                ),
                "l1_slabs_max": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 999,
                        "step": 1,
                        "tooltip": (
                                     "Maximum blocks kept in VRAM. 0 = automatic. A positive value caps the count. Available VRAM may limit it further."
                                     "\n中文简注：L1 显存驻留块数上限。0 自动，正整数指定上限。显存不足时实际块数会更少。"
                                   ),
                    },
                ),
                "cooperative_schedule": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                                     "Before allocating L1, ask ComfyUI to free memory according to the TE and VAE switches. Then check available VRAM again."
                                     "\n中文简注：分配 L1 前，按文本编码器和 VAE 的释放开关请求 ComfyUI 回收内存，再检查可用显存。"
                                   ),
                    },
                ),
            }
        }

        required = inputs["required"]
        ordered = {}
        for key, value in required.items():
            if key == "l2_slabs_max":
                ordered["l1_slabs_max"] = required["l1_slabs_max"]
            if key != "l1_slabs_max":
                ordered[key] = value
        inputs["required"] = ordered
        inputs["optional"] = {}
        inputs["optional"]["l1_reuse_blocks"] = ("INT", {
            "default": 0, "min": -1, "max": 65535, "step": 1,
            "tooltip": (
                         "Limit L1 blocks reused between H3 SelfLift passes. 0 = automatic, -1 = off, positive = maximum count. Requires dynamic allocation and VRAM release after sampling."
                         "\n中文简注：限制 H3 SelfLift 两次采样之间复用的 L1 块数。0 自动，-1 关闭，正整数指定上限。需开启动态分配和采样后释放显存。"
                       )
        })
        inputs["optional"]["vram_headroom_gb"] = ("FLOAT", {
            "default": 0.0, "min": 0.0, "max": 256.0, "step": 0.1,
            "tooltip": (
                         "VRAM budget for sampling, in GiB. 0 estimates each pass separately. A positive value sets the same budget for both passes. VRAM Reserve is added once per pass."
                         "\n中文简注：采样计算所需的显存预算（GiB）。0 为每次采样单独估算，正数为两次采样指定相同预算。每次另加一份 VRAM Reserve 余量。"
                       )
        })
        inputs["optional"]["duration_seconds"] = ("FLOAT", {
            "default": 0.0, "min": 0.0, "max": 150.0, "step": 0.1,
            "tooltip": (
                         "Video duration used for memory planning. 0 reads it from H3. Enter or connect a positive value in seconds to override the estimate without changing the video length."
                         "\n中文简注：用于估算内存需求的视频时长。0 自动读取 H3 时长。可输入或连接正数秒值，仅影响预算，不改变视频长度。"
                       )
        })
        inputs["hidden"] = {"unique_id": "UNIQUE_ID"}
        return inputs

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "model_patches/memory"
    DESCRIPTION = (
        "Three-tier (VRAM/RAM/disk) weight streaming directly from AmaFloat by default. "
        "Keeps as much as possible in VRAM then RAM; only the overflow is read from disk. "
        "Place directly AFTER AmaFloat Load Compressed Model (budget_mb=0) but BEFORE LoraLoader nodes, so the cache holds pure "
        "base weights and any LoRA stacked downstream is patched at run time. "
        "The bottom row shows live block counts.\n"
        "中文简注：节点底部单行显示实时块数，释放后更新驻留数量。"
    )

    def apply(
        self,
        model: Any,
        ram_cache_gb: float = 0.0,
        dynamic_alloc: bool = True,
        l2_slabs_max: int = 0,
        n_buffers: int = 4,
        free_vram_after_sampling: bool = True,
        log_stats: bool = False,
        unload_te: bool = True,
        unload_vae: bool = True,
        capacity_auto: bool = True,
        l1_slabs_max: int = 0,
        cooperative_schedule: bool = True,
        unique_id: Optional[str] = None,
        system_ram_mode: str = "auto",  # ignored legacy API argument
        peak_free_vram_gb: float = 1.4,
        l1_reuse_blocks: int = 0,
        vram_headroom_gb: float = 0.0,
        duration_seconds: float = 0.0,
    ) -> tuple[Any]:
        cm = getattr(getattr(getattr(model, 'model', None), 'diffusion_model', None), '_amafloat', None)
        if cm is None:
            raise ValueError("Connect AmaFloat Load Compressed Model (.amaf.safetensors)")
        if getattr(cm, "_comfy_budget", (None,))[0] != 0:
            raise ValueError("Set budget_mb=0 on the official AmaFloat loader")
        if getattr(cm, "host_buf", None) is not None:
            raise ValueError("Set host_streaming=off on AmaFloat Loader to preserve the file mapping for L3")
        if cm.on_gpu:
            cm.offload()
        if any(e.host is None or e.host.device.type != "cpu" or e.pin for e in cm.entries):
            raise ValueError("Expected file-backed H3 AmaFloat weights with no pinned decoded entries")
        model = model.clone()
        cache = Cache(
            cm, ram_cache_gb=ram_cache_gb, n_buffers=n_buffers,
            dynamic_alloc=dynamic_alloc,
            capacity_auto=capacity_auto,
            cooperative_schedule=cooperative_schedule,
            peak_free_vram_gb=peak_free_vram_gb,
            l1_reuse_blocks=l1_reuse_blocks,
            vram_headroom_gb=vram_headroom_gb,
            l1_slabs_max=l1_slabs_max,
            l2_slabs_max=l2_slabs_max,
            unload_te=unload_te,
            unload_vae=unload_vae,
            free_vram_after_sampling=free_vram_after_sampling,
            log_stats=log_stats, unique_id=unique_id,
        )
        cache.duration_seconds = duration_seconds
        cache.disk = ModelBlocks(cache.blocks)
        _live.add(cache)
        cache.attach(model)
        cache.publish("ready")
        return (model,)


class L3Cleanup:
    """Request global cleanup at the worker's idle boundary without copying images."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": (
                                              "Connect decoded images here. The node passes them through unchanged. No model input is needed."
                                              "\n中文简注：连接解码后的图像。图像原样传给下游，无需连接模型。"
                                            )}),
            "clear_when_idle": ("BOOLEAN", {"default": True,
                "tooltip": (
                             "When the queue is idle, ask ComfyUI to unload all models and clear the execution cache. The next job may reload models. Turn off to pass images through without cleanup."
                             "\n中文简注：队列空闲时，请求 ComfyUI 卸载所有模型并清空执行缓存。下一任务可能需要重载模型。关闭后仅传递图像。"
                           )}),
        }}

    CATEGORY = "L3"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "release"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan") if kwargs.get("clear_when_idle", True) else False

    def release(self, images, clear_when_idle=True):
        if clear_when_idle:
            for cache in list(_live):
                cache.restore()
                cache.take(None, force=True)
                cache.publish("cleanup")
            try:
                from . import encode_cache as _ec
                n = _ec.clear_encode_cache()
                if n:
                    logger.info("[Z-AmaFloat] cleanup: cleared encode cache (%d entries)", n)
            except Exception:
                logger.debug("[Z-AmaFloat] encode cache clear failed", exc_info=True)
            from server import PromptServer
            queue = PromptServer.instance.prompt_queue
            queue.set_flag("unload_models", True)
            queue.set_flag("free_memory", True)
            logger.info("[Z-AmaFloat] requested global cleanup when queue is idle")
        return (images,)


NODE_CLASS_MAPPINGS = {"L3AmaFloat": L3AmaFloat, "L3CleanupAmaFloat": L3Cleanup}
NODE_DISPLAY_NAME_MAPPINGS = {"L3AmaFloat": "Z-L3-offload-AmaFloat",
                              "L3CleanupAmaFloat": "Z-L3-Cleanup-AmaFloat"}
