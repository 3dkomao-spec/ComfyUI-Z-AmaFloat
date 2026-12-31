# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
__version__ = "1.0.6"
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
                "model": ("MODEL",),
                "peak_free_vram_gb": ("FLOAT", {
            "default": 1.4, "min": 0.0, "max": 32.0, "step": 0.1,
            "tooltip": "总保底显存（GiB），默认 1.4。系统和预览共用，不另加预留。调大可减少 L1，调至 0 仍执行采样前检查。实际空闲量随运行负载变化。"
        }),
                "ram_cache_gb": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 120.0,
                        "step": 1.0,
                        "tooltip": (
                            "L2 RAM cache budget in GB (keeps blocks off disk). "
                            "0 = automatic: prioritize keeping 8 GiB of system RAM available; "
                            "-1 = disable L2 (pure VRAM+disk); a positive number = fixed GB. "
                            "Leave some RAM for the text encoder/VAE and the OS."
                        ),
                    },
                ),
                "dynamic_alloc": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "ON (recommended): at run time measure the ACTUAL free VRAM and RAM and "
                            "plan all three tiers together -- L1 blocks + L2 blocks + L3 blocks = "
                            "total blocks. This keeps VRAM/RAM usage high while ALWAYS leaving "
                            "headroom for activations, VAE and preview VAEs, and puts only the "
                            "overflow on disk. OFF: use the fixed ram_cache_gb budget (legacy)."
                        ),
                    },
                ),
                "l2_slabs_max": (
                    "INT",
                    {
                        "default": 26,
                        "min": 0,
                        "max": 999,
                        "step": 1,
                        "tooltip": (
                            "Default 26 or auto 0 uses the available RAM byte budget. Prioritizes "
                            "8 GiB of available RAM. Other positive values set a hard ceiling. "
                            "Only used by dynamic_alloc."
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
                        "tooltip": "L3 disk-spill rotating pinned buffers. Each = one block slab. Must be >= 3.",
                    },
                ),
                "free_vram_after_sampling": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Release L1 after sampling, subject to temporary cross-pass reuse.",
                    },
                ),
                "log_stats": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Log per-model host and pinned memory, process RSS, L2, disk buffers and sampling statistics. Pinned memory overlaps host memory.",
                    },
                ),
                "unload_te": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Before sampling, ask ComfyUI to release eligible text encoder VRAM "
                            "and host buffers, including pinned RAM. OFF skips L3 requests. "
                            "Encoding again may reload weights."
                        ),
                    },
                ),
                "unload_vae": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Before sampling, ask ComfyUI to release eligible VAE VRAM and host "
                            "buffers, including pinned RAM. OFF skips L3 requests. "
                            "Decoding may reload weights."
                        ),
                    },
                ),
                "capacity_auto": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Use 12/16/24/32 GiB tiers in cooperative dynamic planning or with "
                            "both legacy unload options enabled. Preserve manual and activation floors."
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
                        "tooltip": "Maximum L1 resident blocks in dynamic mode. 0 = automatic. "
                                   "The VRAM budget remains enforced.",
                    },
                ),
                "cooperative_schedule": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use ComfyUI partial unloading for eligible dynamic TE/VAE weights "
                                   "before L1 planning. Recheck available VRAM before allocation. "
                                   "Disable to restore legacy forced handoff behavior.",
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
        inputs["optional"] = {"system_ram_mode": (["auto", "standard", "32 GB RAM"], {
            "default": "auto",
            "tooltip": "auto 根据 ComfyUI 启动时的系统总内存自动选择，28–33 GiB 进入 32 GB 档。standard 沿用 RC1。32 GB RAM 仅用于 H3 自动模式，采样后可用内存目标最高 16 GiB。需启用采样后释放，RAM 缓存设为 0。"
        })}
        zh = {
            "ram_cache_gb": "L2 内存预算，0 自动优先预留 8 GiB，-1 关闭。",
            "dynamic_alloc": "开启动态规划 VRAM、RAM 和磁盘分配。",
            "l1_slabs_max": "L1 显存驻留块数上限，0 自动。",
            "l2_slabs_max": "默认 26 或 0 按可用内存自动预算，按实际压缩大小分配。其他正数限制块数。",
            "n_buffers": "磁盘轮转缓冲区数量，每个缓冲区容纳一块。",
            "free_vram_after_sampling": "双采首轮可暂留 L1，末轮释放。设置 l1_reuse_blocks=-1 可每次释放。",
            "log_stats": "记录各模型主机缓冲、锁页内存、进程驻留、L2、磁盘缓冲和采样统计。锁页量与主机缓冲不可相加。",
            "unload_te": "采样前回收可释放的文本编码器显存和内存（含锁页）。关闭后 L3 跳过，ComfyUI 仍可调度。再次编码可能重载。",
            "unload_vae": "采样前回收可释放的 VAE 显存和内存（含锁页）。关闭后 L3 跳过，ComfyUI 仍可调度。解码时可能重载。",
            "capacity_auto": "协同动态规划或旧模式双卸载时按 12/16/24/32 GiB 分档，保留手动和计算下限。",
            "cooperative_schedule": "默认开启，动态规划前按开关请求回收显存，复测后分配 L1。",
        }
        for key, description in zh.items():
            options = ordered[key][1]
            options["tooltip"] = options.get("tooltip", "") + "\n中文简注：" + description
        inputs["optional"]["l1_reuse_blocks"] = ("INT", {
            "default": 0, "min": -1, "max": 65535, "step": 1,
            "tooltip": "跨采样复用 L1 块数。0 自动，-1 关闭，正整数为上限。显存不足时自动缩减。适用于 H3 SelfLift 双采，需开启动态调度和采样后释放。"
        })
        inputs["optional"]["vram_headroom_gb"] = ("FLOAT", {
            "default": 0.0, "min": 0.0, "max": 256.0, "step": 0.1,
            "tooltip": "采样显存预算（GiB）。0 自动估算，正数手动指定，一采和二采均生效。另加一次 peak_free_vram_gb 共享余量。\n1080p（1920×1088，15 秒，32 GiB 显卡）建议使用 0 自动分阶段预测，共享余量默认 1.4 GiB。手动设 14 GiB 会覆盖分阶段预测，高分辨率有显存不足风险。"
        })
        inputs["optional"]["duration_seconds"] = ("FLOAT", {
            "default": 0.0, "min": 0.0, "max": 150.0, "step": 0.1,
            "tooltip": "调度时长（秒）。0 自动读取 H3。可连接秒数，正值用于预算，不修改视频长度。"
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
        l2_slabs_max: int = 26,
        n_buffers: int = 4,
        free_vram_after_sampling: bool = True,
        log_stats: bool = True,
        unload_te: bool = True,
        unload_vae: bool = True,
        capacity_auto: bool = True,
        l1_slabs_max: int = 0,
        cooperative_schedule: bool = True,
        unique_id: Optional[str] = None,
        system_ram_mode: str = "auto",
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
            system_ram_mode=system_ram_mode,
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
            "images": ("IMAGE", {"tooltip": "接解码后的图像，原样传给下游。无需连接模型。"}),
            "clear_when_idle": ("BOOLEAN", {"default": True,
                "tooltip": "请求 ComfyUI 在空闲时卸载所有模型并重置执行缓存。下次生成可能需要重新加载模型。关闭时仅透传图像。"}),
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
