# ComfyUI-Z-AmaFloat

[下载 v1.1.1 · Download](https://github.com/3dkomao-spec/ComfyUI-Z-AmaFloat/releases/download/v1.1.1/ComfyUI-Z-AmaFloat_v1.1.1.zip) · [中文指南](docs/guide-zh.md) · [版本记录 · Releases](https://github.com/3dkomao-spec/ComfyUI-Z-AmaFloat/releases) · [AmaFloat](https://github.com/AmaLS367/AmaFloat)

为 **MiniMax H3** 视频工作流分配 AmaFloat 模型权重。插件优先把模型块放入显存（L1），再利用系统内存（L2）缓存其余块。只有未缓存的部分才从原模型文件（L3）按需读取，无需另建磁盘缓存。

A ComfyUI plugin for **MiniMax H3** video workflows. It keeps AmaFloat weights in VRAM (L1) and system RAM (L2), then reads any remaining blocks directly from the model file (L3). No separate disk cache is required.

> [!IMPORTANT]
> **旧工作流升级**　只有 `L2_slabs_max = 0` 表示自动。保存的 `26` 现在限制为最多 26 块。要恢复自动分配，请改为 `0` 并保存工作流。
>
> **Upgrading**　Only `0` enables automatic L2 sizing. A saved value of `26` now caps the cache at 26 blocks. Set it to `0` and save the workflow to use automatic sizing.

## 安装与连接 · Quick start

1. 先安装官方 **ComfyUI-AmaFloat**，确认能加载 H3 的 `.amaf.safetensors` 模型。
   Install the official **ComfyUI-AmaFloat** plugin and confirm that its loader can open your H3 `.amaf.safetensors` model.
2. 将发布包中的 `ComfyUI-Z-AmaFloat` 文件夹放入 `ComfyUI/custom_nodes/`。升级时把旧版备份到该目录之外，重启 ComfyUI 并刷新浏览器。
   Extract the plugin folder into `ComfyUI/custom_nodes/`. Keep backups outside that directory. Restart ComfyUI and refresh the browser.
3. 在官方加载器设置 `budget_mb = 0`、`host_streaming = off`。将调度节点放在加载器之后、LoRA 之前。
   Set `budget_mb = 0` and `host_streaming = off` on the official loader. Place the scheduler before any LoRA nodes.

```text
AmaFloat Load Compressed Model → Z-L3-offload-AmaFloat → LoRA (optional) → Sampler
```

**依赖 · Dependencies**
本插件使用 ComfyUI 环境中的 `torch` 和 `psutil`。官方加载器负责安装 `amafloat-torch`。`pynvml` 仅用于可选监控，无需为本插件单独安装依赖。
This plugin uses ComfyUI’s `torch` and `psutil`. The official loader supplies `amafloat-torch`. The optional `pynvml` module adds telemetry. There is no separate requirements file for this plugin.

## 常用设置 · Settings

| 参数 · Setting | 默认值 · Default | 用途 · Behavior |
|---|---|---|
| `ram_cache_gb` | 0 | 0 自动，−1 关闭 L2，正数限制 GiB。 / Auto, −1 to disable L2, positive values cap GiB. |
| `L2_slabs_max` | 0 | 0 自动，正整数限制块数。 / Auto or a positive block limit. |
| `L1_reuse_blocks` | 0 | H3 双采间自动复用显存块，−1 关闭。 / Reuse VRAM blocks between H3 passes. −1 disables reuse. |
| `VRAM Reserve (GiB)` | 1.4 | 系统和预览共用的空闲显存目标。 / Target free VRAM shared by the system and previews. |
| `Duration (s)` | 0 | 自动读取 H3 时长，手动值只影响预算。 / Read the H3 duration automatically. Overrides only affect memory planning. |

## v1.1.1 · 默认关闭详细日志 / Detailed logging off by default

新建节点默认关闭 `log_stats`，采样时不再每两秒输出 `live pass` 显存和 PCIe 收发速率。显存峰值监测、采样前检查和自动调度保持启用。分配摘要、警告和错误仍会显示。

**已有工作流** 会保留保存的开关值。如果仍看到 `live pass`，请关闭 `log_stats` 并保存工作流。需要排查问题时可随时重新开启。

New nodes default to `log_stats = false`. This stops the periodic `live pass` VRAM and PCIe throughput messages. Peak memory tracking, preflight checks and automatic scheduling remain active. Allocation summaries, warnings and errors are still shown.

**Existing workflows** keep their saved setting. If you still see `live pass`, turn off `log_stats` and save the workflow. Turn it back on for diagnostics.

## v1.1.0 · 二采缓存复用 / Second-pass cache reuse


当一采结束后全部模型块仍在显存和内存中，二采会先检查能否直接复用。若释放一两块只会让 L3 读取缓冲区占用近似的内存，新版优先保留这些块。各档基础内存下限和新分配门槛保持不变。余量不足时仍会使用 L3。

If all blocks are already in VRAM or RAM, the second pass can keep one or two cached blocks that would otherwise be replaced by similarly sized disk buffers. Existing memory floors and new allocation limits still apply. L3 remains available when memory is tight.

| CPU 调度回放 · Scheduler replay | L1 | L2 | L3 |
|---|---:|---:|---:|
| v1.0.9 | 19 | 29 | 2 |
| v1.1.0 | 19 | 31 | 0 |

以上使用 32 GiB 档、1536×832、13 秒任务的内存读数回放。结果反映分配决策，未测量新版的实卡速度或峰值内存。
The replay used memory readings from a 1536×832, 13-second job on the 32 GiB profile. These are scheduling decisions. GPU performance and peak memory were not measured for this release.

<details>
<summary>历史版本 · Previous versions</summary>

## v1.0.9

**升级提示** 旧工作流保存的 `L2_slabs_max=26` 现在表示最多缓存 26 块。需要自动调度时，请将它改为 `0`。新节点默认使用 `0`。

- 移除 `system_ram_mode` 下拉框，系统内存调度统一使用自动模式。加载旧工作流时迁移其余参数和连线。
- 12、16、24、32 GiB 档按分辨率、时长和采样阶段调整 L2 内存预留。1344×768 与 1920×1088 沿用原有专项策略。
- 12 GiB 档在冷启动且无 L1 块可释放时提前复查显存。32 GiB 档在符合条件的双采场景下分别检查整卡余量和 CUDA 增量。
- 更新中英文参数提示。升级后请重启 ComfyUI 并刷新浏览器。

**验证范围** v1.0.9 通过 CPU 调度回放和工作流迁移模拟。12 GiB 容量模拟中，1504×832、1664×928、1824×1024 的 15 秒任务在可用显存 8–10 GiB 时触发保护。建议缩短时长或降低分辨率。模拟结果不代表实卡性能。

**Upgrade note** A saved `L2_slabs_max=26` now caps the L2 cache at 26 blocks. Set it to `0` for automatic sizing. New nodes default to `0`.

- System RAM scheduling is always automatic. The frontend removes the old `system_ram_mode` selector when loading workflows and adjusts the remaining inputs and links.
- The 12, 16, 24 and 32 GiB profiles adjust L2 memory reserves by resolution, duration and sampling pass. Existing policies for 1344×768 and 1920×1088 are retained.
- Cold starts on 12 GiB GPUs check available VRAM before filling L2 when there are no L1 blocks to release. Eligible 32 GiB two-pass runs check physical GPU memory and incremental CUDA demand separately.
- Updated English and Chinese tooltips. Restart ComfyUI and refresh the browser after updating.

**Validation** CPU scheduler replay and workflow migration simulations passed for v1.0.9. Simulated 12 GiB runs with 8–10 GiB available hit the VRAM guard at 1504×832, 1664×928 and 1824×1024 for 15 seconds. Try a shorter clip or a lower resolution. Simulation results do not establish hardware performance.

## v1.0.6

修复 16 GiB 显存档下高分辨率与只读映射兼容性问题（基于 v1.0.5，无新增节点或格式变更）。

- **16 GiB 高分辨率保底修复**：`profile16.py` 的低分辨率（reduced）路径在形状超过 1344×768 后按实测锚点外推（1536×832、13 s 由 7.89 → 9.60 GiB，实测需求 9.856 GiB），并收紧到实测锚点，使采样可用显存贴近 1.4 GiB 保底、同时保留 2 块 L1；1664×928 及以上单 pass 会在预检被拒绝，需 1080P 专用双采或更大显存档位。

- **主机内存保底**：`tiers.py` 的 16 GiB 主机内存下限随形状放大（`ws = 4.5/7.5 GiB ×(mp/1.032192)²`，>1344×768 另加 0.5 GiB），避免 1536×832 等较大形状在采样期间把系统可用内存压到 6 GiB 以下。
- **分辨率识别修复**：`scheduler.py` 的 `_extract_prompt_shape` 优先使用 H3 原生 `width`/`height`（支持 `easy int` 等整型 `value` 节点），仅在无法解析原生尺寸时才回退 `ResolutionSelector.megapixels`。

- **只读 mmap 告警静默**：`h3_file.py` 保持 `ACCESS_READ` 零拷贝映射，仅在 `torch.frombuffer` 一行内过滤 PyTorch 的 “buffer is not writable” UserWarning；不克隆张量、不修改全局 warnings 过滤器。

- **兼容性建议**：分辨率保持在 1344×768 / 1376×768 及以下最稳；1504×832、1536×832 属 16 GiB 边缘档（可用但较慢）。

Fixes for 16 GiB cards on higher resolutions and read-only mapping compatibility (on top of v1.0.5, no new nodes or format changes).

- **16 GiB high-resolution margin fix**: the reduced-pass predictor in `profile16.py` now extrapolates above 1344x768 from measured anchors (1536x832 at 13 s: 7.89 → 9.60 GiB, measured 9.856 GiB) so free VRAM sits near the 1.4 GiB margin while two L1 blocks stay resident; 1664x928 and above are rejected at preflight for single-pass 16 GiB runs.

- **Host RAM floor**: the 16 GiB host-memory floor in `tiers.py` now scales with shape (`ws = 4.5/7.5 GiB ×(mp/1.032192)²`, plus 0.5 GiB above 1344x768), so larger shapes such as 1536x832 keep at least ~6 GiB of system RAM available during sampling.
- **Resolution detection fix**: `_extract_prompt_shape` in `scheduler.py` now prefers the H3 node’s native `width`/`height` (including `easy int`-style integer `value` sources) and falls back to `ResolutionSelector.megapixels` only when native dimensions cannot be resolved.

- **Read-only mmap warning**: `h3_file.py` keeps the `ACCESS_READ` zero-copy mapping and filters the PyTorch “buffer is not writable” UserWarning only around `torch.frombuffer`; tensors are not cloned and the global warnings filters are left untouched.

Recommended resolutions on 16 GiB remain 1344x768 / 1376x768 and below; 1504x832 and 1536x832 work as edge cases with reduced L1 residency.

## v1.0.5

新增 16 GiB 显存、64 GiB 内存档的 1080P 15 秒双采调度。磁盘直读可能增加等待时间，实际余量随工作流变化，无法保证永不 OOM。

Adds stage-specific scheduling for 15-second 1080p runs on 16 GiB GPUs with 64 GiB RAM. Disk reads can add latency. Available memory varies by workflow, and OOM remains possible.

</details>

## 引用与开源规则 · Attribution & license

- [AmaFloat](https://github.com/AmaLS367/AmaFloat) — 模型格式、官方加载器和运行库 · Model format, official loader and runtime.
- [ComfyUI-Z-L3](https://github.com/3dkomao-spec/ComfyUI-Z-L3) — 分层调度基础 · Tiered scheduling, © 2026 ComfyUI-Z-L3 contributors.
- [ComfyUI-StrataRing](https://github.com/alexeyvolkoff/ComfyUI-StrataRing) — 上游流式加载代码 · Upstream streaming code, © 2026 Alexey Volkov.
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) — 运行环境 · Host application.

本项目是独立的社区插件，采用 [Apache-2.0](LICENSE)。允许使用、修改和商用。再分发时请附上许可证，保留适用的版权、专利、商标及来源声明，随附适用的 [NOTICE](NOTICE)，并在修改过的文件中显著标明变更。模型及第三方依赖遵循各自许可。软件按现状提供，不作担保。

This independent community plugin uses [Apache-2.0](LICENSE). Use, modification and commercial use are permitted. When redistributing, include the license, preserve applicable copyright, patent, trademark and attribution notices, pass on relevant [NOTICE](NOTICE) credits, and clearly mark modified files. Models and dependencies retain their own terms. Provided as is, without warranty.

[引用格式 · Cite this project](CITATION.cff) · [Upstream notice](NOTICE-Cinfba) · [AmaFloat license](LICENSE-AmaFloat) · [Z-L3 / Cinfba license](LICENSE-Cinfba)
