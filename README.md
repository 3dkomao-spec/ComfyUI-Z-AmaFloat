# ComfyUI-Z-AmaFloat

[下载正式版 · Download](https://github.com/3dkomao-spec/ComfyUI-Z-AmaFloat/releases/latest) · [中文指南](docs/guide-zh.md) · [AmaFloat](https://github.com/AmaLS367/AmaFloat)

为 ComfyUI 的 MiniMax H3 AmaFloat 工作流分配显存和系统内存。节点按需从原模型直读权重，无需额外的 L3 缓存文件，帮助降低 OOM 风险，给其他程序留出空间。

Manages GPU and system memory for MiniMax H3 AmaFloat workflows in ComfyUI. It reads weights directly from the model without a separate L3 cache file, helping reduce out-of-memory errors and leave room for other apps.

## 安装与连接 · Quick start

1. 保留官方 AmaFloat 插件，将发布包中的 `ComfyUI-Z-AmaFloat` 文件夹解压到 `ComfyUI/custom_nodes/`，重启 ComfyUI。  
   Keep the official AmaFloat plugin installed. Extract the plugin folder into `ComfyUI/custom_nodes/` and restart ComfyUI.
2. 选择 `.amaf.safetensors` 模型，官方加载器设置 `budget_mb=0`、`host_streaming=off`。  
   Select an `.amaf.safetensors` model and set `budget_mb=0` and `host_streaming=off` on the official loader.
3. 按下图连接，先用默认自动调度。  
   Connect the nodes in this order and start with automatic scheduling.

```text
AmaFloat Load Compressed Model → Z-L3-offload-AmaFloat → LoRA (optional) → Sampler
```

## v1.0.5

新增 16 GiB 显存、64 GiB 内存档的 1080P 15 秒双采调度。磁盘直读可能增加等待时间，实际余量随工作流变化，无法保证永不 OOM。

Adds stage-specific scheduling for 15-second 1080p runs on 16 GiB GPUs with 64 GiB RAM. Disk reads can add latency. Available memory varies by workflow, and OOM remains possible.

## 引用与开源规则 · Attribution & license

- [AmaFloat](https://github.com/AmaLS367/AmaFloat) — 模型格式、官方加载器和运行库 · Model format, official loader and runtime.
- [ComfyUI-Z-L3](https://github.com/3dkomao-spec/ComfyUI-Z-L3) — 分层调度基础 · Tiered scheduling, © 2026 ComfyUI-Z-L3 contributors.
- [ComfyUI-StrataRing](https://github.com/alexeyvolkoff/ComfyUI-StrataRing) — 上游流式加载代码 · Upstream streaming code, © 2026 Alexey Volkov.
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) — 运行环境 · Host application.

本项目是独立的社区插件，采用 [Apache-2.0](LICENSE)。允许使用、修改和商用。再分发时请附上许可证，保留适用的版权、专利、商标及来源声明，随附适用的 [NOTICE](NOTICE)，并在修改过的文件中显著标明变更。模型及第三方依赖遵循各自许可。软件按现状提供，不作担保。

This independent community plugin uses [Apache-2.0](LICENSE). Use, modification and commercial use are permitted. When redistributing, include the license, preserve applicable copyright, patent, trademark and attribution notices, pass on relevant [NOTICE](NOTICE) credits, and clearly mark modified files. Models and dependencies retain their own terms. Provided as is, without warranty.

[引用格式 · Cite this project](CITATION.cff) · [Upstream notice](NOTICE-Cinfba) · [AmaFloat license](LICENSE-AmaFloat) · [Z-L3 / Cinfba license](LICENSE-Cinfba)
