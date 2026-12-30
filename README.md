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

## 致谢 · Credits

[AmaFloat](https://github.com/AmaLS367/AmaFloat) · [ComfyUI-Z-L3](https://github.com/3dkomao-spec/ComfyUI-Z-L3) · [StrataRing attribution](NOTICE-Cinfba) · [AmaFloat license](LICENSE-AmaFloat) · [Cinfba license](LICENSE-Cinfba)
