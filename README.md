# ComfyUI Native Windowed Dense

Sample one full-resolution latent with overlapping diffusion windows. The wrapper blends each window’s denoised prediction in FP32 and returns the original canvas shape and dtype. KSampler controls the schedule, noise and CFG. For flow models, all windows share the same `x_t` and sigma, so blending `x_t − sigma × v` gives the same result as blending velocities, up to FP32 rounding.

在同一张高分辨率潜空间画布上分窗采样，以 FP32 加权合并每个窗口的去噪预测。采样步数、噪声和 CFG 仍由 KSampler 管理。支持 BCHW 图像和 BCTHW 视频，仅切分高、宽两个维度；内置多系列模型支持（FLUX.2、FLUX 3、Qwen-Image 2.1 / 1.x、Krea2、FLUX.1、SD3/3.5、SDXL/SD1.5、Wan 等）。

## Installation · 安装

Clone directly into `ComfyUI/custom_nodes/` and restart ComfyUI. No extra pip dependencies are required beyond ComfyUI’s own PyTorch and Python stdlib. 直接克隆到 `ComfyUI/custom_nodes/` 目录并重启 ComfyUI 即可，无需安装任何额外依赖。

```sh
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/entropyMin/ComfyUI-NativeWindowedDense.git
```

The installed path should end in `ComfyUI/custom_nodes/ComfyUI-NativeWindowedDense/__init__.py`.

## Example Workflows · 示例工作流

Ready-to-import workflows, one per backbone preset. Every example encodes and decodes with plain VAE nodes (no tiled VAE by default) and routes positive / negative / latent_image through the patcher, so the sampler (or the Qwen-Image 2.1 CFGGuider / SamplerCustomAdvanced pipeline) is fed by its four same-named outputs. Edit / img2img examples output at the source latent size (VAEEncode source latent, or `TextEncodeQwenImage21.latent` at `resolution=0` for Qwen-Image 2.1); only the T2V example starts from an empty video latent. 每个模型预设各有一个示例，默认使用普通 VAE 编解码，不使用分块 VAE；编辑/图生图示例按源图 latent 尺寸输出（Qwen-Image 2.1 用 `resolution=0` 的 `TextEncodeQwenImage21.latent` 作画布）；只有文生视频示例使用空的视频 latent。

- **FLUX.2-Klein 9B Base (FP8, `flux2`)**: [`examples/flux2_klein_9b_base_windowed_edit.json`](examples/flux2_klein_9b_base_windowed_edit.json) — edit at the source latent size with `ReferenceLatent` ×2, 20 steps / cfg 5.0 / euler / simple (`per_window_vlm` is a no-op for text-only FLUX.2); earlier 4K/tiled-VAE test peaked at ~8.42 GB on NVIDIA L4. The official template uses `Flux2Scheduler` with a fixed 1024² resolution; here KSampler's simple schedule keeps arbitrary source sizes valid.
- **FLUX.2 multi-reference (`flux2`)**: [`examples/flux2_klein_9b_base_windowed_multi_reference_edit.json`](examples/flux2_klein_9b_base_windowed_multi_reference_edit.json) — source + second reference image, two chained `ReferenceLatent` nodes on positive and negative, output at the source latent size
- **FLUX 3 (`flux3`)**: [`examples/flux3_windowed_edit.json`](examples/flux3_windowed_edit.json) — official base edit settings: `flux3-image-klein-base-int8-convrot` + `qwen3vl_4b_int8_convrot` (`CLIPLoader type=flux3`) + 50 steps / cfg 1.0 / euler / simple, `ReferenceLatent` ×2, prompt uses `<ref_image_0>`, output at the source latent size
- **FLUX 3 multi-reference (`flux3`)**: [`examples/flux3_windowed_multi_reference_edit.json`](examples/flux3_windowed_multi_reference_edit.json) — same base settings with source + second reference image, two chained `ReferenceLatent` nodes on both CFG branches and `<ref_image_0>` / `<ref_image_1>` in the prompt
- **FLUX.1 Dev (`flux1`)**: [`examples/flux1_windowed_img2img.json`](examples/flux1_windowed_img2img.json) — img2img at the source latent size (`DualCLIPLoader type=flux`, `ConditioningZeroOut` negative, denoise 0.7)
- **Krea2 Turbo (`krea2`)**: [`examples/krea2_windowed_edit.json`](examples/krea2_windowed_edit.json) — community general-edit setup: `LoraLoaderModelOnly krea2_general_edit_v2.safetensors 1.0` (Krea 2 General Edit V2, [conradlocke/krea2-identity-edit](https://huggingface.co/conradlocke/krea2-identity-edit); install `comfyui-krea2edit` for `Krea2EditGroundedEncode`), `ModelSamplingFlux 1.15/0.5/1024×1024`, 8 steps / cfg 1.0 / euler / simple. Edit at the source latent size with `per_window_vlm=true` (source IMAGE + CLIP + `positive_prompt` on the patcher); the source latent is wired to `reference_latent` and `latent_image`, with `FluxKontextMultiReferenceLatentMethod index` matching the LoRA's same-timestep in-context source tokens
- **Krea2 multi-reference (`krea2`)**: [`examples/krea2_windowed_multi_reference_edit.json`](examples/krea2_windowed_multi_reference_edit.json) — same general-edit LoRA, sampler and `index` reference method; source + second reference image wired to `reference_latent` / `ref_latent` and `ref_image` for per-window VLM, output at the source latent size

  The Krea2 examples use the patcher's windowed `reference_latent` path instead of `Krea2EditModelPatch`: that node fits the full source image for each model call, while the patcher needs per-window source crops. The patcher's `FluxKontextMultiReferenceLatentMethod index` keeps the same-timestep in-context source tokens the LoRA was trained with, and `Krea2EditGroundedEncode` supplies the grounded text encoding per window; the node pack's `ref_boost` / reference-placement dials are not exposed.
- **Qwen-Image 2.1 Turbo (BF16, `qwen_image_2_1`)**: [`examples/qwen_image_2_1_turbo_bf16_windowed_edit.json`](examples/qwen_image_2_1_turbo_bf16_windowed_edit.json) — follows the official Turbo edit template: `TextEncodeQwenImage21` with VAE connected and `resolution=0`, its `latent` output as the source-size canvas, `ManualSigmas` fixed 8-step schedule, `KSamplerSelect euler`, `CFGGuider cfg=1.0`, `SamplerCustomAdvanced`; Patcher adds `per_window_vlm=true`
- **Qwen-Image 2.1 multi-reference (`qwen_image_2_1`)**: [`examples/qwen_image_2_1_turbo_bf16_windowed_multi_reference_edit.json`](examples/qwen_image_2_1_turbo_bf16_windowed_multi_reference_edit.json) — official edit structure with `images.image_1` + `images.image_2` connected to VAE-backed `TextEncodeQwenImage21`, `ref_image` on the patcher for per-window VLM; same official Turbo sampler pipeline and source-size canvas
- **Qwen-Image 2.1 non-Turbo (BF16, `qwen_image_2_1`)**: [`examples/qwen_image_2_1_bf16_windowed_edit.json`](examples/qwen_image_2_1_bf16_windowed_edit.json) — official base edit template: `qwen_image_2.1_bf16`, VAE-backed `TextEncodeQwenImage21` at `resolution=0`, `latent` output as the source-size canvas, KSampler 25 steps / cfg 1.0 / euler / simple; Patcher adds `per_window_vlm=true`
- **Qwen-Image 2.1 non-Turbo multi-reference (`qwen_image_2_1`)**: [`examples/qwen_image_2_1_bf16_windowed_multi_reference_edit.json`](examples/qwen_image_2_1_bf16_windowed_multi_reference_edit.json) — base model with `images.image_1` + `images.image_2` and Patcher `ref_image` for per-window VLM, same base sampler settings
- **Qwen-Image-Edit-2511 (`qwen_image_1x`)**: [`examples/qwen_image_edit_2511_windowed_edit.json`](examples/qwen_image_edit_2511_windowed_edit.json) — `TextEncodeQwenImageEditPlus` + `ReferenceLatent` + `ModelSamplingAuraFlow 3.1` + `CFGNorm 1.0`, official base sampler 40 steps / cfg 3.0 / euler / simple, output at the source latent size (no `FluxKontextImageScale` so the source size is preserved)
- **Qwen-Image-Edit-2511 multi-reference (`qwen_image_1x`)**: [`examples/qwen_image_edit_2511_windowed_multi_reference_edit.json`](examples/qwen_image_edit_2511_windowed_multi_reference_edit.json) — `TextEncodeQwenImageEditPlus` with `image1` + `image2`, two `ReferenceLatent` nodes + reference method per branch, `ref_image` on the patcher, same official 40 steps / cfg 3.0 sampler and source-size output
- **SD3.5 Large (`sd3`)**: [`examples/sd3_windowed_img2img.json`](examples/sd3_windowed_img2img.json) — official `CheckpointLoaderSimple` (`sd3.5_large_fp8_scaled.safetensors`), 20 steps / cfg 4.0 / euler / sgm_uniform, denoise 0.6 img2img at the source latent size
- **SDXL (`sdxl_sd15`)**: [`examples/sdxl_windowed_img2img.json`](examples/sdxl_windowed_img2img.json) — `CheckpointLoaderSimple`, 1024 px windows, official base sampler 25 steps / cfg 8.0 / euler / normal, denoise 0.6 img2img at the source latent size
- **Wan 2.1 T2V (`wan_5d`)**: [`examples/wan_5d_windowed_t2v.json`](examples/wan_5d_windowed_t2v.json) — official Wan 2.1 T2V settings (`ModelSamplingSD3 8.0`, 30 steps / cfg 6.0 / uni_pc / simple), 1280×720×81 BCTHW canvas, 1024 px windows, `SaveWEBM` @ 16 fps

Multi-reference examples cover the five presets whose models accept a list of reference latents / images: `flux2`, `flux3`, `krea2`, `qwen_image_2_1`, `qwen_image_1x` (`*_multi_reference_edit.json`). `flux1`, `sd3`, `sdxl_sd15` and `wan_5d` remain single-image / img2img / T2V examples. All multi-image examples output at the source latent size; replace the placeholder `example.png` on both `LoadImage` nodes with your source and reference images.

`auto` and `generic` are not separate files: open any example and switch **backbone_preset** (`auto` detects the family from the loaded model; `generic` takes the latent stride from the runtime tensor). Loader file names follow the official templates where one exists — adjust them to your local filenames.

## Workflow · 接线

1. Connect the loader’s **MODEL → Native Windowed Dense Patcher**, then wire **positive**, **negative** and **latent_image** into the patcher’s matching inputs. The patcher outputs **MODEL / positive / negative / latent_image** with the same names as KSampler’s inputs, so dragging its MODEL output onto KSampler connects all four in one drop (current ComfyUI frontends match the remaining outputs by name; older ones take four ordinary links). The pass-throughs are returned unchanged — skipping them and wiring KSampler directly also works. 加载器的 MODEL 接入补丁节点，再把 positive / negative / latent_image 接到补丁节点同名输入；补丁节点输出与 KSampler 输入同名，一次拖拽即可连好四路。直连 KSampler 也可以。
2. For Krea2 and Qwen edits, connect the source **IMAGE**, matching **CLIP**, and enter the edit instruction in **positive_prompt** on the patcher. Each distinct crop/prompt is encoded once (pre-warmed in one pass per uncached step to avoid CLIP/DiT ping-pong offloading on 24 GB GPUs) and cached on CPU. Qwen-Image 2.1 follows the official edit template: wire **VAE** into `TextEncodeQwenImage21`, set `resolution=0` to keep reference images at native size, and feed its `latent` output as the canvas; the patcher still overrides the positive branch with per-window VLM crops and forces `qwen_image21_cache` off for windowed sampling. The official base template uses 25 steps / cfg 1.0 / euler / simple; the Turbo template uses the fixed 8-step `ManualSigmas` schedule with `CFGGuider cfg=1.0` and `KSamplerSelect euler`; `cfg=1` skips the negative pass. 单窗口也会使用局部视觉条件；Qwen 2.1 按官方编辑模板接 VAE、`resolution=0` 并用节点 `latent` 输出作画布，非 Turbo 为 25 步 euler/simple，Turbo 为固定 8 步 `ManualSigmas`，逐窗 VLM 后处理保持一致。
3. Optionally wire VAE-encoded **LATENT** references: **reference_latent** (the edit source, inserted or replaced in the conditioning) and **ref_latent** (extra references; a batch is split into one entry per image). Incoming ComfyUI `ref_latents` / `reference_latents` and `Flux3` pre-encoded `ref_states` are sliced per tile. **ref_window** decides references other than the wired source: `auto` (default) windows a reference only when its aspect ratio matches the canvas within 2% and both sides are 75%–133% of the canvas; `enable` windows any same-aspect reference regardless of size; `disable` keeps every reference whole in every window. Aspect mismatches over 2% are never stretched, and the wired source always follows the canvas when its aspect allows. FLUX.2 / FLUX 3 packed `2×2` references are resized in unpacked space. 可接入 `reference_latent`（源图参考）与 `ref_latent`（额外参考，batch 拆分为多张）；`ref_window=auto` 仅对宽高比一致且尺寸在画布 75%–133% 内的参考图按窗切分，`enable` 强制对宽高比一致的参考图分窗，`disable` 全部按整张共享。
4. Optionally wire **ref_image** (IMAGE, one or more reference images) for per-window VLM encoding. Windowed references are cropped to the same tile region and passed alongside each source crop (`qwen_image_edit` fills `image2`/`image3`; `clip.tokenize` receives the whole list); whole references go entire into every window. The same `ref_window` decision applies and the reference batch is cached by content. 可选接入 `ref_image` 参考图，随每窗源图一起送入视觉编码，`ref_window` 决定是否随窗裁切。
5. Connect **Native Windowed Dense Grid Info.summary** to a text preview to inspect window coordinates, tile counts, coverage, and minimum weight sum before sampling. Optional **ref_height_px / ref_width_px** plus **ref_window** preview whether a reference will be windowed or kept whole. 可选用参考图尺寸预览参考图分窗判定。
6. All examples use plain VAE encoding/decoding (VAEEncode/VAEDecode, or the VAE wired into `TextEncodeQwenImage21`). Only if the VAE pass runs out of VRAM on 4K+ canvases, swap them for ComfyUI’s optional **`VAEEncodeTiled`** / **`VAEDecodeTiled`** (`tile_size=512, overlap=64`); the patcher is unaffected. 示例默认不分块 VAE 编解码；仅在显存不足时才自行替换为分块节点。

| Preset · 模型 | Latent geometry · 空间格式 | Conditioning · 条件连接 |
| --- | --- | --- |
| `flux2`, `flux3` | FLUX.2 / FLUX 3 families, BCHW, 128ch, 16×, packed 2×2 | Sampler text + optional latent reference · 文本条件及可选潜变量参考 |
| `flux1` | FLUX.1 Dev/Schnell/Kontext, Chroma, Z-Image, HiDream 16ch, BCHW, 8× | Sampler text · 使用采样器文本条件 |
| `krea2` | BCTHW, 16ch, T=1, 8× | IMAGE + CLIP, Krea2 General Edit V2 LoRA; registered `Krea2EditGroundedEncode` (or `TextEncodeQwenImageEditPlus` fallback) with 1024 px grounding · 按窗口视觉定位 |
| `qwen_image_2_1` | Qwen-Image 2.1 / Edit, 4D or 5D, 64ch/16× or 16ch/8× | IMAGE + CLIP, native Qwen 2.1 `keep_vision`/`image_slots` · 禁用前缀缓存，避免跨窗口复用冲突 |
| `qwen_image_1x` | Qwen-Image / Edit / Plus, BCTHW, 16ch, 8× | IMAGE + CLIP, Qwen Edit Plus or Edit · 逐窗图像编辑条件 |
| `sd3`, `sdxl_sd15` | SD3/3.5/AuraFlow 16ch, SDXL/SD1.5/2.x 4ch, BCHW, 8× | Sampler text · 使用原有正负条件 |
| `wan_5d` | Wan2.1/2.2, BCTHW, 16/48ch, 8×/16× | Sampler conditioning, all frames per tile · 保留每个窗口的完整时间维度 |
| `auto`, `generic` | Model metadata and runtime latent · 读取模型压缩率及实际张量 | Auto detects the family. Generic uses crop conditioning when enabled and IMAGE + CLIP are connected · 通用模式可显式接入视觉编码 |

## Parameters · 参数

| Inputs | Behavior · 说明 |
| --- | --- |
| `window_px=1536`, `window_height_px=0` | Width in pixels (multiple of patch alignment). Height 0 uses `window_px` (square window). 设置非零高度可使用矩形窗口。 |
| `min_overlap_px=64`, `shift_odd_steps=False` | Overlap is a minimum on the evenly spaced grid. Enable `shift_odd_steps` to center odd-step windows on even-step seams. 奇数步错位默认关闭；窗宽、窗高及重叠须对齐补丁且重叠小于窗宽/高。 |
| `weight_mode="cosine"`, `edge_eps=0.0` | Cosine/tent taper interior edges while keeping canvas outer borders at 1.0. Gaussian uses a normalized bell with a positive floor. Uniform averages all predictions equally. |
| `per_window_vlm=True`, `per_window_vlm_uncond=False` | Default True: enables per-tile crop VLM encoding when IMAGE and CLIP are wired on Krea2/Qwen/generic; automatically bypassed on pure-text models. |
| `vlm_encoder_mode="auto"`, `vlm_max_side_px=1024`, `vlm_cache_device="cpu"` | Tries registered family encoder (Krea2 grounded, or the official `TextEncodeQwenImageEditPlus` fallback; Qwen1.x) or native `clip.tokenize` (`keep_vision` on Qwen 2.1), resizes crops down to `vlm_max_side_px`, and caches on CPU/GPU. |
| `latent_stride_px=0`, `patch_align_px=0` | 0 uses auto-detection from `latent_format` / `diffusion_model`. |
| `rope_patch="disable"` | Disabled by default (Pure-HR local-window RoPE). Set `auto` or `enable` for global canvas RoPE offsets (`rope_options` / `tile_rope`). |
| `tile_batch_size=1`, `enabled=True` | Group compatible windows to trade memory for fewer calls. Disable patcher to pass straight through. |
| `reference_latent`, `ref_latent` | Optional LATENT references. `reference_latent` is the edit source and replaces a matching incoming source entry; `ref_latent` adds extra references (a batch is split into B=1 entries). Both pass through `latent_format.process_in` and are sliced per tile. 参考潜变量；`ref_latent` 的 batch 会拆分为多张参考图。 |
| `ref_image`, `ref_window="auto"` | Optional reference IMAGE batch for VLM encoding and reference windowing. `auto` windows same-aspect references sized 75%–133% of the canvas, `enable` windows every same-aspect reference, `disable` keeps all whole in every window. `ref_window` is appended last so saved workflows keep their widget order. 参考图分窗模式：`auto` 按尺寸与比例自动判断，`enable` 强制分窗，`disable` 强制整张共享。 |
| `positive`, `negative`, `latent_image` → outputs | Optional pass-throughs appended after the original slots (saved workflows keep their slot and widget order). They are returned unchanged on outputs named exactly like KSampler’s inputs, so one drag connects `model / positive / negative / latent_image` together. 直通输入，原样输出到与 KSampler 同名的四个输出，方便一次连接。 |

## Tests · CPU 单元测试

Run self-contained CPU unit tests without any GPU or external repository dependencies:

```sh
python -m unittest discover -s tests -v
```

## Acknowledgment · 致谢

This independent implementation credits DazzleNodes/Dazzle-ComfyUI-TiledDiffusion for ComfyUI DiT compatibility insights on packed-latent unpack/repack, the `qwen_image21_cache` guard, `latent_format` compression introspection, optional global RoPE settings and ControlNet hint slicing. 感谢该项目总结的 ComfyUI DiT 兼容经验：[DazzleNodes/Dazzle-ComfyUI-TiledDiffusion](https://github.com/DazzleNodes/Dazzle-ComfyUI-TiledDiffusion)
