"""ComfyUI node contracts. The sampler continues to own its global noise and schedule."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
import weakref

import torch

from .backbones import BACKBONE_PRESETS, resolve_backbone_spec
from .per_window_vlm import PerWindowVLMEncoder
from .window_grid import REF_WINDOW_MODES, WEIGHT_MODES, WindowedDenseConfig, format_grid_summary
from .wrapper import WindowedDenseModelWrapper


def _integer(default, low, high, step=1):
    return ("INT", {"default": default, "min": low, "max": high, "step": step})


def _choice(values):
    return (list(values), {"default": next(iter(values))})


def _grid_inputs():
    return {
        "backbone_preset": _choice(BACKBONE_PRESETS),
        "window_px": _integer(1536, 256, 4096, 16),
        "min_overlap_px": _integer(64, 0, 1024, 16),
        "shift_odd_steps": ("BOOLEAN", {"default": False}),
        "weight_mode": _choice(WEIGHT_MODES),
    }


def _grid_options():
    return {
        "window_height_px": _integer(0, 0, 4096, 16),
        "latent_stride_px": _integer(0, 0, 64),
        "patch_align_px": _integer(0, 0, 64),
    }


class NativeWindowedDensePatcher:
    CATEGORY = "model_patches/tiled"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("MODEL", "positive", "negative", "latent_image")
    OUTPUT_TOOLTIPS = (
        "Patched MODEL for KSampler.",
        "Pass-through of the wired positive conditioning; mirrors KSampler's input name.",
        "Pass-through of the wired negative conditioning; mirrors KSampler's input name.",
        "Pass-through of the wired latent canvas; mirrors KSampler's input name.",
    )
    FUNCTION = "patch"
    DESCRIPTION = ("Samples one full-resolution latent with overlapping diffusion windows. "
                   "Optional positive / negative / latent_image inputs pass through to outputs named "
                   "like KSampler's inputs, so one drag connects model, positive, negative and latent_image.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), **_grid_inputs(), "per_window_vlm": ("BOOLEAN", {"default": True})},
            "optional": {
                "source_image": ("IMAGE",), "clip": ("CLIP",),
                "positive_prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "reference_latent": ("LATENT",), "ref_image": ("IMAGE",), "ref_latent": ("LATENT",),
                **_grid_options(),
                "rope_patch": _choice(("disable", "auto", "enable")),
                "vlm_max_side_px": _integer(1024, 0, 4096, 32),
                "vlm_cache_device": _choice(("cpu", "gpu")),
                "vlm_encoder_mode": _choice(("auto", "krea2_grounded", "qwen_image_edit", "clip_tokenize")),
                "per_window_vlm_uncond": ("BOOLEAN", {"default": False}),
                "tile_batch_size": _integer(1, 1, 8),
                "edge_eps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.2, "step": 0.01}),
                "enabled": ("BOOLEAN", {"default": True}),
                # Appended after the original inputs so saved workflows keep their slot and widget order.
                "ref_window": _choice(REF_WINDOW_MODES),
                # Pass-throughs named after KSampler's inputs: the matching outputs connect in one drag.
                "positive": ("CONDITIONING", {"tooltip": "Passed through unchanged to the positive output."}),
                "negative": ("CONDITIONING", {"tooltip": "Passed through unchanged to the negative output."}),
                "latent_image": ("LATENT", {"tooltip": "Passed through unchanged to the latent_image output."}),
            },
        }

    def patch(self, model, backbone_preset="auto", window_px=1536, min_overlap_px=64, shift_odd_steps=False,
              weight_mode="cosine", per_window_vlm=True, source_image=None, clip=None, positive_prompt="",
              negative_prompt="", reference_latent=None, window_height_px=0, latent_stride_px=0, patch_align_px=0,
              rope_patch="disable", vlm_max_side_px=1024, vlm_cache_device="cpu", vlm_encoder_mode="auto",
              per_window_vlm_uncond=False, tile_batch_size=1, edge_eps=0.0, enabled=True,
              ref_window="auto", ref_image=None, ref_latent=None, positive=None, negative=None, latent_image=None):
        model = model.clone()
        # Keep only the base model in the resolver. Holding the patcher would form a wrapper/patcher cycle.
        resolve = partial(resolve_backbone_spec, SimpleNamespace(model=model.model), backbone_preset,
                          latent_stride_px, patch_align_px)
        backbone = resolve()
        config = WindowedDenseConfig(window_px=window_px, window_height_px=window_height_px,
                                     min_overlap_px=min_overlap_px, shift_odd_steps=shift_odd_steps, weight_mode=weight_mode,
                                     latent_stride_px=backbone.latent_stride_px, patch_align_px=backbone.patch_align_px,
                                     tile_batch_size=tile_batch_size, edge_eps=edge_eps, ref_window=ref_window)
        model.model_options = dict(model.model_options)
        if backbone.disable_qwen21_prefix_cache:
            opts = dict(model.model_options.get("transformer_options") or {})
            opts["qwen_image21_cache"] = dict(opts.get("qwen_image21_cache") or {}, device="off")
            model.model_options["transformer_options"] = opts
        encoder = None
        if per_window_vlm and source_image is not None and clip is not None:
            encoder = PerWindowVLMEncoder(source_image, clip, positive_prompt, negative_prompt, vlm_max_side_px,
                                          vlm_cache_device, vlm_encoder_mode, per_window_vlm_uncond,
                                          backbone_family=backbone.family, ref_images=ref_image,
                                          ref_window=ref_window)
        source = normalized = None
        extra_refs = []
        process_in = getattr(getattr(model.model, "latent_format", None), "process_in", None)
        if reference_latent is not None:
            source = reference_latent["samples"]
            normalized = process_in(source) if callable(process_in) else source
        if ref_latent is not None:
            refs = ref_latent["samples"]
            refs = process_in(refs) if callable(process_in) else refs
            # One B=1 entry per reference image, like ComfyUI's own multi-reference nodes emit.
            extra_refs = ([refs[i:i + 1] for i in range(refs.shape[0])]
                          if isinstance(refs, torch.Tensor) and refs.ndim >= 3 and refs.shape[0] > 1 else [refs])
        wrapper = WindowedDenseModelWrapper(config, backbone, prev_wrapper=model.model_options.get("model_function_wrapper"),
                                            vlm_encoder=encoder, reference_latent=normalized, reference_source=source,
                                            ref_latents=extra_refs,
                                            resolve_runtime=resolve, model_identity=id(model.model),
                                            model_patcher_ref=weakref.ref(model),
                                            rope_patch=rope_patch, enabled=enabled)
        model.set_model_unet_function_wrapper(wrapper)
        return model, positive, negative, latent_image


class NativeWindowedDenseGridInfo:
    CATEGORY = "model_patches/tiled"
    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("summary", "even_tiles", "odd_tiles")
    FUNCTION = "inspect_grid"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"height_px": _integer(4096, 1, 32768), "width_px": _integer(4096, 1, 32768), **_grid_inputs()},
            "optional": {**_grid_options(), "model": ("MODEL",), "steps": _integer(8, 1, 1000),
                         "edge_eps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.2, "step": 0.01}),
                         "ref_window": _choice(REF_WINDOW_MODES),
                         "ref_height_px": _integer(0, 0, 32768), "ref_width_px": _integer(0, 0, 32768)},
        }

    def inspect_grid(self, height_px, width_px, backbone_preset="auto", window_px=1536, min_overlap_px=64,
                     shift_odd_steps=False, weight_mode="cosine", window_height_px=0, latent_stride_px=0,
                     patch_align_px=0, model=None, steps=8, edge_eps=0.0,
                     ref_window="auto", ref_height_px=0, ref_width_px=0):
        spec = resolve_backbone_spec(model, backbone_preset, latent_stride_px, patch_align_px)
        config = WindowedDenseConfig(window_px=window_px, window_height_px=window_height_px, min_overlap_px=min_overlap_px,
                                     shift_odd_steps=shift_odd_steps, weight_mode=weight_mode, edge_eps=edge_eps,
                                     latent_stride_px=spec.latent_stride_px, patch_align_px=spec.patch_align_px,
                                     ref_window=ref_window)
        summary, data = format_grid_summary(height_px, width_px, config, steps,
                                            reference_px=(ref_height_px, ref_width_px))
        return summary, data["even_tiles"], data["odd_tiles"]


NODE_CLASS_MAPPINGS = {
    "NativeWindowedDensePatcher": NativeWindowedDensePatcher,
    "NativeWindowedDenseGridInfo": NativeWindowedDenseGridInfo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NativeWindowedDensePatcher": "Native Windowed Dense Patcher",
    "NativeWindowedDenseGridInfo": "Native Windowed Dense Grid Info",
}
