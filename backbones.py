"""Resolve the spatial geometry ComfyUI presents at the apply_model boundary."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re


@dataclass(frozen=True)
class BackboneSpec:
    family: str
    latent_stride_px: int
    patch_align_px: int
    patch_size: int
    latent_channels: int | None
    latent_is_packed_2x2: bool = False
    vlm_capable: bool = False
    rope_flavour: str = "none"
    disable_qwen21_prefix_cache: bool = False


BACKBONE_PRESETS = {s.family: s for s in (
    BackboneSpec("auto", 8, 16, 2, None),
    BackboneSpec("flux3", 16, 16, 1, 128, True, rope_flavour="flux"),
    BackboneSpec("flux2", 16, 16, 1, 128, True, rope_flavour="flux"),
    BackboneSpec("flux1", 8, 16, 2, 16, rope_flavour="flux"),
    BackboneSpec("krea2", 8, 16, 2, 16, vlm_capable=True, rope_flavour="qwen"),
    BackboneSpec("qwen_image_2_1", 16, 16, 1, 64, vlm_capable=True, rope_flavour="qwen21"),
    BackboneSpec("qwen_image_1x", 8, 16, 2, 16, vlm_capable=True, rope_flavour="qwen"),
    BackboneSpec("sd3", 8, 16, 2, 16),
    BackboneSpec("sdxl_sd15", 8, 8, 1, 4),
    BackboneSpec("wan_5d", 8, 16, 2, 16),
    BackboneSpec("generic", 8, 16, 2, None),
)}

# Preset names used by workflows saved before the FLUX presets were renamed.
LEGACY_BACKBONE_ALIASES = {
    "flux3_klein": "flux3",
    "flux2_klein_9b": "flux2",
}


def _tag(obj):
    cls = type(obj)
    return re.sub(r"[^a-z0-9]", "", (cls.__module__ + "." + cls.__name__).lower())


def _detect(dm, model, fmt, channels, stride, x):
    name = _tag(dm) + " " + _tag(model)
    if "krea" in name:
        return "krea2"
    if (hasattr(dm, "select_prefix_cache") or "qwenimage21" in name or "qwen21" in name
            or (hasattr(dm, "build_sequence") and hasattr(dm, "pe_embedder"))):
        return "qwen_image_2_1"
    if "qwen" in name:
        return "qwen_image_1x"
    if "flux3" in name or "imageklein" in name or "flux3" in _tag(fmt):
        return "flux3"
    if "flux2" in name or (channels == 128 and stride in (None, 16)):
        return "flux2"
    if any(tag in name for tag in ("flux", "chroma", "zimage", "hidream")):
        return "flux1"
    if any(tag in name for tag in ("sd3", "mmdit", "auraflow")):
        return "sd3"
    if "wan" in name or "wan" in _tag(fmt):
        return "wan_5d"
    if channels == 4 or any(tag in name for tag in ("sdxl", "sd15", "unetmodel")):
        return "sdxl_sd15"
    if hasattr(dm, "process_img"):
        return "flux1"
    if x is not None and x.ndim == 5 and (channels == 48 or channels == 16 and x.shape[2] > 1):
        return "wan_5d"
    return "generic"


def resolve_backbone_spec(model_patcher, preset="auto", latent_stride_override=0, patch_align_override=0, input_x=None):
    preset = LEGACY_BACKBONE_ALIASES.get(preset, preset)
    if preset not in BACKBONE_PRESETS:
        raise ValueError(f"Unknown backbone preset {preset!r}")
    if min(latent_stride_override, patch_align_override) < 0:
        raise ValueError("Stride and alignment overrides must be nonnegative")
    model = getattr(model_patcher, "model", None)
    dm = getattr(model, "diffusion_model", None)
    fmt = getattr(model, "latent_format", None)
    channels = input_x.shape[1] if input_x is not None else getattr(fmt, "latent_channels", None)
    ratio = getattr(fmt, "spacial_downscale_ratio", None) or getattr(fmt, "spatial_downscale_ratio", None)
    model_type = getattr(model, "model_type", "")
    cascade = "cascade" in (str(getattr(model_type, "name", model_type)) + _tag(model_type) + _tag(model)).lower()
    family = preset
    if preset == "auto":
        family = "generic" if cascade else _detect(dm, model, fmt, channels, ratio, input_x)
    base = BACKBONE_PRESETS[family]
    channels = channels or base.latent_channels
    stride = base.latent_stride_px
    if family == "qwen_image_2_1" and channels == 16:
        stride = 8
    if (family == "wan_5d" and channels == 48) or (family == "generic" and channels == 128):
        stride = 16
    if preset == "auto" or family in ("generic", "wan_5d", "qwen_image_2_1"):
        stride = int(ratio or stride)
    format_stride = 4 if cascade else stride
    stride = latent_stride_override or format_stride
    if min(stride, format_stride) < 1:
        raise ValueError("Latent compression must be positive")
    packed = channels == 128 and stride == 16
    patch = getattr(dm, "patch_size", None)
    if isinstance(patch, (tuple, list)):
        patch = math.lcm(*patch[-2:])
    if not patch:
        patch = max(1, base.patch_align_px // format_stride)
    patch = 1 if packed else max(1, int(patch))
    alignment = patch_align_override or (stride * patch)
    return replace(base, latent_channels=channels, latent_stride_px=stride,
                   patch_align_px=math.lcm(stride, alignment), patch_size=patch,
                   latent_is_packed_2x2=packed,
                   disable_qwen21_prefix_cache=(
                       hasattr(dm, "select_prefix_cache")
                       or hasattr(dm, "can_cache_prefix")
                       or family == "qwen_image_2_1"
                   ))
