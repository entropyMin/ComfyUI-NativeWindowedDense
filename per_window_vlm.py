"""Encode a source-image crop once per prompt and inject it into its CFG branch."""

from __future__ import annotations

from importlib import import_module
import inspect
import logging

import torch
import torch.nn.functional as F

from .window_grid import image_rect


log = logging.getLogger(__name__)
SPATIAL_CONDITION_KEYS = ("c_concat", "concat_latent_image", "concat_mask", "noise_mask", "denoise_mask", "mask")


def tensor_version(tensor):
    try:
        return tensor._version
    except RuntimeError:  # PyTorch inference tensors do not track versions.
        return None


def sampled_values(tensor):
    """At most 16 evenly strided values in logical row-major order, including for views."""
    tensor = tensor.detach()
    stride = max(1, tensor.numel() // 16)
    if tensor.is_contiguous():
        sample = tensor.view(-1)[::stride][:16]
    else:
        indices = torch.arange(0, min(tensor.numel(), 16 * stride), stride, device=tensor.device)
        coords = []
        for size in reversed(tensor.shape):
            coords.append(indices % size)
            indices = indices // size
        sample = tensor[tuple(reversed(coords))]
    return tuple(sample.tolist())


def _move(value, device, dtype=None):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=dtype if value.is_floating_point() else None)
    if isinstance(value, dict):
        return {k: _move(v, device, dtype) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move(v, device, dtype) for v in value)
    return value


def _extract(value):
    """Accept a Comfy conditioning, node output, or CLIP return_dict result."""
    value = getattr(value, "result", value)
    if isinstance(value, dict):
        return value["cond"], {k: v for k, v in value.items() if k != "cond"}
    if isinstance(value, torch.Tensor):
        return value, {}
    if isinstance(value, (tuple, list)) and value:
        if isinstance(value[0], torch.Tensor) and len(value) == 2:
            meta = value[1] if isinstance(value[1], dict) else {"pooled_output": value[1]}
            return value[0], meta
        return _extract(value[0])
    raise ValueError("The text encoder returned an empty or unrecognized conditioning")


def select_batch_tensor(value, selection, batch_size, branch_size):
    """Comfy conditions can have one row per CFG item or be shared across branches."""
    if value.ndim and value.shape[0] == batch_size:
        return value[selection]
    if value.ndim and value.shape[0] == branch_size and selection.stop - selection.start < branch_size:
        offset = selection.start % branch_size
        return value[offset:offset + selection.stop - selection.start]
    return value


def _select_branch(c, selection, batch_size, branch_size, role_index, role):
    def select(value, key=None):
        if key == "sample_sigmas":
            return value
        if key == "cond_or_uncond":
            return [role]
        if key == "uuids" and isinstance(value, (tuple, list)):
            return value[role_index:role_index + 1]
        if isinstance(value, torch.Tensor):
            if key in SPATIAL_CONDITION_KEYS and value.ndim == 2:
                return value
            return select_batch_tensor(value, selection, batch_size, branch_size)
        if isinstance(value, dict):
            return {k: select(v, k) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(select(v, key) for v in value)
        return value

    result = select(c)
    result.setdefault("transformer_options", {})["cond_or_uncond"] = [role]
    return result


class PerWindowVLMEncoder:
    def __init__(self, source_image, clip, positive_prompt="", negative_prompt="",
                 vlm_max_side_px=1024, vlm_cache_device="cpu", vlm_encoder_mode="auto",
                 per_window_vlm_uncond=False, grounding_px=1024, backbone_family="generic"):
        self.source_image = source_image
        self.clip = clip
        self.prompts = (positive_prompt, negative_prompt)
        self.vlm_max_side_px = vlm_max_side_px
        self.vlm_cache_device = vlm_cache_device
        self.vlm_encoder_mode = vlm_encoder_mode
        self.per_window_vlm_uncond = per_window_vlm_uncond
        self.grounding_px = grounding_px
        self.backbone_family = backbone_family
        self.cache = {}
        self._warned = set()

    def image_fingerprint(self):
        image = self.source_image
        if image.ndim != 4 or min(image.shape) < 1:
            raise ValueError("source_image must be a nonempty ComfyUI IMAGE [B,H,W,C]")
        return (image.data_ptr(), tuple(image.shape), str(image.device), str(image.dtype), tensor_version(image), sampled_values(image))

    def pixel_rect(self, tile, canvas_hw, stride):
        h, w = canvas_hw
        img_h, img_w = self.source_image.shape[1:3]

        if (img_h, img_w) == (h * stride, w * stride) and tile.y1 <= h and tile.x1 <= w:
            return tile.y0 * stride, tile.y1 * stride, tile.x0 * stride, tile.x1 * stride
        return image_rect(tile, canvas_hw, (img_h, img_w))

    def _backend(self):
        mode = self.vlm_encoder_mode
        if mode == "auto":
            mode = {"krea2": "krea2_grounded", "qwen_image_1x": "qwen_image_edit"}.get(
                self.backbone_family, "clip_tokenize"
            )
        names = {"krea2_grounded": ("Krea2EditGroundedEncode",),
                 "qwen_image_edit": ("TextEncodeQwenImageEditPlus", "TextEncodeQwenImageEdit")}.get(mode, ())
        if names:
            try:
                registry = import_module("nodes").NODE_CLASS_MAPPINGS
            except (ImportError, AttributeError):
                registry = {}
            for name in names:
                if name in registry:
                    return mode, registry[name]
        return "clip_tokenize", None

    def _tokenize_crop(self, prompt, crop, *, has_reference_latents=False):
        vision_crop = crop
        kwargs = {}
        if self.backbone_family == "qwen_image_2_1":
            if crop.shape[-1] > 3:
                alpha = crop[..., 3:4]
                vision_crop = (crop[..., :3] * alpha + (1.0 - alpha)).contiguous()
            else:
                vision_crop = crop[..., :3].contiguous()
            kwargs = {"keep_vision": not has_reference_latents, "prevent_empty_text": True}

        def _call(images_arg, extra):
            return self.clip.tokenize(prompt, images=images_arg, **extra)

        if kwargs:
            try:
                return _call([vision_crop], kwargs)
            except TypeError:
                pass
            except (ValueError, RuntimeError, AssertionError):
                pass
        try:
            return _call([vision_crop], {})
        except TypeError as exc:
            if "keyword" in str(exc):
                return self.clip.tokenize(prompt)
        except (ValueError, RuntimeError, AssertionError):
            pass
        # Some vision tokenizers accept individual HWC images in the list.
        if kwargs:
            try:
                return _call([vision_crop[0]], kwargs)
            except TypeError:
                pass
        try:
            return _call([vision_crop[0]], {})
        except TypeError:
            return self.clip.tokenize(prompt)

    def _encode_single_crop(self, role, prompt_text, crop_bhwc, target_device, target_dtype,
                            *, cache_context=None, has_reference_latents=False):
        """Cache native-precision encoder output and deliver the model's (embedding, metadata)."""
        mode, node_class = self._backend()
        encoded = None
        if node_class is not None:
            try:
                node = node_class()
                encode = getattr(node, "encode", None) or node.execute
                if mode == "krea2_grounded":
                    output = encode(self.clip, prompt_text, image=crop_bhwc, grounding_px=self.grounding_px)
                else:
                    params = inspect.signature(encode).parameters
                    kwargs = {"clip": self.clip, "prompt": prompt_text}
                    if "vae" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
                        kwargs["vae"] = None
                    kwargs["image1" if "image1" in params else "image"] = crop_bhwc
                    output = encode(**kwargs)
                encoded = _extract(output)
            except Exception as exc:
                if mode not in self._warned:
                    log.warning("%s crop encoder failed for CFG role %s (%s), using CLIP tokenization", mode, role, exc)
                    self._warned.add(mode)
        if encoded is None:
            mode = "clip_tokenize"
            tokens = self._tokenize_crop(prompt_text, crop_bhwc, has_reference_latents=has_reference_latents)
            if hasattr(self.clip, "encode_from_tokens_scheduled"):
                output = self.clip.encode_from_tokens_scheduled(tokens)
            else:
                output = self.clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
            encoded = _extract(output)
        if cache_context is not None:
            prefix, stride = cache_context
            device = target_device if self.vlm_cache_device == "gpu" else "cpu"
            self.cache[(*prefix, mode, stride)] = _move(encoded, device)
        return _move(encoded, target_device, target_dtype)

    def encode_tile(self, tile, role, canvas_hw, stride, target_device, target_dtype,
                    *, image_index=0, fingerprint=None, has_reference_latents=False):
        rect = self.pixel_rect(tile, canvas_hw, stride)
        prompt = self.prompts[role]
        mode, _ = self._backend()
        fingerprint = self.image_fingerprint() if fingerprint is None else fingerprint
        ref_flag = bool(has_reference_latents) if self.backbone_family == "qwen_image_2_1" else False
        prefix = (rect, role, prompt, (fingerprint, image_index), self.vlm_max_side_px, ref_flag)
        key = (*prefix, mode, stride)
        fallback_key = (*prefix, "clip_tokenize", stride)
        for candidate in (key, fallback_key):
            if candidate in self.cache:
                return _move(self.cache[candidate], target_device, target_dtype)
        y0, y1, x0, x1 = rect
        crop = self.source_image[image_index:image_index + 1, y0:y1, x0:x1, :].contiguous()
        h, w = crop.shape[1:3]
        limit = self.vlm_max_side_px
        if 0 < limit < max(h, w):
            scale = limit / max(h, w)
            size = (max(1, round(h * scale)), max(1, round(w * scale)))
            crop = F.interpolate(crop.movedim(-1, 1), size=size, mode="bilinear",
                                 align_corners=False).movedim(1, -1).contiguous()
        return self._encode_single_crop(role, prompt, crop, target_device, target_dtype,
                                        cache_context=(prefix, stride),
                                        has_reference_latents=has_reference_latents)

    def apply_tile_vlm_conditioning(self, c_tile, tile, role_list, target_device, target_dtype,
                                    *, canvas_hw, stride, batch_size, fingerprint=None,
                                    has_reference_latents=False):
        """Yield (batch slice, conditioning) in the sampler's original CFG/image order."""
        if not role_list or batch_size % len(role_list):
            raise ValueError("cond_or_uncond must describe equally sized contiguous CFG branches")
        branch_size = batch_size // len(role_list)
        image_count = self.source_image.shape[0]
        for branch, role in enumerate(role_list):
            start = branch * branch_size
            active = role == 0 or (role == 1 and self.per_window_vlm_uncond)
            chunk = 1 if active and image_count > 1 else branch_size
            for offset in range(0, branch_size, chunk):
                selection = slice(start + offset, start + offset + chunk)
                cond = _select_branch(c_tile, selection, batch_size, branch_size, branch, role)
                if active:
                    cross, meta = self.encode_tile(tile, role, canvas_hw, stride, target_device, target_dtype,
                                                   image_index=offset % image_count, fingerprint=fingerprint,
                                                   has_reference_latents=has_reference_latents)
                    if cross.shape[0] != 1:
                        raise ValueError("Expected one prompt embedding per source image crop")
                    cond["c_crossattn"] = cross.expand(chunk, *cross.shape[1:])
                    for key in ("pooled_output", "attention_mask", "image_slots"):
                        value = meta.get(key)
                        if isinstance(value, torch.Tensor):
                            if value.ndim == 1:
                                value = value.unsqueeze(0)
                            if value.ndim and value.shape[0] == 1:
                                value = value.expand(chunk, *value.shape[1:])
                        if value is not None:
                            cond[key] = value
                    mask = cond.get("attention_mask")
                    if "attention_mask" not in meta and isinstance(mask, torch.Tensor) and mask.shape[-1] != cross.shape[1]:
                        del cond["attention_mask"]
                    if "image_slots" not in meta and "image_slots" in cond:
                        del cond["image_slots"]
                yield selection, cond
