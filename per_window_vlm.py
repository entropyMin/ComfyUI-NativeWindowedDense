"""Encode a source-image crop (plus whole or windowed reference images) once per prompt."""

from __future__ import annotations

from importlib import import_module
import inspect
import logging

import torch
import torch.nn.functional as F

from .window_grid import image_rect, reference_decision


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
                 per_window_vlm_uncond=False, grounding_px=1024, backbone_family="generic",
                 ref_images=None, ref_window="auto"):
        self.source_image = source_image
        self.clip = clip
        self.prompts = (positive_prompt, negative_prompt)
        self.vlm_max_side_px = vlm_max_side_px
        self.vlm_cache_device = vlm_cache_device
        self.vlm_encoder_mode = vlm_encoder_mode
        self.per_window_vlm_uncond = per_window_vlm_uncond
        self.grounding_px = grounding_px
        self.backbone_family = backbone_family
        self.ref_images = ref_images
        self.ref_window = ref_window
        self.cache = {}
        self._warned = set()
        self._ref_logged = set()
        self._ref_stamp_cache = (None, None)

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

    def _limit_side(self, crop):
        """Bilinearly shrink a BHWC crop so its longest side fits `vlm_max_side_px`."""
        h, w = crop.shape[1:3]
        limit = self.vlm_max_side_px
        if 0 < limit < max(h, w):
            scale = limit / max(h, w)
            size = (max(1, round(h * scale)), max(1, round(w * scale)))
            crop = F.interpolate(crop.movedim(-1, 1), size=size, mode="bilinear",
                                 align_corners=False).movedim(1, -1).contiguous()
        return crop

    def _vision_image(self, crop):
        """Qwen 2.1 composites RGBA crops over white before tokenization."""
        if self.backbone_family != "qwen_image_2_1":
            return crop.contiguous()
        if crop.shape[-1] > 3:
            alpha = crop[..., 3:4]
            return (crop[..., :3] * alpha + (1.0 - alpha)).contiguous()
        return crop[..., :3].contiguous()

    def _ref_stamp(self):
        image = self.ref_images
        head = (image.data_ptr(), tuple(image.shape), str(image.device), str(image.dtype), tensor_version(image))
        if self._ref_stamp_cache[0] != head:
            self._ref_stamp_cache = (head, sampled_values(image))
        return (*head, self._ref_stamp_cache[1])

    def _ref_key(self, canvas_hw, stride):
        """Cache-key part for the reference batch: (count, windowed, content stamp), or None."""
        image = self.ref_images
        if image is None:
            return None
        if image.ndim != 4 or min(image.shape) < 1:
            raise ValueError("ref_image must be a nonempty ComfyUI IMAGE [B,H,W,C]")
        canvas_px = (canvas_hw[0] * stride, canvas_hw[1] * stride)
        windowed, reason = reference_decision(tuple(image.shape[1:3]), canvas_px, self.ref_window)
        logged = (tuple(image.shape), canvas_px, windowed)
        if logged not in self._ref_logged:
            self._ref_logged.add(logged)
            log.info("%s reference image batch %s on canvas %s px (%s, ref_window=%s)",
                     "Windowing" if windowed else "Keeping whole", tuple(image.shape), canvas_px,
                     reason, self.ref_window)
        return (image.shape[0], windowed, self._ref_stamp())

    def _ref_crops(self, tile, canvas_hw, ref_key):
        """Proportional crops for windowed references, whole images otherwise, shrunk to the VLM side limit."""
        if ref_key is None:
            return ()
        image = self.ref_images
        crops = []
        for index in range(image.shape[0]):
            if ref_key[1]:
                rect = image_rect(tile, canvas_hw, image.shape[1:3])
                crop = image[index:index + 1, rect[0]:rect[1], rect[2]:rect[3]].contiguous()
            else:
                crop = image[index:index + 1].contiguous()
            crops.append(self._limit_side(crop))
        return crops

    def _backend(self):
        mode = self.vlm_encoder_mode
        automatic = mode == "auto"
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
            # Official Krea2 style-reference templates encode image conditions with the
            # Qwen Image Edit Plus node; use it when the custom grounded encoder is absent.
            if automatic and mode == "krea2_grounded":
                for name in ("TextEncodeQwenImageEditPlus", "TextEncodeQwenImageEdit"):
                    if name in registry:
                        return "qwen_image_edit", registry[name]
        return "clip_tokenize", None

    def _tokenize_crop(self, prompt, crop, *, has_reference_latents=False, ref_crops=()):
        vision_crop = self._vision_image(crop)
        refs = [self._vision_image(ref_crop) for ref_crop in ref_crops]
        kwargs = {}
        if self.backbone_family == "qwen_image_2_1":
            kwargs = {"keep_vision": not has_reference_latents, "prevent_empty_text": True}

        def _call(images_arg, extra):
            return self.clip.tokenize(prompt, images=images_arg, **extra)

        # Source crop first, then references; tokenizers that take a single image fall back to the crop alone.
        image_lists = ([vision_crop, *refs], [vision_crop]) if refs else ([vision_crop],)
        for images in image_lists:
            if kwargs:
                try:
                    return _call(images, kwargs)
                except TypeError:
                    pass
                except (ValueError, RuntimeError, AssertionError):
                    pass
            try:
                return _call(images, {})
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
                            *, cache_context=None, has_reference_latents=False, ref_crops=()):
        """Cache native-precision encoder output and deliver the model's (embedding, metadata)."""
        mode, node_class = self._backend()
        encoded = None
        if node_class is not None:
            try:
                node = node_class()
                encode = getattr(node, "encode", None) or node.execute
                if mode == "krea2_grounded":
                    if ref_crops and ("krea2", "refs") not in self._warned:
                        self._warned.add(("krea2", "refs"))
                        log.info("Krea2 grounded encoding takes one image; reference images apply to latents only")
                    output = encode(self.clip, prompt_text, image=crop_bhwc, grounding_px=self.grounding_px)
                else:
                    params = inspect.signature(encode).parameters
                    kwargs = {"clip": self.clip, "prompt": prompt_text}
                    if "vae" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
                        kwargs["vae"] = None
                    kwargs["image1" if "image1" in params else "image"] = crop_bhwc
                    slots = [name for name in ("image2", "image3") if name in params]
                    for name, ref_crop in zip(slots, ref_crops):
                        kwargs[name] = ref_crop
                    if ref_crops and (len(ref_crops) > len(slots) or not slots) and (mode, "refs") not in self._warned:
                        self._warned.add((mode, "refs"))
                        log.info("%s crop encoder takes %d reference image(s); extra references apply to latents only",
                                 mode, len(slots))
                    output = encode(**kwargs)
                encoded = _extract(output)
            except Exception as exc:
                if mode not in self._warned:
                    log.warning("%s crop encoder failed for CFG role %s (%s), using CLIP tokenization", mode, role, exc)
                    self._warned.add(mode)
        if encoded is None:
            mode = "clip_tokenize"
            tokens = self._tokenize_crop(prompt_text, crop_bhwc, has_reference_latents=has_reference_latents,
                                         ref_crops=ref_crops)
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
        prefix = (rect, role, prompt, (fingerprint, image_index), self.vlm_max_side_px, ref_flag,
                   self._ref_key(canvas_hw, stride))
        key = (*prefix, mode, stride)
        fallback_key = (*prefix, "clip_tokenize", stride)
        for candidate in (key, fallback_key):
            if candidate in self.cache:
                return _move(self.cache[candidate], target_device, target_dtype)
        y0, y1, x0, x1 = rect
        crop = self.source_image[image_index:image_index + 1, y0:y1, x0:x1, :].contiguous()
        crop = self._limit_side(crop)
        return self._encode_single_crop(role, prompt, crop, target_device, target_dtype,
                                        cache_context=(prefix, stride),
                                        has_reference_latents=has_reference_latents,
                                        ref_crops=self._ref_crops(tile, canvas_hw, prefix[-1]))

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
