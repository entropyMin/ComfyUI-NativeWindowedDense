"""ComfyUI model_function_wrapper for spatially windowed denoised predictions."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
import logging
import math
from threading import RLock

import torch
import torch.nn.functional as F

from .per_window_vlm import SPATIAL_CONDITION_KEYS, sampled_values, select_batch_tensor, tensor_version
from .window_grid import (
    aligned_length, image_rect, plan_window_grid, reference_decision, reference_matches_aspect, window_weight_2d,
)


log = logging.getLogger(__name__)
REFERENCE_LATENT_KEYS = ("ref_latents", "reference_latents")
_control_lock = RLock()


class StepTracker:
    def __init__(self):
        self._last = {}

    def step_for(self, model_identity, canvas_hw, batch_size, timestep, c):
        opts = c.get("transformer_options", {})
        raw = opts.get("sigmas")
        source = timestep if raw is None else raw
        sigma = float(torch.as_tensor(source).reshape(-1)[0])
        schedule = opts.get("sample_sigmas")
        key = (model_identity, tuple(canvas_hw), batch_size)
        if schedule is not None and len(schedule) >= 2:
            levels = torch.as_tensor(schedule).detach().reshape(-1)[:-1]
            if raw is None and sigma > 1.00001 and float(levels.max()) <= 1.00001:
                sigma /= 1000.0
            step = int((levels - sigma).abs().argmin())
        else:
            previous, step = self._last.get(key, (sigma, 0))
            if not math.isclose(sigma, previous, rel_tol=1e-6, abs_tol=1e-8):
                step = step + 1 if sigma < previous else 0
        self._last[key] = (sigma, step)
        return step


def _map_tensors(value, fn):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map_tensors(v, fn) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_map_tensors(v, fn) for v in value)
    return value


def _extend_edges(value, height, width):
    """Replicate just the trailing edges, for any leading dimensions and dtype."""
    h, w = value.shape[-2:]
    if width > w:
        right = value[..., -1:].expand(*value.shape[:-1], width - w)
        value = torch.cat((value, right), dim=-1)
    if height > h:
        bottom = value[..., -1:, :].expand(*value.shape[:-2], height - h, width)
        value = torch.cat((value, bottom), dim=-2)
    return value


def _crop(value, tile, canvas_hw, *, scaled=False, downsampled=False):
    if value.ndim < 2:
        return value
    h, w = canvas_hw
    sh, sw = value.shape[-2:]
    if sh == 0 or sw == 0:
        return value
    if (sh, sw) == (h, w):
        factor = 1
    elif scaled and sh % h == 0 and sw % w == 0 and sh // h == sw // w:
        factor = sh // h
    elif downsampled and h % sh == 0 and w % sw == 0 and h // sh == w // sw:
        divisor = h // sh
        y, x = tile.y0 // divisor, tile.x0 // divisor
        th, tw = math.ceil(tile.height / divisor), math.ceil(tile.width / divisor)
        return _extend_edges(value[..., y:y + th, x:x + tw], th, tw).contiguous()
    else:
        return value
    view = value[..., tile.y0 * factor:tile.y1 * factor, tile.x0 * factor:tile.x1 * factor]
    return _extend_edges(view, tile.height * factor, tile.width * factor).contiguous()


def _same_latent(a, b):
    """Cheap content match for a wired reference the model already normalized into the conditioning."""
    return (a.ndim == b.ndim and a.shape == b.shape and a.dtype == b.dtype
            and sampled_values(a) == sampled_values(b))


class SpatialConditionSlicer:
    def __init__(self, cache_size=4, ref_window="auto"):
        self.cache_size = cache_size
        self.ref_window = ref_window
        self.resample_cache = {}
        self._logged = set()
        self._windowed = frozenset()

    def _reference(self, ref, canvas_hw, backbone):
        """Resample a windowed reference onto the canvas once (packed 2×2 latents in unpacked space)."""
        if ref.ndim not in (4, 5) or tuple(ref.shape[-2:]) == canvas_hw:
            return ref
        h, w = canvas_hw
        rh, rw = ref.shape[-2:]
        if min(rh, rw) < 1 or not reference_matches_aspect((rh, rw), canvas_hw):
            return ref
        key = (ref.data_ptr(), tuple(ref.shape), str(ref.dtype), str(ref.device), h, w)
        packed = backbone.latent_is_packed_2x2 and ref.ndim == 4 and ref.shape[1] == 128
        fingerprint = (packed, tensor_version(ref), sampled_values(ref))
        hit = self.resample_cache.get(key)
        if hit is not None and hit[0] == fingerprint:
            return hit[1]
        if packed:
            pixels = F.pixel_shuffle(ref, 2)
            resized = F.interpolate(pixels.float(), (2 * h, 2 * w), mode="bilinear", align_corners=False)
            result = F.pixel_unshuffle(resized, 2)
        else:
            planes = ref.reshape(-1, 1, rh, rw)
            resized = F.interpolate(planes.float(), (h, w), mode="bilinear", align_corners=False)
            result = resized.reshape(*ref.shape[:-2], h, w)
        result = result.to(ref.dtype)
        if self.cache_size > 0:
            self.resample_cache.pop(key, None)
            if len(self.resample_cache) >= self.cache_size:
                del self.resample_cache[next(iter(self.resample_cache))]
            self.resample_cache[key] = (fingerprint, result)
        return result

    def _keep_global(self, ref, canvas_hw, reason):
        key = (reason, tuple(ref.shape), canvas_hw)
        if key not in self._logged:
            self._logged.add(key)
            log.info("Keeping reference %s global on canvas %s (%s)", tuple(ref.shape), canvas_hw, reason)

    @staticmethod
    def _merge_wired(refs, src_entries, reference_source, ref_latents):
        """Splice the wired src into the conditioning references, then append the wired refs.

        A raw tensor that the model already normalized into the conditioning is
        replaced rather than duplicated; a batched ref_latent arrives pre-split.
        """
        entries = list(refs) if isinstance(refs, (tuple, list)) else ([] if refs is None else [refs])

        def is_src(ref):
            if ref is reference_source or any(ref is entry for entry in src_entries):
                return True
            src = src_entries[0] if len(src_entries) == 1 else None
            return src is not None and isinstance(ref, torch.Tensor) and _same_latent(ref, src)

        merged, replaced = [], False
        for ref in entries:
            if is_src(ref):
                merged.extend(src_entries)
                replaced = True
            else:
                merged.append(ref)
        if src_entries and not replaced:
            merged[:0] = src_entries
        return merged + list(ref_latents)

    def prepare(self, c, x, backbone, reference_latent=None, reference_source=None, ref_latents=()):
        """Decide per reference whether it follows the canvas windows or stays whole.

        The wired src (`reference_latent`) always follows the canvas when its aspect
        permits; every other reference obeys `ref_window` (auto/enable/disable).
        """
        prepared = dict(c)
        canvas_hw = tuple(x.shape[-2:])
        src_entries = [reference_latent] if reference_latent is not None else []
        wired = {id(entry) for entry in (*src_entries, *ref_latents)}
        present = [key for key in REFERENCE_LATENT_KEYS if prepared.get(key) is not None]
        if src_entries or ref_latents:
            present = present or ["ref_latents"]
            for key in present:
                prepared[key] = self._merge_wired(prepared.get(key), src_entries, reference_source, ref_latents)
        windowed = set()

        def prepare_ref(ref):
            if not isinstance(ref, torch.Tensor) or ref.ndim not in (4, 5):
                return ref
            shape = tuple(ref.shape[-2:])
            if any(ref is entry for entry in src_entries):
                decision = reference_matches_aspect(shape, canvas_hw), "aspect ratio differs from the canvas by over 2%"
            else:
                decision = reference_decision(shape, canvas_hw, self.ref_window)
            if not decision[0]:
                self._keep_global(ref, canvas_hw, decision[1])
                return ref.to(x) if id(ref) in wired else ref
            result = self._reference(ref, canvas_hw, backbone)
            if id(ref) in wired:
                result = result.to(x)
            windowed.add(id(result))
            return result

        for key in present:
            prepared[key] = _map_tensors(prepared[key], prepare_ref)
        self._windowed = frozenset(windowed)
        return prepared

    def _slice_ref_states(self, ref_states, ref_shapes, tile, canvas_hw):
        if (not isinstance(ref_states, torch.Tensor) or ref_states.ndim != 3
                or not isinstance(ref_shapes, (list, tuple)) or not ref_shapes):
            return ref_states, ref_shapes
        lengths = [int(h) * int(w) for h, w in ref_shapes]
        if sum(lengths) != ref_states.shape[1]:
            return ref_states, ref_shapes
        chunks, new_shapes = [], []
        for chunk, (rh, rw) in zip(ref_states.split(lengths, dim=1), ref_shapes):
            rh, rw = int(rh), int(rw)
            if (rh, rw) == canvas_hw:
                grid = chunk.reshape(chunk.shape[0], rh, rw, chunk.shape[2])
                cropped = grid[:, tile.y0:tile.y1, tile.x0:tile.x1, :]
                th, tw = cropped.shape[1], cropped.shape[2]
                chunks.append(cropped.reshape(chunk.shape[0], th * tw, chunk.shape[2]))
                new_shapes.append((th, tw))
            else:
                chunks.append(chunk)
                new_shapes.append((rh, rw))
        out = torch.cat(chunks, dim=1).contiguous()
        return out, type(ref_shapes)(new_shapes)

    def slice(self, c, tile, canvas_hw):
        result = dict(c)
        for key in SPATIAL_CONDITION_KEYS:
            if key in c:
                result[key] = _map_tensors(c[key], lambda v: _crop(v, tile, canvas_hw, scaled=True))
        windowed = self._windowed
        for key in REFERENCE_LATENT_KEYS:
            if key in c:
                result[key] = _map_tensors(
                    c[key], lambda v: _crop(v, tile, canvas_hw)
                    if isinstance(v, torch.Tensor) and v.ndim in (4, 5) and id(v) in windowed else v)
        if "ref_states" in c and "ref_shapes" in c and self.ref_window != "disable":
            result["ref_states"], result["ref_shapes"] = self._slice_ref_states(
                c["ref_states"], c["ref_shapes"], tile, canvas_hw)
        result["transformer_options"] = _map_tensors(
            c.get("transformer_options", {}), lambda v: _crop(v, tile, canvas_hw))
        if isinstance(c.get("control"), dict):
            result["control"] = _map_tensors(c["control"], lambda v: _crop(v, tile, canvas_hw, scaled=True, downsampled=True))
        return result

    @contextmanager
    def control_hints(self, control, tile, canvas_hw, selection, batch_size, branch_size):
        if control is None or isinstance(control, dict):
            yield
            return
        missing = object()
        saved = []
        seen = set()
        with _control_lock:
            try:
                while control is not None and id(control) not in seen:
                    seen.add(id(control))
                    for name in ("cond_hint_original", "cond_hint", "cond_hint_cached", "cached_cond_hint"):
                        value = getattr(control, name, missing)
                        saved.append((control, name, value))
                        if isinstance(value, torch.Tensor):
                            hint = _crop(value, tile, canvas_hw, scaled=True, downsampled=True)
                            if hint is value:
                                if name == "cond_hint_original" and value.ndim >= 3 and min(value.shape[-2:]) > 0:
                                    y0, y1, x0, x1 = image_rect(tile, canvas_hw, value.shape[-2:])
                                    hint = value[..., y0:y1, x0:x1].contiguous()
                                elif name != "cond_hint_original":
                                    hint = None  # Rebuild a differently sized cache from the cropped original.
                            if hint is not None and hint.ndim >= 3:
                                hint = select_batch_tensor(hint, selection, batch_size, branch_size)
                            setattr(control, name, hint)
                    control = getattr(control, "previous_controlnet", None)
                yield
            finally:
                for obj, name, original in reversed(saved):
                    if original is not missing:
                        setattr(obj, name, original)
                    elif hasattr(obj, name):
                        delattr(obj, name)


def _apply_rope(options, tile, backbone):
    key = "rope_options" if backbone.rope_flavour == "flux" else "tile_rope"
    rope = dict(options.get(key, {}))
    for axis, start in (("y", tile.y0), ("x", tile.x0)):
        shift = "shift_" + axis
        rope[shift] = rope.get(shift, 0.0) + start / backbone.patch_size * rope.get("scale_" + axis, 1.0)
    options[key] = rope


class _IncompatibleBatch(Exception):
    """Tile conditionings have to be evaluated at their individual shapes."""


def _merge(values, batch_size, key=None):
    first = values[0]
    if key in ("cond_or_uncond", "uuids"):
        return [item for v in values for item in v]
    if key in ("sample_sigmas", "sigmas"):
        return first
    if isinstance(first, torch.Tensor):
        if any(not isinstance(v, torch.Tensor) or v.shape != first.shape for v in values):
            raise _IncompatibleBatch
        if key in SPATIAL_CONDITION_KEYS and first.ndim == 2:
            # A per-tile HW map has no batch axis. Its caller expects the original rank.
            raise _IncompatibleBatch
        if first.ndim and first.shape[0] in (1, batch_size):
            return torch.cat([v.expand(batch_size, *v.shape[1:]) for v in values])
    elif isinstance(first, dict):
        if any(v.keys() != first.keys() for v in values):
            raise _IncompatibleBatch
        return {k: _merge([v[k] for v in values], batch_size, k) for k in first}
    elif isinstance(first, (list, tuple)):
        if any(len(v) != len(first) for v in values):
            raise _IncompatibleBatch
        return type(first)(_merge(items, batch_size, key) for items in zip(*values))
    if all(v is first for v in values):
        return first
    if isinstance(first, (int, float, str, bool)) and all(v == first for v in values):
        return first
    raise _IncompatibleBatch


class WindowedDenseModelWrapper:
    def __init__(self, config, backbone, *, prev_wrapper=None, enabled=True, rope_patch="disable",
                 vlm_encoder=None, reference_latent=None, reference_source=None, ref_latents=(),
                 resolve_runtime=None, model_identity=None, model_patcher_ref=None):
        self.config = config
        self.backbone = backbone
        self.prev_wrapper = prev_wrapper
        self.enabled = enabled
        self.rope_patch = rope_patch
        self.vlm_encoder = vlm_encoder
        self.reference_latent = reference_latent
        self.reference_source = reference_source
        self.ref_latents = list(ref_latents)
        self.resolve_runtime = resolve_runtime
        self.model_identity = id(self) if model_identity is None else model_identity
        self.model_patcher_ref = model_patcher_ref
        self.step_tracker = StepTracker()
        self.slicer = SpatialConditionSlicer(ref_window=config.ref_window)
        self._specs = {}
        self._weight_cache = (None, {})
        self._vlm_skip_logged = False

    def _execute(self, fn, args):
        if self.prev_wrapper is not None:
            return self.prev_wrapper(fn, args)
        return fn(args["input"], args["timestep"], **args["c"])

    def _geometry(self, x):
        key = (x.ndim, x.shape[1], x.ndim == 5 and x.shape[2] > 1)
        if key not in self._specs:
            spec = self.resolve_runtime(input_x=x) if self.resolve_runtime else self.backbone
            cfg = replace(self.config, latent_stride_px=spec.latent_stride_px, patch_align_px=spec.patch_align_px)
            self._specs[key] = spec, cfg
        return self._specs[key]

    def _prewarm_vlm(self, encoder, tiles, roles, canvas_hw, stride, device, dtype,
                     fingerprint, branch_size, has_reference_latents):
        """Encode all uncached tile crops in one contiguous pass, then restore the DiT on GPU if offloaded."""
        active_roles = [r for r in dict.fromkeys(roles) if r == 0 or (r == 1 and encoder.per_window_vlm_uncond)]
        if not active_roles:
            return
        cache_before = len(encoder.cache)
        image_count = encoder.source_image.shape[0]
        n_imgs = min(branch_size, image_count) if image_count > 1 else 1
        for tile in tiles:
            for role in active_roles:
                for image_index in range(n_imgs):
                    encoder.encode_tile(
                        tile, role, canvas_hw, stride, device, dtype,
                        image_index=image_index, fingerprint=fingerprint,
                        has_reference_latents=has_reference_latents,
                    )
        if len(encoder.cache) > cache_before and self.model_patcher_ref is not None:
            patcher = self.model_patcher_ref()
            if patcher is not None:
                try:
                    mm = import_module("comfy.model_management")
                except ImportError:
                    mm = None
                load_fn = getattr(mm, "load_models_gpu", None)
                if callable(load_fn):
                    load_fn([patcher])

    def _forward_tiles(self, fn, args, tiles, conditions, selection, x, t, canvas_hw, branch_size):
        """One CFG branch, in tile-major order. Incompatible metadata takes the serial path."""
        batch = selection.stop - selection.start
        if len(tiles) > 1:
            try:
                cond = _merge(conditions, batch)
            except _IncompatibleBatch:
                return [self._forward_tiles(fn, args, [tl], [c], selection, x, t, canvas_hw, branch_size)[0]
                        for tl, c in zip(tiles, conditions)]
        else:
            cond = conditions[0]
        inputs = [x[selection, ..., tl.y0:tl.y1, tl.x0:tl.x1] for tl in tiles]
        t_branch = t[selection]
        x_batch = torch.cat(inputs) if len(inputs) > 1 else inputs[0].contiguous()
        t_batch = torch.cat([t_branch] * len(inputs)) if len(inputs) > 1 else t_branch
        call = dict(args, input=x_batch, timestep=t_batch, c=cond)
        roles = cond["transformer_options"].get("cond_or_uncond")
        if roles is not None:
            call["cond_or_uncond"] = roles
        with self.slicer.control_hints(cond.get("control"), tiles[0], canvas_hw, selection, x.shape[0], branch_size):
            result = self._execute(fn, call)
        if result.shape != x_batch.shape:
            raise ValueError(f"Tile prediction shape {tuple(result.shape)} differs from input {tuple(x_batch.shape)}")
        return result.split(batch)

    def __call__(self, model_function, args):
        if not self.enabled:
            return self._execute(model_function, args)
        x, t, c = args["input"], args["timestep"], args["c"]
        if x.ndim not in (4, 5):
            raise ValueError(f"Expected a BCHW or BCTHW latent, received {tuple(x.shape)}")
        backbone, config = self._geometry(x)
        canvas_hw = tuple(x.shape[-2:])
        h, w = (aligned_length(n, config.align_lat) for n in canvas_hw)
        roles = c.get("transformer_options", {}).get("cond_or_uncond")
        if roles is None:
            roles = args.get("cond_or_uncond")
        roles = [int(role) for role in roles] if roles is not None else [0]
        roles = roles or [0]
        encoder = self.vlm_encoder
        if encoder is not None and not (backbone.vlm_capable or backbone.family == "generic"):
            if not self._vlm_skip_logged:
                log.info("%s uses the sampler's text conditioning, skipping per-window image encoding", backbone.family)
                self._vlm_skip_logged = True
            encoder = None
        active_vlm = encoder is not None and (0 in roles or encoder.per_window_vlm_uncond and 1 in roles)
        fits = h <= config.window_h_lat and w <= config.window_w_lat
        if (fits and (h, w) == canvas_hw and not active_vlm
                and self.reference_latent is None and not self.ref_latents):
            return self._execute(model_function, args)
        if x.shape[0] % len(roles):
            raise ValueError("The input batch must contain equally sized CFG branches")
        branch_size = x.shape[0] // len(roles)

        step = self.step_tracker.step_for(self.model_identity, canvas_hw, x.shape[0], t, c) if config.shift_odd_steps else 0
        tiles = plan_window_grid(h, w, config, step=step)
        prepared = self.slicer.prepare(c, x, backbone, self.reference_latent, self.reference_source, self.ref_latents)
        prepared["transformer_options"] = dict(prepared.get("transformer_options", {}), cond_or_uncond=roles)
        x = _extend_edges(x, h, w)
        t = torch.as_tensor(t, device=x.device).reshape(-1)
        if t.numel() != x.shape[0]:
            if t.numel() == 0 or x.shape[0] % t.numel():
                raise ValueError("Timesteps must broadcast over the input batch")
            t = t.repeat(x.shape[0] // t.numel())
        fingerprint = None
        has_refs = any(
            (isinstance(v, torch.Tensor) and v.numel() > 0) or (not isinstance(v, torch.Tensor) and bool(v))
            for v in (prepared.get(k) for k in (*REFERENCE_LATENT_KEYS, "ref_states"))
        )
        if active_vlm:
            encoder.backbone_family = backbone.family
            fingerprint = encoder.image_fingerprint()
            incoming = prepared.get("c_crossattn")
            vlm_dtype = incoming.dtype if isinstance(incoming, torch.Tensor) else x.dtype
            self._prewarm_vlm(
                encoder, tiles, roles, canvas_hw, config.latent_stride_px,
                x.device, vlm_dtype, fingerprint, branch_size, has_refs,
            )
        use_rope = self.rope_patch in ("auto", "enable") and backbone.rope_flavour in ("flux", "qwen", "qwen21")
        control = prepared.get("control")
        cap = 1 if use_rope or (control is not None and not isinstance(control, dict)) else config.tile_batch_size
        if len(tiles) > 1:
            out_num = torch.zeros_like(x, dtype=torch.float32)
            w_den = torch.zeros((h, w), device=x.device, dtype=torch.float32)
            weight_canvas = (h, w, x.device, config)
            previous_canvas, weights = self._weight_cache
            if previous_canvas != weight_canvas:
                weights = {}
                self._weight_cache = weight_canvas, weights

        for start in range(0, len(tiles), cap):
            group = tiles[start:start + cap]  # The planner uses one exact tile shape per grid.
            jobs = []
            for tile in group:
                cond = self.slicer.slice(prepared, tile, canvas_hw)
                if use_rope:
                    _apply_rope(cond["transformer_options"], tile, backbone)
                if active_vlm:
                    incoming = cond.get("c_crossattn")
                    dtype = incoming.dtype if isinstance(incoming, torch.Tensor) else x.dtype
                    branches = list(encoder.apply_tile_vlm_conditioning(
                        cond, tile, roles, x.device, dtype, canvas_hw=canvas_hw, stride=config.latent_stride_px,
                        batch_size=x.shape[0], fingerprint=fingerprint,
                        has_reference_latents=has_refs))
                else:
                    branches = [(slice(0, x.shape[0]), cond)]
                jobs.append(branches)

            by_branch = []
            for branch in zip(*jobs):
                selection = branch[0][0]
                by_branch.append(self._forward_tiles(model_function, args, group, [c for _, c in branch],
                                                     selection, x, t, canvas_hw, branch_size))
            for tile, parts in zip(group, zip(*by_branch)):
                pred = torch.cat(parts) if len(parts) > 1 else parts[0]
                if len(tiles) == 1:
                    return pred[..., :canvas_hw[0], :canvas_hw[1]].to(x)
                weight = weights.get(tile)
                if weight is None:
                    weight = window_weight_2d(tile, h, w, config, device=x.device)
                    weights[tile] = weight
                area = (slice(tile.y0, tile.y1), slice(tile.x0, tile.x1))
                out_num[..., area[0], area[1]] += pred.float() * weight
                w_den[area] += weight
        return (out_num / w_den)[..., :canvas_hw[0], :canvas_hw[1]].to(x)
