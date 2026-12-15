"""Pure-HR window geometry. Coordinates and rectangles are in latent cells."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


WEIGHT_MODES = ("cosine", "tent", "gaussian", "uniform")
REF_WINDOW_MODES = ("auto", "enable", "disable")
REF_ASPECT_TOLERANCE = 0.02
REF_SIZE_RATIOS = (0.75, 4.0 / 3.0)


@dataclass(frozen=True)
class WindowTile:
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def width(self):
        return self.x1 - self.x0


@dataclass(frozen=True)
class WindowedDenseConfig:
    window_px: int = 1536
    window_height_px: int = 0
    min_overlap_px: int = 64
    shift_odd_steps: bool = False
    weight_mode: str = "cosine"
    latent_stride_px: int = 8
    patch_align_px: int = 16
    tile_batch_size: int = 1
    edge_eps: float = 0.0
    ref_window: str = "auto"

    def __post_init__(self):
        if self.latent_stride_px < 1 or self.patch_align_px < 1 or self.patch_align_px % self.latent_stride_px:
            raise ValueError("Patch alignment must be a positive multiple of the latent stride")
        for size in (self.window_px, self.window_height_px or self.window_px):
            if size <= 0 or size % self.patch_align_px:
                raise ValueError(f"Window dimensions must be positive multiples of {self.patch_align_px} px")
            if not 0 <= self.min_overlap_px < size or self.min_overlap_px % self.patch_align_px:
                raise ValueError("Overlap must be patch-aligned and smaller than both window dimensions")
        if self.weight_mode not in WEIGHT_MODES:
            raise ValueError(f"Unknown weight mode {self.weight_mode!r}")
        if self.ref_window not in REF_WINDOW_MODES:
            raise ValueError(f"Unknown reference window mode {self.ref_window!r}")
        if self.tile_batch_size < 1 or not 0 <= self.edge_eps < 0.25:
            raise ValueError("Tile batch size must be positive and edge_eps must be in [0, 0.25)")

    @property
    def window_w_lat(self):
        return self.window_px // self.latent_stride_px

    @property
    def window_h_lat(self):
        return (self.window_height_px or self.window_px) // self.latent_stride_px

    @property
    def min_overlap_lat(self):
        return self.min_overlap_px // self.latent_stride_px

    @property
    def align_lat(self):
        return self.patch_align_px // self.latent_stride_px


def aligned_length(length, alignment):
    return ((length + alignment - 1) // alignment) * alignment


def image_rect(tile, canvas_hw, image_hw):
    """Map tile bounds to inclusive-start/exclusive-end image coordinates, clipping patch padding."""
    def bounds(start, end, cells, pixels):
        lo = min(pixels - 1, max(0, start * pixels // cells))
        hi = min(pixels, (end * pixels + cells - 1) // cells)
        return lo, max(lo + 1, hi)

    return (*bounds(tile.y0, tile.y1, canvas_hw[0], image_hw[0]),
            *bounds(tile.x0, tile.x1, canvas_hw[1], image_hw[1]))


def plan_axis_windows(length, window, min_overlap, *, align=2, shifted=False):
    if min(length, window, align) <= 0 or not 0 <= min_overlap < window:
        raise ValueError("Invalid axis length, window, overlap or alignment")
    if any(value % align for value in (length, window, min_overlap)):
        raise ValueError("Axis length, window and overlap must be patch-aligned")
    if length <= window:
        return [(0, length)]

    span = length - window
    gaps = math.ceil(span / (window - min_overlap))

    def snap(position):
        return min(span, max(0, round(position / align) * align))

    starts = sorted({snap(i * span / gaps) for i in range(gaps + 1)})
    if shifted:
        midpoints = (snap((a + b) / 2) for a, b in zip(starts, starts[1:]))
        starts = sorted({0, span, *midpoints})
    return [(start, start + window) for start in starts]


def plan_window_grid(height_lat, width_lat, config, *, step=0):
    options = dict(align=config.align_lat, shifted=config.shift_odd_steps and step % 2 == 1)
    rows = plan_axis_windows(height_lat, config.window_h_lat, config.min_overlap_lat, **options)
    cols = plan_axis_windows(width_lat, config.window_w_lat, config.min_overlap_lat, **options)
    return [WindowTile(y0, y1, x0, x1) for y0, y1 in rows for x0, x1 in cols]


def reference_matches_aspect(ref_hw, canvas_hw):
    """Whether stretching a reference onto the canvas keeps its proportions."""
    rh, rw = ref_hw
    h, w = canvas_hw
    if min(rh, rw, h, w) < 1:
        return False
    return abs(rw * h - w * rh) <= REF_ASPECT_TOLERANCE * w * rh


def reference_is_aligned(ref_hw, canvas_hw):
    """Same aspect and comparable size: per-tile crops keep the reference's framing."""
    rh, rw = ref_hw
    h, w = canvas_hw
    if not reference_matches_aspect(ref_hw, canvas_hw):
        return False
    return all(REF_SIZE_RATIOS[0] <= ratio <= REF_SIZE_RATIOS[1] for ratio in (rh / h, rw / w))


def reference_decision(ref_hw, canvas_hw, mode):
    """(windowed, reason) for one reference under a `ref_window` mode.

    `auto` windows references that frame the canvas like the source image does,
    `enable` windows every reference that can be stretched without distortion,
    `disable` keeps every reference whole for every window.
    """
    if mode not in REF_WINDOW_MODES:
        raise ValueError(f"Unknown reference window mode {mode!r}")
    if mode == "disable":
        return False, "ref_window=disable"
    if not reference_matches_aspect(ref_hw, canvas_hw):
        return False, "aspect ratio differs from the canvas by over 2%"
    if mode == "enable":
        return True, "ref_window=enable"
    if reference_is_aligned(ref_hw, canvas_hw):
        return True, "same aspect and comparable size"
    low, high = (f"{ratio:.0%}" for ratio in REF_SIZE_RATIOS)
    return False, f"size outside {low}-{high} of the canvas"


def _axis_window_weight(start, end, total, *, mode, edge_eps, device):
    length = end - start
    if length <= 0:
        raise ValueError("Window must contain at least one cell")
    ones = torch.ones(length, dtype=torch.float32, device=device)
    if mode == "uniform":
        return ones
    pos = torch.arange(length, dtype=torch.float32, device=device) + 0.5
    if mode == "gaussian":
        bell = torch.exp(-0.5 * ((pos - length / 2) / (0.28 * length)).square())
        return bell / bell.max()
    if start == 0 and end == total:
        return ones
    half = max(length / 2, 1.0)
    left = (pos / half).clamp(0, 1) if start else ones
    right = ((length - pos) / half).clamp(0, 1) if end < total else ones
    ramp = torch.minimum(left, right)
    if mode == "cosine":
        ramp = 0.5 - 0.5 * torch.cos(math.pi * ramp)
    return edge_eps + (1.0 - edge_eps) * ramp


def window_weight_2d(tile, height_lat, width_lat, config, *, device="cpu"):
    options = dict(mode=config.weight_mode, edge_eps=config.edge_eps, device=device)
    y = _axis_window_weight(tile.y0, tile.y1, height_lat, **options)
    x = _axis_window_weight(tile.x0, tile.x1, width_lat, **options)
    weight = y[:, None] * x[None, :]
    if config.weight_mode == "gaussian":
        weight.clamp_min_(max(1e-4, config.edge_eps))
    return weight


def verify_grid_coverage(height_lat, width_lat, config, steps=8):
    if steps < 1:
        raise ValueError("At least one denoising step is required")
    profiles = {}
    rows = []
    for step in range(steps):
        shifted = bool(config.shift_odd_steps and step % 2)
        if shifted not in profiles:
            tiles = plan_window_grid(height_lat, width_lat, config, step=step)
            weights = torch.zeros((height_lat, width_lat), dtype=torch.float32, device="cpu")
            coverage = torch.zeros_like(weights, dtype=torch.int32)
            for tile in tiles:
                area = (slice(tile.y0, tile.y1), slice(tile.x0, tile.x1))
                weights[area] += window_weight_2d(tile, height_lat, width_lat, config)
                coverage[area] += 1
            if weights.min().item() <= 0 or coverage.min().item() < 1:
                raise ValueError(f"Uncovered latent cell at step {step}")
            profiles[shifted] = dict(
                shifted=shifted, tile_count=len(tiles), min_coverage=int(coverage.min()),
                max_coverage=int(coverage.max()), mean_coverage=float(coverage.float().mean()),
                min_weight_sum=float(weights.min()),
                unique_tile_shapes=[list(s) for s in sorted({(t.height, t.width) for t in tiles})],
            )
        rows.append(dict(step=step, **profiles[shifted]))
    return dict(height_lat=height_lat, width_lat=width_lat, window_lat=config.window_w_lat,
                window_h_lat=config.window_h_lat, window_w_lat=config.window_w_lat,
                min_overlap_lat=config.min_overlap_lat, shift_odd_steps=config.shift_odd_steps,
                weight_mode=config.weight_mode, steps=rows, total_tile_calls=sum(r["tile_count"] for r in rows))


def format_grid_summary(height_px, width_px, config, steps=8, reference_px=None):
    if min(height_px, width_px) <= 0:
        raise ValueError("Canvas dimensions must be positive")
    stride = config.latent_stride_px
    h, w = (aligned_length(n, config.patch_align_px) // stride for n in (height_px, width_px))
    report = verify_grid_coverage(h, w, config, steps)
    report.update(height_px=height_px, width_px=width_px)
    lines = [f"Canvas {height_px} × {width_px} px (H × W), aligned {h} × {w} latent cells",
             f"Window {config.window_h_lat * stride} × {config.window_px} px "
             f"({config.window_h_lat} × {config.window_w_lat} latent), overlap ≥ {config.min_overlap_px} px, "
             f"stride {stride} px, patch alignment {config.patch_align_px} px, {config.weight_mode}"]
    for step, name in enumerate(("even", "odd")):
        tiles = plan_window_grid(h, w, config, step=step)
        ys = sorted({(t.y0, t.y1) for t in tiles})
        xs = sorted({(t.x0, t.x1) for t in tiles})
        report[name + "_tiles"] = len(tiles)
        report[name + "_grid"] = dict(y=ys, x=xs)
        actual = tiles[0]
        lines.append(f"{name.capitalize()}: {len(ys)} × {len(xs)} = {len(tiles)} tiles, "
                     f"each {actual.height} × {actual.width} latent ({actual.height * stride} × {actual.width * stride} px). "
                     f"Y {ys}, X {xs}")
    rows = report["steps"]
    lines.append(f"Coverage {min(r['min_coverage'] for r in rows)}–{max(r['max_coverage'] for r in rows)}, "
                 f"minimum weight sum {min(r['min_weight_sum'] for r in rows):.6g}, "
                 f"{report['total_tile_calls']} tiles over {steps} steps.")
    if reference_px is not None and min(reference_px) > 0:
        windowed, reason = reference_decision(tuple(reference_px), (h * stride, w * stride), config.ref_window)
        report["reference_px"] = tuple(reference_px)
        report["reference_windowed"] = windowed
        outcome = "windowed per tile like the canvas" if windowed else "kept whole in every window"
        suffix = f" [ref_window={config.ref_window}]" if config.ref_window == "auto" else ""
        lines.append(f"Reference {reference_px[0]} × {reference_px[1]} px → {outcome} ({reason}){suffix}.")
    return "\n".join(lines), report
