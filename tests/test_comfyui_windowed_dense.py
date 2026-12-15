"""Self-contained CPU contracts for ComfyUI-NativeWindowedDense."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F


PLUGIN = Path(__file__).resolve().parents[1]
if str(PLUGIN.parent) not in sys.path:
    sys.path.insert(0, str(PLUGIN.parent))
PACKAGE = PLUGIN.name
plugin = importlib.import_module(PACKAGE)
grid = importlib.import_module(PACKAGE + ".window_grid")
backbones = importlib.import_module(PACKAGE + ".backbones")
wrapper = importlib.import_module(PACKAGE + ".wrapper")
vlm = importlib.import_module(PACKAGE + ".per_window_vlm")
Patcher = plugin.NODE_CLASS_MAPPINGS["NativeWindowedDensePatcher"]
GridInfo = plugin.NODE_CLASS_MAPPINGS["NativeWindowedDenseGridInfo"]


class ModelPatcher:
    def __init__(self, dm, fmt, model_type="FLOW"):
        self.model = SimpleNamespace(diffusion_model=dm, latent_format=fmt, model_type=model_type)
        self.model_options = {}

    def clone(self):
        # Deliberately share the options to exercise nested copy-on-write.
        return copy.copy(self)

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn


def model(name="Unknown", channels=None, ratio=None, *, module="mock_dit", model_type="FLOW", **attributes):
    dm = type(name, (), dict(attributes, __module__=module))()
    fmt = SimpleNamespace(latent_channels=channels, spacial_downscale_ratio=ratio)
    return ModelPatcher(dm, fmt, model_type)


def patch_model(patcher=None, **kwargs):
    patched = Patcher().patch(patcher or model(), **kwargs)[0]
    return patched.model_options["model_function_wrapper"]


def args(x, c=None, sigma=1.0, **extra):
    return dict(input=x, timestep=torch.tensor([sigma], device="cpu"), c={} if c is None else c, **extra)


def registry(**entries):
    nodes = ModuleType("nodes")
    nodes.NODE_CLASS_MAPPINGS = entries
    return patch.dict(sys.modules, nodes=nodes)


def coords(tiles):
    return [(t.y0, t.y1, t.x0, t.x1) for t in tiles]


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 2))
    unittest.addModuleCleanup(torch.set_num_threads, threads)


class GridTests(unittest.TestCase):
    def test_node_contract_and_defaults(self):
        self.assertEqual(set(plugin.__all__), {"NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"})
        self.assertEqual(set(plugin.NODE_CLASS_MAPPINGS), set(plugin.NODE_DISPLAY_NAME_MAPPINGS))
        self.assertEqual((Patcher.CATEGORY, Patcher.RETURN_TYPES, Patcher.FUNCTION),
                         ("model_patches/tiled", ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT"), "patch"))
        self.assertEqual(Patcher.RETURN_NAMES, ("MODEL", "positive", "negative", "latent_image"))
        ui = Patcher.INPUT_TYPES()
        defaults = {key: field[1]["default"] for fields in ui.values() for key, field in fields.items()
                    if len(field) > 1 and "default" in field[1]}
        for key, value in dict(window_px=1536, min_overlap_px=64, shift_odd_steps=False, per_window_vlm=True,
                               weight_mode="cosine", rope_patch="disable", per_window_vlm_uncond=False,
                               vlm_cache_device="cpu", window_height_px=0, tile_batch_size=1,
                               ref_window="auto").items():
            self.assertEqual(defaults[key], value)
        self.assertEqual(ui["required"]["weight_mode"][0], ["cosine", "tent", "gaussian", "uniform"])
        self.assertEqual(ui["optional"]["ref_window"][0], ["auto", "enable", "disable"])
        self.assertEqual({key: ui["optional"][key] for key in ("ref_image", "ref_latent")},
                         {"ref_image": ("IMAGE",), "ref_latent": ("LATENT",)})
        # Pass-through inputs mirror KSampler's input names and sit after the original slots.
        self.assertEqual([key for key in ui["optional"]][-3:], ["positive", "negative", "latent_image"])
        self.assertEqual([ui["optional"][key][0] for key in ("positive", "negative", "latent_image")],
                         ["CONDITIONING", "CONDITIONING", "LATENT"])
        self.assertEqual(tuple(ui["required"]["backbone_preset"][0]), tuple(backbones.BACKBONE_PRESETS))
        config = grid.WindowedDenseConfig()
        for key in ("window_px", "min_overlap_px", "shift_odd_steps", "weight_mode", "window_height_px"):
            self.assertEqual(getattr(config, key), defaults[key])
        self.assertEqual(GridInfo.RETURN_NAMES, ("summary", "even_tiles", "odd_tiles"))

    def test_sampler_inputs_pass_through_unchanged(self):
        p = model()
        positive, negative = object(), object()
        latent = {"samples": torch.zeros(1, 16, 8, 8)}
        outputs = Patcher().patch(p, positive=positive, negative=negative, latent_image=latent)
        self.assertEqual(len(outputs), 4)
        patched, pos, neg, lat = outputs
        self.assertIs(pos, positive)
        self.assertIs(neg, negative)
        self.assertIs(lat, latent)
        self.assertIsNot(patched, p)
        self.assertIn("model_function_wrapper", patched.model_options)
        # Unwired pass-throughs stay None so their outputs are simply left unconnected.
        self.assertEqual(Patcher().patch(model())[1:], (None, None, None))

    def test_axis_invariants_coverage_and_shifted_seam_midpoints(self):
        for align in (1, 2, 4):
            for length in (8, 14, 31, 47):
                for window, overlap in ((8, 0), (8, 3)):
                    L, W, OV = length * align, window * align, overlap * align
                    even = grid.plan_axis_windows(L, W, OV, align=align, shifted=False)
                    odd = grid.plan_axis_windows(L, W, OV, align=align, shifted=True)
                    for spans in (even, odd):
                        self.assertEqual(spans[0][0], 0)
                        self.assertEqual(spans[-1][1], L)
                        for a, b in spans:
                            self.assertEqual((b - a), min(L, W))
                            self.assertEqual(a % align, 0)
                        for (a0, b0), (a1, b1) in zip(spans[:-1], spans[1:]):
                            self.assertGreaterEqual(b0 - a1, 0)
                    for (a0, b0), (a1, b1) in zip(even[:-1], even[1:]):
                        self.assertGreaterEqual(b0 - a1, OV)
                        seam_mid = 0.5 * (b0 + a1)
                        self.assertTrue(
                            any(abs(0.5 * (oa + ob) - seam_mid) <= 0.5 * align for oa, ob in odd),
                            msg=f"No odd window centered near seam {seam_mid}",
                        )

    def test_cosine_and_tent_weight_profiles_and_border_preservation(self):
        for h, w, size, overlap, stride in ((16, 20, 64, 16, 8), (32, 48, 128, 32, 8), (128, 128, 1536, 64, 16)):
            for mode in ("cosine", "tent"):
                for eps in (0.0, 0.125):
                    cfg = grid.WindowedDenseConfig(
                        window_px=size, min_overlap_px=overlap, shift_odd_steps=True,
                        weight_mode=mode, edge_eps=eps, latent_stride_px=stride, patch_align_px=16,
                    )
                    report = grid.verify_grid_coverage(h, w, cfg, steps=4)
                    self.assertTrue(all(s["min_coverage"] >= 1 and s["min_weight_sum"] > 0 for s in report["steps"]))
                    tiles = grid.plan_window_grid(h, w, cfg, step=0)
                    tl_corner = tiles[0]
                    w_corner = grid.window_weight_2d(tl_corner, h, w, cfg)
                    self.assertTrue(torch.allclose(w_corner[0, 0], torch.tensor(1.0)))
                    for tl in tiles:
                        w2d = grid.window_weight_2d(tl, h, w, cfg)
                        self.assertGreaterEqual(float(w2d.min()), eps * eps - 1e-6)
                        self.assertLessEqual(float(w2d.max()), 1.0 + 1e-6)
                        # Interior Y-edge meets outer X-border (wx=1.0) at expected boundary value
                        if tl.y0 > 0 and tl.y1 < h and tl.x0 == 0:
                            expected_mid = (
                                0.5 - 0.5 * math.cos(math.pi * (0.5 / (tl.height * 0.5)))
                                if mode == "cosine"
                                else (0.5 / (tl.height * 0.5))
                            )
                            expected_edge = eps + (1.0 - eps) * expected_mid
                            self.assertAlmostEqual(float(w2d[0, 0]), expected_edge, places=5)

    def test_example_workflows_json_contracts(self):
        ui = Patcher.INPUT_TYPES()
        conn_types = {"MODEL", "IMAGE", "CLIP", "LATENT", "CONDITIONING"}
        wfields = [k for grp in ("required", "optional") for k, f in ui[grp].items()
                   if (f[0] if not isinstance(f[0], list) else "CHOICE") not in conn_types]
        examples = (
            ("flux2_klein_9b_base_windowed_edit.json", "flux2"),
            ("flux2_klein_9b_base_windowed_multi_reference_edit.json", "flux2"),
            ("flux3_windowed_edit.json", "flux3"),
            ("flux3_windowed_multi_reference_edit.json", "flux3"),
            ("flux1_windowed_img2img.json", "flux1"),
            ("krea2_windowed_edit.json", "krea2"),
            ("krea2_windowed_multi_reference_edit.json", "krea2"),
            ("qwen_image_2_1_turbo_bf16_windowed_edit.json", "qwen_image_2_1"),
            ("qwen_image_2_1_turbo_bf16_windowed_multi_reference_edit.json", "qwen_image_2_1"),
            ("qwen_image_2_1_bf16_windowed_edit.json", "qwen_image_2_1"),
            ("qwen_image_2_1_bf16_windowed_multi_reference_edit.json", "qwen_image_2_1"),
            ("qwen_image_edit_2511_windowed_edit.json", "qwen_image_1x"),
            ("qwen_image_edit_2511_windowed_multi_reference_edit.json", "qwen_image_1x"),
            ("sd3_windowed_img2img.json", "sd3"),
            ("sdxl_windowed_img2img.json", "sdxl_sd15"),
            ("wan_5d_windowed_t2v.json", "wan_5d"),
        )
        multi_reference = {
            "flux2_klein_9b_base_windowed_multi_reference_edit.json",
            "flux3_windowed_multi_reference_edit.json",
            "krea2_windowed_multi_reference_edit.json",
            "qwen_image_2_1_turbo_bf16_windowed_multi_reference_edit.json",
            "qwen_image_2_1_bf16_windowed_multi_reference_edit.json",
            "qwen_image_edit_2511_windowed_multi_reference_edit.json",
        }
        # Every concrete backbone family ships an example; auto/generic reuse them with another preset.
        self.assertEqual({preset for _, preset in examples},
                         set(backbones.BACKBONE_PRESETS) - {"auto", "generic"})
        self.assertEqual({p.name for p in (PLUGIN / "examples").glob("*.json")}, {f for f, _ in examples})
        for fname, expected_preset in examples:
            with self.subTest(workflow=fname):
                data = json.loads((PLUGIN / "examples" / fname).read_text(encoding="utf-8"))
                by_id = {n["id"]: n for n in data["nodes"]}
                self.assertEqual(len(by_id), len(data["nodes"]), "duplicate node ids")
                types = {n["type"] for n in data["nodes"]}
                # Examples encode/decode with the plain VAE nodes by default, never the tiled variants.
                self.assertIn("VAEDecode", types)
                self.assertFalse(types & {"VAEEncodeTiled", "VAEDecodeTiled"}, types)
                self.assertEqual(data["last_node_id"], max(by_id))
                self.assertEqual(data["last_link_id"], max(l[0] for l in data["links"]))
                for lid, src, sslot, dst, dslot, ltype in data["links"]:
                    self.assertIn(lid, by_id[src]["outputs"][sslot]["links"])
                    self.assertEqual(by_id[dst]["inputs"][dslot]["link"], lid)
                    self.assertEqual(by_id[src]["outputs"][sslot]["type"], ltype)
                    self.assertEqual(by_id[dst]["inputs"][dslot]["type"], ltype)
                self.assertEqual(sorted(l[0] for l in data["links"]), list(range(1, data["last_link_id"] + 1)))
                self.assertEqual(sorted(by_id), list(range(1, data["last_node_id"] + 1)))
                patchers = [n for n in data["nodes"] if n["type"] == "NativeWindowedDensePatcher"]
                self.assertEqual(len(patchers), 1)
                self.assertEqual(len(patchers[0]["widgets_values"]), len(wfields))
                self.assertEqual(patchers[0]["widgets_values"][0], expected_preset)
                # The patcher mirrors KSampler's four inputs so one drag wires model/positive/negative/latent_image.
                patcher = patchers[0]
                self.assertEqual([o["name"] for o in patcher["outputs"]],
                                 ["MODEL", "positive", "negative", "latent_image"])
                self.assertEqual([i["name"] for i in patcher["inputs"]][-3:], ["positive", "negative", "latent_image"])
                manual_sigmas = [n for n in data["nodes"] if n["type"] == "ManualSigmas"]
                if manual_sigmas:
                    # Qwen-Image 2.1 Turbo follows the official 8-step schedule pipeline.
                    self.assertEqual(len(manual_sigmas), 1)
                    self.assertEqual(manual_sigmas[0]["widgets_values"],
                                     ["1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"])
                    self.assertEqual(sum(n["type"] == "KSampler" for n in data["nodes"]), 0)
                    guider, = [n for n in data["nodes"] if n["type"] == "CFGGuider"]
                    self.assertEqual(guider["widgets_values"], [1.0])
                    custom, = [n for n in data["nodes"] if n["type"] == "SamplerCustomAdvanced"]
                    for slot in (0, 1, 2):
                        lid = guider["inputs"][slot]["link"]
                        self.assertEqual([(l[1], l[2]) for l in data["links"] if l[0] == lid],
                                         [(patcher["id"], slot)])
                    lid = custom["inputs"][4]["link"]
                    self.assertEqual([(l[1], l[2]) for l in data["links"] if l[0] == lid],
                                     [(patcher["id"], 3)])
                    for slot in (0, 1, 2, 3):
                        self.assertIsNotNone(custom["inputs"][slot]["link"])
                    select, = [n for n in data["nodes"] if n["type"] == "KSamplerSelect"]
                    self.assertEqual(select["widgets_values"], ["euler"])
                else:
                    samplers = [n for n in data["nodes"] if n["type"] == "KSampler"]
                    self.assertEqual(len(samplers), 1)
                    expected_sampler = {
                        "flux2_klein_9b_base_windowed_edit.json": [20, 5.0, "euler", "simple"],
                        "flux2_klein_9b_base_windowed_multi_reference_edit.json": [20, 5.0, "euler", "simple"],
                        "flux3_windowed_edit.json": [50, 1.0, "euler", "simple"],
                        "flux3_windowed_multi_reference_edit.json": [50, 1.0, "euler", "simple"],
                        "flux1_windowed_img2img.json": [20, 1.0, "euler", "simple"],
                        "krea2_windowed_edit.json": [8, 1.0, "euler", "simple"],
                        "krea2_windowed_multi_reference_edit.json": [8, 1.0, "euler", "simple"],
                        "qwen_image_2_1_bf16_windowed_edit.json": [25, 1.0, "euler", "simple"],
                        "qwen_image_2_1_bf16_windowed_multi_reference_edit.json": [25, 1.0, "euler", "simple"],
                        "qwen_image_edit_2511_windowed_edit.json": [40, 3.0, "euler", "simple"],
                        "qwen_image_edit_2511_windowed_multi_reference_edit.json": [40, 3.0, "euler", "simple"],
                        "sd3_windowed_img2img.json": [20, 4.0, "euler", "sgm_uniform"],
                        "sdxl_windowed_img2img.json": [25, 8.0, "euler", "normal"],
                        "wan_5d_windowed_t2v.json": [30, 6.0, "uni_pc", "simple"],
                    }
                    self.assertEqual(samplers[0]["widgets_values"][2:6], expected_sampler[fname])
                    for slot, name in enumerate(("model", "positive", "negative", "latent_image")):
                        lid = samplers[0]["inputs"][slot]["link"]
                        self.assertEqual(samplers[0]["inputs"][slot]["name"], name)
                        self.assertEqual([(l[1], l[2]) for l in data["links"] if l[0] == lid],
                                         [(patcher["id"], slot)])
                    if fname.startswith("sd3_"):
                        self.assertIn("CheckpointLoaderSimple", types)
                        self.assertNotIn("TripleCLIPLoader", types)
                    if fname.startswith("krea2_"):
                        lora, = [n for n in data["nodes"] if n["type"] == "LoraLoaderModelOnly"]
                        self.assertEqual(lora["widgets_values"],
                                         ["krea2_general_edit_v2.safetensors", 1.0])
                        flux_sampling, = [n for n in data["nodes"] if n["type"] == "ModelSamplingFlux"]
                        self.assertEqual(flux_sampling["widgets_values"], [1.15, 0.5, 1024, 1024])
                        method, = [n for n in data["nodes"]
                                   if n["type"] == "FluxKontextMultiReferenceLatentMethod"]
                        self.assertEqual(method["widgets_values"], ["index"])
                    if fname.startswith("wan_5d_"):
                        shift, = [n for n in data["nodes"] if n["type"] == "ModelSamplingSD3"]
                        self.assertEqual(shift["widgets_values"], [8.0])
                if fname != "wan_5d_windowed_t2v.json":
                    # Edit/img2img examples output at the source latent size, never a fixed empty canvas.
                    self.assertFalse(types & {"EmptyLatentImage", "EmptyFlux2LatentImage", "EmptySD3LatentImage",
                                              "EmptyHunyuanLatentVideo"}, types)
                    canvas_link = next(i["link"] for i in patcher["inputs"] if i["name"] == "latent_image")
                    canvas = next(l for l in data["links"] if l[0] == canvas_link)
                    encoder = by_id[canvas[1]]
                    if fname.startswith("qwen_image_2_1"):
                        # Official edit template: VAE connected, resolution=0, node latent as the canvas.
                        self.assertEqual(encoder["type"], "TextEncodeQwenImage21")
                        self.assertEqual(encoder["widgets_values"][2], 0)
                        self.assertIsNotNone(encoder["inputs"][1]["link"])
                    else:
                        self.assertEqual(encoder["type"], "VAEEncode")
                        pixels = next(i["link"] for i in encoder["inputs"] if i["name"] == "pixels")
                        self.assertEqual(by_id[next(l[1] for l in data["links"] if l[0] == pixels)]["type"], "LoadImage")
                if fname in multi_reference:
                    self.assertGreaterEqual(sum(n["type"] == "LoadImage" for n in data["nodes"]), 2)
                    if not fname.startswith("qwen_image_2_1"):
                        self.assertGreaterEqual(sum(n["type"] == "VAEEncode" for n in data["nodes"]), 2)
                    handled = sum(n["type"] == "ReferenceLatent" for n in data["nodes"])
                    handled += sum(1 for i in patcher["inputs"]
                                   if i["name"] in ("reference_latent", "ref_latent", "ref_image") and i["link"] is not None)
                    for node in data["nodes"]:
                        if node["type"] == "TextEncodeQwenImage21":
                            handled += sum(1 for i in node["inputs"]
                                           if i["name"] == "images.image_2" and i["link"] is not None)
                        if node["type"] == "TextEncodeQwenImageEditPlus":
                            handled += sum(1 for i in node["inputs"]
                                           if i["name"] == "image2" and i["link"] is not None)
                    self.assertGreaterEqual(handled, 2)

    def test_rectangular_window_gaussian_uniform_and_preview(self):
        common = dict(window_px=64, window_height_px=32, min_overlap_px=16, shift_odd_steps=True)
        for mode in ("gaussian", "uniform"):
            cfg = grid.WindowedDenseConfig(weight_mode=mode, edge_eps=0.11, **common)
            tiles = grid.plan_window_grid(12, 18, cfg)
            self.assertTrue(all((t.height, t.width) == (4, 8) for t in tiles))
            weight = grid.window_weight_2d(tiles[0], 12, 18, cfg)
            self.assertEqual(weight.dtype, torch.float32)
            self.assertEqual(float(weight.max()), 1)
            if mode == "uniform":
                self.assertTrue(torch.equal(weight, torch.ones_like(weight)))
            else:
                y, x = torch.meshgrid(torch.arange(4) - 1.5, torch.arange(8) - 3.5, indexing="ij")
                bell = torch.exp(-0.5 * ((y / (0.28 * 4)) ** 2 + (x / (0.28 * 8)) ** 2))
                torch.testing.assert_close(weight, (bell / bell.max()).clamp_min(0.11))
                self.assertGreater(float(weight.min()), 0)
            text, data = grid.format_grid_summary(89, 141, cfg, steps=3)
            self.assertEqual((data["height_lat"], data["width_lat"]), (12, 18))
            self.assertIn("4 × 8 latent", text)
            self.assertEqual(data["even_tiles"], len(tiles))
            self.assertEqual(data["odd_tiles"], len(grid.plan_window_grid(12, 18, cfg, step=1)))
            self.assertTrue(all(step["min_weight_sum"] > 0 for step in data["steps"]))
            self.assertEqual(GridInfo().inspect_grid(89, 141, backbone_preset="krea2", weight_mode=mode,
                                                     edge_eps=0.11, steps=3, **common),
                             (text, data["even_tiles"], data["odd_tiles"]))

    def test_invalid_geometry_gives_actionable_error(self):
        for kw in ({"window_height_px": -16}, {"min_overlap_px": 65}, {"window_height_px": 64},
                   {"weight_mode": "other"}, {"patch_align_px": 11}, {"tile_batch_size": 0}, {"edge_eps": 1},
                   {"ref_window": "sometimes"}):
            with self.assertRaises(ValueError):
                grid.WindowedDenseConfig(**kw)
        with self.assertRaises(ValueError):
            grid.plan_axis_windows(17, 12, 2, align=2)
        with self.assertRaises(ValueError):
            grid.reference_decision((4, 4), (8, 8), "sometimes")

    def test_reference_decision_thresholds_and_grid_info_preview(self):
        self.assertTrue(grid.reference_is_aligned((6, 9), (8, 12)))
        self.assertTrue(grid.reference_is_aligned((4000, 3000), (4096, 3072)))
        self.assertFalse(grid.reference_is_aligned((4, 6), (8, 12)))  # half the canvas
        self.assertFalse(grid.reference_is_aligned((6, 6), (8, 12)))  # other aspect
        self.assertEqual(grid.reference_decision((4, 6), (8, 12), "auto"),
                         (False, "size outside 75%-133% of the canvas"))
        self.assertEqual(grid.reference_decision((4, 6), (8, 12), "enable"), (True, "ref_window=enable"))
        self.assertEqual(grid.reference_decision((8, 12), (8, 12), "disable"), (False, "ref_window=disable"))
        self.assertEqual(grid.reference_decision((8, 12), (8, 12), "auto"), (True, "same aspect and comparable size"))
        self.assertEqual(grid.reference_decision((6, 6), (8, 12), "enable")[0], False)  # never distorted
        base = dict(backbone_preset="flux2", window_px=1536, min_overlap_px=64)
        plain, _, _ = GridInfo().inspect_grid(4096, 4096, **base)
        self.assertNotIn("Reference", plain)
        for ref_hw, mode, text in (
            ((2048, 2048), "auto", "Reference 2048 × 2048 px → kept whole in every window "
                                   "(size outside 75%-133% of the canvas) [ref_window=auto]."),
            ((2048, 2048), "enable", "Reference 2048 × 2048 px → windowed per tile like the canvas (ref_window=enable)."),
            ((4096, 2048), "enable", "→ kept whole in every window (aspect ratio differs from the canvas by over 2%)"),
            ((4000, 4000), "auto", "→ windowed per tile like the canvas (same aspect and comparable size) [ref_window=auto]."),
            ((4096, 4096), "disable", "→ kept whole in every window (ref_window=disable)."),
        ):
            with self.subTest(ref=ref_hw, mode=mode):
                summary, _, _ = GridInfo().inspect_grid(4096, 4096, ref_height_px=ref_hw[0], ref_width_px=ref_hw[1],
                                                        ref_window=mode, **base)
                self.assertIn(text, summary)
                self.assertEqual(summary.count("Reference"), 1)
        summary, report = grid.format_grid_summary(
            4096, 4096, grid.WindowedDenseConfig(latent_stride_px=16, patch_align_px=16),
            reference_px=(4096, 4096))
        self.assertEqual((report["reference_px"], report["reference_windowed"]), ((4096, 4096), True))
        self.assertIn("Reference 4096 × 4096 px → windowed per tile like the canvas", summary)


class BackboneTests(unittest.TestCase):
    def test_auto_detection_on_comfy_model_metadata_and_runtime_tensors(self):
        cases = [
            ("Flux2", "comfy.ldm.flux.model", 128, 16, (1, 128, 4, 4), {}, "flux2", 1, "flux"),
            ("Klein", "comfy.ldm.flux3.model", 128, 16, (1, 128, 4, 4), {}, "flux3", 1, "flux"),
            ("Transformer", "comfy.ldm.krea2.model", 16, 8, (1, 16, 1, 8, 8), {"patch_size": 2}, "krea2", 2, "qwen"),
            ("DiT", "image", 64, 16, (1, 64, 1, 4, 4),
             {"select_prefix_cache": None, "pe_embedder": object(), "build_sequence": None}, "qwen_image_2_1", 1, "qwen21"),
            ("QwenImage21", "image", 16, 8, (1, 16, 8, 8), {}, "qwen_image_2_1", 2, "qwen21"),
            ("QwenImage", "image", 16, 8, (1, 16, 1, 8, 8), {}, "qwen_image_1x", 2, "qwen"),
            ("DiT", "image", 16, 8, (1, 16, 8, 8), {"process_img": None}, "flux1", 2, "flux"),
            ("MMDiT", "comfy.ldm.modules", 16, 8, (1, 16, 8, 8), {}, "sd3", 2, "none"),
            ("UNetModel", "comfy.ldm", 4, 8, (1, 4, 8, 8), {}, "sdxl_sd15", 1, "none"),
            ("WanModel", "comfy.ldm.wan", 16, 8, (1, 16, 5, 8, 8), {"patch_size": (1, 2, 2)}, "wan_5d", 2, "none"),
            ("WanModel", "comfy.ldm.wan", 48, 16, (1, 48, 5, 4, 4), {}, "wan_5d", 1, "none"),
        ]
        for name, module, ch, ratio, shape, attrs, family, patch_size, rope in cases:
            with self.subTest(family=family, shape=shape):
                p = model(name, ch, ratio, module=module, **attrs)
                spec = backbones.resolve_backbone_spec(p, input_x=torch.zeros(shape))
                self.assertEqual((spec.family, spec.latent_stride_px, spec.patch_size, spec.rope_flavour),
                                 (family, ratio, patch_size, rope))
                self.assertEqual(spec.patch_align_px, ratio * patch_size)
                self.assertEqual(spec.latent_is_packed_2x2, ch == 128)
                self.assertEqual(spec.vlm_capable, family in ("krea2", "qwen_image_2_1", "qwen_image_1x"))
                self.assertEqual(spec.disable_qwen21_prefix_cache, family == "qwen_image_2_1")

    def test_legacy_flux_preset_names_alias_new_families(self):
        for legacy, family in (("flux2_klein_9b", "flux2"), ("flux3_klein", "flux3")):
            with self.subTest(preset=legacy):
                spec = backbones.resolve_backbone_spec(model(), legacy)
                self.assertEqual(spec.family, family)
                self.assertEqual((spec.latent_channels, spec.latent_stride_px, spec.patch_size), (128, 16, 1))
        self.assertNotIn("flux2_klein_9b", backbones.BACKBONE_PRESETS)
        self.assertNotIn("flux3_klein", backbones.BACKBONE_PRESETS)
        self.assertEqual(tuple(backbones.BACKBONE_PRESETS)[:3], ("auto", "flux3", "flux2"))

    def test_cascade_stride_overrides_generic_and_runtime_only_packed(self):
        self.assertEqual(backbones.resolve_backbone_spec(model(channels=4, model_type="STABLE_CASCADE")).latent_stride_px, 4)
        p = model(channels=16, ratio=8, patch_size=(1, 2, 3))
        self.assertEqual(backbones.resolve_backbone_spec(p, "generic").patch_size, 6)
        spec = backbones.resolve_backbone_spec(p, "generic", 12, 16)
        self.assertGreaterEqual(spec.patch_align_px, 16)
        self.assertEqual(spec.patch_align_px % 12, 0)
        spec = backbones.resolve_backbone_spec(model("Flux", 16, 8), latent_stride_override=12)
        self.assertEqual((spec.patch_size, spec.patch_align_px), (2, 24))
        bare = model()
        run = patch_model(bare)
        packed, cfg = run._geometry(torch.zeros(1, 128, 4, 4))
        self.assertTrue(packed.latent_is_packed_2x2)
        self.assertEqual((packed.family, cfg.latent_stride_px), ("flux2", 16))
        self.assertEqual(backbones.resolve_backbone_spec(model("QwenImage21", 16), "qwen_image_2_1").patch_size, 2)

    def test_qwen_cache_guard_on_clone_only_and_chained_wrapper_capture(self):
        p = model("DiT", 64, 16, select_prefix_cache=None, build_sequence=None, pe_embedder=None)
        prior = lambda fn, call: fn(call["input"], call["timestep"], **call["c"])
        cache = {"device": "auto", "retain": 7}
        opts = {"qwen_image21_cache": cache, "untouched": True}
        p.model_options = {"model_function_wrapper": prior, "transformer_options": opts}
        clone = Patcher().patch(p)[0]
        self.assertIsNot(p, clone)
        self.assertIs(clone.model_options["model_function_wrapper"].prev_wrapper, prior)
        self.assertEqual(clone.model_options["transformer_options"]["qwen_image21_cache"], {"device": "off", "retain": 7})
        self.assertIs(p.model_options["transformer_options"], opts)
        self.assertEqual(cache["device"], "auto")
        p.model_options = {}
        clone = Patcher().patch(p)[0]
        self.assertEqual(clone.model_options["transformer_options"]["qwen_image21_cache"], {"device": "off"})
        self.assertEqual(p.model_options, {})


class StepAndSamplerTests(unittest.TestCase):
    def test_tracker_schedule_priority_mid_schedule_cfg_tolerance_and_reset(self):
        tracker = wrapper.StepTracker()
        def step(t, opts, identity="m", hw=(12, 16), batch=2):
            return tracker.step_for(identity, hw, batch, torch.tensor([t]), {"transformer_options": opts})
        schedule = torch.tensor([1.0, 0.75, 0.5, 0.25, 0])
        self.assertEqual(step(1000, {"sample_sigmas": schedule, "sigmas": torch.tensor([0.50000005])}), 2)
        self.assertEqual(step(751, {"sample_sigmas": schedule.tolist()}), 1)
        self.assertEqual(step(750, {"sample_sigmas": [0.75, 0.5, 0]}), 0)
        self.assertEqual(step(0.26, {"sample_sigmas": schedule}), 3)
        self.assertEqual([step(v, {}, "other") for v in (1, 1, 0.7, 0.70000005, 0.4, 1, 1)], [0, 0, 1, 1, 2, 0, 0])
        self.assertEqual(step(0.4, {}, "other", batch=1), 0)
        self.assertEqual(step(0.4, {}, "other", hw=(10, 10)), 0)

    def test_wrapper_grid_parity_for_repeated_cfg_passes(self):
        coord = torch.arange(12 * 16).reshape(1, 1, 12, 16).float()
        for shift in (False, True):
            run = patch_model(model("Krea2", 16, 8), window_px=64, min_overlap_px=16, shift_odd_steps=shift)
            for sigma, expected_step in ((1, 0), (1, 0), (0.75, 1), (0.75, 1), (0.5, 2), (1, 0)):
                seen = []
                def forward(x, t, **c):
                    seen.append(divmod(int(x[0, 0, 0, 0]), 16))
                    return x
                run(forward, args(coord, {"transformer_options": {"sigmas": [sigma]}}, sigma * 1000))
                expected = grid.plan_window_grid(12, 16, run.config, step=expected_step)
                self.assertEqual(seen, [(tl.y0, tl.x0) for tl in expected])

    def test_denoised_and_euler_trajectory_match_r43_velocity_blending(self):
        generator = torch.Generator(device="cpu").manual_seed(8743)
        for family, shape, stride, align in (
            ("flux2", (1, 128, 128, 128), 16, 16),
            ("flux3", (1, 128, 128, 128), 16, 16),
            ("krea2", (1, 16, 1, 256, 256), 8, 16),
            ("qwen_image_2_1", (1, 64, 1, 128, 128), 16, 16),
            ("sdxl_sd15", (1, 4, 192, 320), 8, 8),
            ("flux1", (1, 16, 192, 320), 8, 16),
        ):
            with self.subTest(family=family):
                h, w = shape[-2:]
                noise = torch.randn(shape, generator=generator)
                source = torch.randn(shape, generator=generator)
                kw = dict(window_px=1536, min_overlap_px=64, tile_batch_size=2, shift_odd_steps=True)
                ref_cfg = grid.WindowedDenseConfig(**kw, latent_stride_px=stride, patch_align_px=align)
                run = patch_model(model(), backbone_preset=family, **kw)
                origin = (torch.arange(h)[:, None] * w + torch.arange(w)).reshape(1, 1, h, w)
                def velocity(x, src, bias):
                    return x * 0.3125 - src * 0.25 + bias
                def apply_model(x, sigma, reference_latents, transformer_options):
                    first = transformer_options["origin"][:, 0, 0, 0]
                    bias = (first / (h * w)).reshape(-1, *([1] * (x.ndim - 1)))
                    s = sigma.reshape(-1, *([1] * (x.ndim - 1)))
                    return x - s * velocity(x, reference_latents[0], bias)
                sigmas = [1.0, 0.625, 0.0]
                state = noise.clone()
                ref_state = noise.clone()
                for i, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
                    c = {"reference_latents": [source], "transformer_options": {"origin": origin, "sample_sigmas": sigmas}}
                    denoised = run(apply_model, args(state, c, sigma))
                    # Reference FP32 velocity-blending Euler step
                    v_num = torch.zeros_like(ref_state, dtype=torch.float32)
                    w_den = torch.zeros((h, w), dtype=torch.float32)
                    for tl in grid.plan_window_grid(h, w, ref_cfg, step=i):
                        x_t = ref_state[..., tl.y0:tl.y1, tl.x0:tl.x1]
                        s_t = source[..., tl.y0:tl.y1, tl.x0:tl.x1]
                        v_t = velocity(x_t, s_t, (tl.y0 * w + tl.x0) / (h * w))
                        w2d = grid.window_weight_2d(tl, h, w, ref_cfg)
                        v_num[..., tl.y0:tl.y1, tl.x0:tl.x1] += v_t.float() * w2d
                        w_den[tl.y0:tl.y1, tl.x0:tl.x1] += w2d
                    v_blend = v_num / w_den
                    ref_denoised = ref_state.float() - sigma * v_blend
                    torch.testing.assert_close(denoised, ref_denoised, atol=2e-6, rtol=1e-6)
                    state = state + ((state - denoised) / sigma) * (following - sigma)
                    ref_state = ref_state + ((ref_state - ref_denoised) / sigma) * (following - sigma)
                torch.testing.assert_close(state, ref_state, atol=2e-6, rtol=1e-6)


class SpatialTests(unittest.TestCase):
    def test_matching_global_and_nonspatial_references_and_nested_masks(self):
        h, w = 8, 12
        x = torch.arange(2 * 3 * h * w).reshape(1, 2, 3, h, w).float()
        image = torch.arange(2 * h * 2 * w).reshape(1, 2 * h, 2 * w)
        global_ref = torch.zeros(1, 2, 3, 4, 10)
        embedding = torch.zeros(1, h, w)  # A token tensor can coincidentally end in (h, w).
        refs = [x, global_ref, embedding]
        options = {"krea2_edit": {"source_latent": x}, "sigmas": torch.tensor([1.0])}
        c = dict(reference_latents=refs, c_concat=x, concat_latent_image=x, noise_mask=image,
                 concat_mask=image, denoise_mask=image, mask=image, transformer_options=options)
        run = patch_model(model("WanModel", 16, 8), window_px=32, min_overlap_px=16)
        for sigma in (1, 0.75):
            tiles = iter(grid.plan_window_grid(h, w, run.config))
            def forward(latent, t, **cond):
                tile = next(tiles)
                expected = x[..., tile.y0:tile.y1, tile.x0:tile.x1]
                pixel_mask = image[..., 2 * tile.y0:2 * tile.y1, 2 * tile.x0:2 * tile.x1]
                for value in (cond["reference_latents"][0], cond["transformer_options"]["krea2_edit"]["source_latent"],
                              cond["c_concat"], cond["concat_latent_image"]):
                    self.assertTrue(torch.equal(value, expected))
                    self.assertTrue(value.is_contiguous())
                for key in ("mask", "noise_mask", "denoise_mask", "concat_mask"):
                    self.assertTrue(torch.equal(cond[key], pixel_mask))
                self.assertIs(cond["reference_latents"][1], global_ref)
                self.assertIs(cond["reference_latents"][2], embedding)
                self.assertIsNot(cond["transformer_options"]["krea2_edit"], options["krea2_edit"])
                return latent
            if sigma == 1:
                with self.assertLogs(wrapper.log, "INFO") as messages:
                    run(forward, args(x, c, sigma))
                self.assertEqual(len(messages.output), 1)
            else:
                with self.assertNoLogs(wrapper.log, "INFO"):
                    run(forward, args(x, c, sigma))
            self.assertIsNone(next(tiles, None))
        self.assertIs(c["reference_latents"], refs)
        self.assertIs(c["transformer_options"], options)
        self.assertIs(options["krea2_edit"]["source_latent"], x)
        self.assertNotIn("cond_or_uncond", options)

    def test_packed_1024_reference_resized_in_unpacked_space_and_cached(self):
        def pack_pixels(fine):
            b, channels, h, w = fine.shape
            return fine.reshape(b, channels, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(
                b, channels * 4, h // 2, w // 2)
        axis = torch.linspace(-1, 1, 128)
        fine = (axis[:, None] + 3 * axis[None, :]).expand(1, 32, 128, 128).clone()
        fine[:, 0] = 3.5
        source = pack_pixels(fine)
        expected = pack_pixels(F.interpolate(fine, size=(256, 256), mode="bilinear", align_corners=False))
        naive = F.interpolate(source, size=(128, 128), mode="bilinear", align_corners=False)
        self.assertGreater(float((naive - expected).abs().max()), 1e-2)
        p = model("Flux2", 128, 16)
        run = patch_model(p, ref_window="enable")
        x = torch.zeros(1, 128, 128, 128)
        with patch.object(wrapper.F, "interpolate", wraps=F.interpolate) as resize:
            for sigma in (1, 0.6):
                tiles = iter(grid.plan_window_grid(128, 128, run.config))
                def forward(latent, t, reference_latents, **kw):
                    tl = next(tiles)
                    self.assertTrue(torch.equal(reference_latents[0], expected[..., tl.y0:tl.y1, tl.x0:tl.x1]))
                    return latent
                run(forward, args(x, {"reference_latents": [source]}, sigma))
            self.assertEqual(resize.call_count, 1)
            source[0, 0, 0, 0] += 1
            run(lambda latent, t, **kw: latent, args(x, {"reference_latents": [source]}))
            self.assertEqual(resize.call_count, 2)
        self.assertEqual(len(run.slicer.resample_cache), 1)

    def test_planar_5d_resample_fifo_fingerprint_and_aspect_threshold(self):
        spec = backbones.BACKBONE_PRESETS["krea2"]
        slicer = wrapper.SpatialConditionSlicer(cache_size=2, ref_window="enable")
        x = torch.zeros(1, 2, 3, 8, 12)
        sources = [torch.arange(36).reshape(1, 1, 3, 2, 6).repeat_interleave(2, dim=-2).float() + i for i in range(3)]
        handles = []
        for value in sources:
            expected = F.interpolate(value.flatten(0, 1), (8, 12), mode="bilinear", align_corners=False).reshape(1, 1, 3, 8, 12)
            actual = slicer.prepare({"reference_latents": [value]}, x, spec)["reference_latents"][0]
            torch.testing.assert_close(actual, expected)
            handles.append(actual)
        self.assertEqual(len(slicer.resample_cache), 2)
        self.assertFalse(any(key[0] == sources[0].data_ptr() for key in slicer.resample_cache))
        self.assertIs(slicer.prepare({"reference_latents": [sources[1]]}, x, spec)["reference_latents"][0], handles[1])
        with torch.inference_mode():
            ref = sources[0].clone()
            first = slicer.prepare({"reference_latents": ref}, x, spec)["reference_latents"]
            ref[..., 0, 0] += 1
            second = slicer.prepare({"reference_latents": ref}, x, spec)["reference_latents"]
            self.assertFalse(torch.equal(first, second))
        square = torch.zeros(1, 1, 50, 50)
        for width, expected in ((102, (50, 50)), (103, (100, 103))):
            reference = torch.zeros(1, 1, 100, width)
            prepared = slicer.prepare({"reference_latents": reference}, square, spec)
            self.assertEqual(tuple(prepared["reference_latents"].shape[-2:]), expected)

    def test_wired_reference_normalized_once_prepended_and_deduplicated(self):
        p = model("Krea2", 16, 8)
        p.model.latent_format.process_in = Mock(side_effect=lambda z: z + 2)
        raw = torch.ones(1, 16, 1, 4, 8)
        x, other = torch.zeros_like(raw), torch.full_like(raw, 7)
        run = patch_model(p, window_px=32, min_overlap_px=0, reference_latent={"samples": raw})
        for refs in ([other], [run.reference_latent, other], [raw, other]):
            def forward(latent, t, reference_latents, **kw):
                self.assertEqual(len(reference_latents), 2)
                self.assertTrue((reference_latents[0] == 3).all())
                self.assertTrue((reference_latents[1] == 7).all())
                return latent
            run(forward, args(x, {"reference_latents": refs}))
        p.model.latent_format.process_in.assert_called_once_with(raw)
        single = patch_model(p, reference_latent={"samples": raw})
        result = single(lambda z, t, ref_latents, **kw: z + ref_latents[0], args(x))
        self.assertTrue(torch.equal(result, raw + 2))

    def test_comfyui_runtime_ref_latents_key_packed_resampling_flux3_states_and_qwen21(self):
        # Verify real ComfyUI runtime key `ref_latents` is resampled & sliced per tile
        p = model("Flux2", 128, 16)
        run = patch_model(p, window_px=1024, min_overlap_px=0, ref_window="enable")
        x = torch.zeros(1, 128, 128, 128)
        half_ref = torch.ones(1, 128, 64, 64)
        seen_shapes = []
        def forward_f2(z, t, ref_latents, **kw):
            seen_shapes.append(tuple(ref_latents[0].shape))
            self.assertEqual(tuple(ref_latents[0].shape), tuple(z.shape))
            return z
        run(forward_f2, args(x, {"ref_latents": [half_ref]}))
        self.assertEqual(len(seen_shapes), 4)

        # Verify Flux3 pre-encoded ref_states + ref_shapes slicing
        run_f3 = patch_model(model("Flux3", 128, 16), window_px=1024, min_overlap_px=0)
        ref_states = torch.arange(128 * 128 * 4, dtype=torch.float32).reshape(1, 128 * 128, 4)
        other_states = torch.ones(1, 16, 4)
        packed_states = torch.cat([ref_states, other_states], dim=1)
        def forward_f3(z, t, ref_states, ref_shapes, **kw):
            self.assertEqual(len(ref_shapes), 2)
            self.assertEqual(tuple(ref_shapes[0]), tuple(z.shape[-2:]))
            self.assertEqual(tuple(ref_shapes[1]), (4, 4))
            self.assertEqual(ref_states.shape[1], z.shape[-2] * z.shape[-1] + 16)
            return z
        run_f3(forward_f3, args(x, {"ref_states": packed_states, "ref_shapes": [(128, 128), (4, 4)]}))

        # Verify `ref_latents` triggers keep_vision=False on Qwen2.1
        calls = []
        class Qwen21RefClip:
            def tokenize(self, prompt, *, images, keep_vision, prevent_empty_text):
                calls.append(keep_vision)
                return keep_vision
            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.ones(1, 8, 3), {}]]
        qrun = patch_model(backbone_preset="qwen_image_2_1", source_image=source_image(64, 64),
                           clip=Qwen21RefClip(), window_px=1024, min_overlap_px=0)
        qx = torch.zeros(1, 64, 4, 4)
        qrun(lambda z, t, **kw: z, args(qx, {"ref_latents": [qx]}))
        self.assertEqual(calls, [False])

    def test_control_chain_sliced_and_all_hints_restored_even_on_failure(self):
        h, w = 8, 12
        image = torch.arange(4 * h * 4 * w).reshape(1, 1, 4 * h, 4 * w)
        cached = image[..., ::4, ::4]
        previous = SimpleNamespace(cond_hint_original=image[..., :19, :29] + 1, cond_hint=None, previous_controlnet=None)
        control = SimpleNamespace(cond_hint_original=image, cond_hint=cached, previous_controlnet=previous)
        previous_original = previous.cond_hint_original
        run = patch_model(model("Flux", 16, 8), window_px=48, min_overlap_px=16, tile_batch_size=3)
        for fail in (False, True):
            tiles = iter(grid.plan_window_grid(h, w, run.config))
            def forward(x, t, **cond):
                self.assertIs(cond["control"], control)
                tile = next(tiles)
                area = image[..., 4 * tile.y0:4 * tile.y1, 4 * tile.x0:4 * tile.x1]
                self.assertTrue(torch.equal(control.cond_hint_original, area))
                reference_area = previous_original[..., 19 * tile.y0 // h:(19 * tile.y1 + h - 1) // h,
                                                   29 * tile.x0 // w:(29 * tile.x1 + w - 1) // w]
                self.assertTrue(torch.equal(previous.cond_hint_original, reference_area))
                self.assertTrue(torch.equal(control.cond_hint, cached[..., tile.y0:tile.y1, tile.x0:tile.x1]))
                control.cond_hint = torch.tensor([99])
                previous.cond_hint = torch.tensor([88])
                previous.cached_cond_hint = torch.tensor([77])
                if fail:
                    raise RuntimeError("interrupted model")
                return x
            call = args(torch.zeros(1, 16, h, w), {"control": control})
            if fail:
                with self.assertRaisesRegex(RuntimeError, "interrupted model"):
                    run(forward, call)
            else:
                run(forward, call)
                self.assertIsNone(next(tiles, None))
            self.assertIs(control.cond_hint_original, image)
            self.assertIs(control.cond_hint, cached)
            self.assertIs(previous.cond_hint_original, previous_original)
            self.assertIsNone(previous.cond_hint)
            self.assertFalse(hasattr(previous, "cached_cond_hint"))

    def test_materialized_control_residuals_include_downsampled_features(self):
        x = torch.arange(8 * 12).reshape(1, 1, 8, 12).float()
        half = x[..., ::2, ::2]
        control = {"input": [x, None], "output": [half]}
        run = patch_model(model("SD3", 16, 8), window_px=32, min_overlap_px=0)
        tiles = iter(grid.plan_window_grid(8, 12, run.config))
        def forward(z, t, **c):
            tl = next(tiles)
            self.assertTrue(torch.equal(c["control"]["input"][0], z))
            self.assertTrue(torch.equal(c["control"]["output"][0], half[..., tl.y0//2:tl.y1//2, tl.x0//2:tl.x1//2]))
            self.assertIsNone(c["control"]["input"][1])
            return z
        run(forward, args(x, {"control": control}))
        self.assertIs(control["output"][0], half)

    def test_reference_window_modes_window_or_keep_each_reference_for_every_tile(self):
        spec = backbones.BACKBONE_PRESETS["krea2"]
        x = torch.zeros(1, 16, 1, 8, 12)
        canvas = (8, 12)
        tile = grid.WindowTile(0, 4, 0, 6)
        aligned = torch.arange(16 * 6 * 9).reshape(1, 16, 6, 9).float()
        resized_aligned = F.interpolate(aligned.reshape(-1, 1, 6, 9), canvas, mode="bilinear",
                                        align_corners=False).reshape(1, 16, *canvas)
        small = torch.arange(16 * 4 * 6).reshape(1, 16, 4, 6).float()
        wide = torch.arange(16 * 8 * 9).reshape(1, 16, 8, 9).float()

        def prepare_slice(ref, mode):
            slicer = wrapper.SpatialConditionSlicer(ref_window=mode)
            prepared = slicer.prepare({"reference_latents": [ref]}, x, spec)
            return slicer, prepared["reference_latents"][0], slicer.slice(prepared, tile, canvas)["reference_latents"][0]

        # auto: same aspect AND comparable size follows the canvas tiles.
        slicer, stored, sliced = prepare_slice(aligned, "auto")
        torch.testing.assert_close(stored, resized_aligned)
        torch.testing.assert_close(sliced, resized_aligned[..., :4, :6])
        self.assertIsNot(sliced, stored)

        # auto: a same-aspect reference half the canvas size is kept whole, with one log line.
        slicer = wrapper.SpatialConditionSlicer(ref_window="auto")
        with self.assertLogs(wrapper.log, "INFO") as logged:
            prepared = slicer.prepare({"reference_latents": [small]}, x, spec)
            for _ in range(2):
                kept = slicer.slice(prepared, tile, canvas)["reference_latents"][0]
        self.assertIn("size outside 75%-133% of the canvas", "\n".join(logged.output))
        self.assertEqual(sum("Keeping reference" in line for line in logged.output), 1)
        self.assertIs(prepared["reference_latents"][0], small)
        self.assertIs(kept, small)
        self.assertFalse(slicer.resample_cache)

        # A reference with a different aspect is never stretched, even with ref_window=enable.
        _, stored, sliced = prepare_slice(wide, "auto")
        self.assertIs(stored, wide)
        self.assertIs(sliced, wide)
        _, stored, sliced = prepare_slice(wide, "enable")
        self.assertIs(stored, wide)
        self.assertIs(sliced, wide)

        # enable forces windowing for any same-aspect reference regardless of its size.
        _, stored, sliced = prepare_slice(small, "enable")
        resized_small = F.interpolate(small.reshape(-1, 1, 4, 6), canvas, mode="bilinear",
                                      align_corners=False).reshape(1, 16, *canvas)
        torch.testing.assert_close(stored, resized_small)
        torch.testing.assert_close(sliced, resized_small[..., :4, :6])

        # disable keeps every reference whole, including one that auto would window.
        _, stored, sliced = prepare_slice(aligned, "disable")
        self.assertIs(stored, aligned)
        self.assertIs(sliced, aligned)

        # The wired src always follows the canvas when its aspect permits, even with disable.
        slicer = wrapper.SpatialConditionSlicer(ref_window="disable")
        prepared = slicer.prepare({"reference_latents": [small]}, x, spec,
                                  reference_latent=aligned, reference_source=aligned)
        refs = prepared["reference_latents"]
        self.assertEqual(len(refs), 2)
        torch.testing.assert_close(refs[0], resized_aligned)
        self.assertIs(refs[1], small)
        sliced_refs = slicer.slice(prepared, tile, canvas)["reference_latents"]
        torch.testing.assert_close(sliced_refs[0], resized_aligned[..., :4, :6])
        self.assertIs(sliced_refs[1], small)

        # Flux3-style pre-encoded reference states are sliced only when windowing is allowed.
        states = torch.arange(8 * 12 + 16, dtype=torch.float32).reshape(1, -1, 1).expand(1, -1, 4).contiguous()
        c = {"ref_states": states, "ref_shapes": [(8, 12), (4, 4)]}
        kept = wrapper.SpatialConditionSlicer(ref_window="disable").slice(c, tile, canvas)
        self.assertIs(kept["ref_states"], states)
        self.assertEqual(kept["ref_shapes"], [(8, 12), (4, 4)])
        cropped = wrapper.SpatialConditionSlicer(ref_window="enable").slice(c, tile, canvas)
        self.assertEqual(cropped["ref_shapes"], [(4, 6), (4, 4)])
        expected_states = torch.cat([
            states[0, :96].reshape(1, 8, 12, 4)[:, :4, :6].reshape(1, 24, 4),
            states[0, 96:].reshape(1, 16, 4),
        ], dim=1)
        torch.testing.assert_close(cropped["ref_states"], expected_states)


class CropClip:
    def __init__(self, variable=True):
        self.calls = []
        self.variable = variable

    def tokenize(self, prompt, *, images):
        crop, = images
        self.calls.append((prompt, crop.clone()))
        return prompt, float(crop.reshape(-1)[0])

    def encode_from_tokens_scheduled(self, tokens):
        prompt, first = tokens
        negative = prompt.startswith("neg")
        length = 9 if negative else (180 if self.variable and first > 0 else 77)
        score = -2.0 if negative else 2.0 + first
        return [[torch.full((1, length, 3), score),
                 {"attention_mask": torch.ones(1, length, dtype=torch.bool), "pooled_output": torch.tensor([[score]])}]]


def source_image(h, w):
    return torch.linspace(0, 1, h * w * 3).reshape(1, h, w, 3)


class VLMTests(unittest.TestCase):
    def test_shifted_grid_reuses_anchored_crops_and_repeated_even_grid(self):
        img, clip = source_image(64, 96), CropClip()
        kw = dict(window_px=48, min_overlap_px=16, shift_odd_steps=True)
        run = patch_model(model("Krea2", 16, 8), source_image=img, clip=clip, **kw)
        ref = grid.WindowedDenseConfig(**kw)
        x = torch.zeros(1, 16, 1, 8, 12)
        unique = {}
        with registry():
            for step, sigma in enumerate((1.0, 0.75, 0.5)):
                for tile in grid.plan_window_grid(8, 12, ref, step=step):
                    unique[tile] = img[:, 8 * tile.y0:8 * tile.y1, 8 * tile.x0:8 * tile.x1]
                run(lambda z, t, **c: z, args(x, sigma=sigma))
                self.assertEqual(len(clip.calls), len(unique))
                for (_, actual), expected in zip(clip.calls, unique.values()):
                    self.assertTrue(torch.equal(actual, expected))

    def test_missing_wiring_disabled_vlm_and_unconditional_only_keep_incoming_tokens(self):
        x = torch.zeros(1, 16, 1, 4, 4)
        text = torch.ones(1, 9, 4)
        clip, img = CropClip(), source_image(32, 32)
        for image_arg, clip_arg, enabled, role in ((img, None, True, 0), (None, clip, True, 0),
                                                   (img, clip, False, 0), (img, clip, True, 1)):
            run = patch_model(backbone_preset="krea2", source_image=image_arg, clip=clip_arg, per_window_vlm=enabled)
            def forward(z, t, c_crossattn, **kw):
                self.assertIs(c_crossattn, text)
                return z
            self.assertIs(run(forward, args(x, {"c_crossattn": text}, cond_or_uncond=[role])), x)
        self.assertEqual(clip.calls, [])

    def test_krea_qwen_precise_crop_cache_and_split_cfg_with_unequal_lengths(self):
        for name, ch, stride in (("Krea2", 16, 8), ("QwenImage21", 64, 16)):
            with self.subTest(model=name), registry():
                clip = CropClip()
                img = source_image(8 * stride, 12 * stride)
                run = patch_model(model(name, ch, stride), window_px=64, min_overlap_px=16, tile_batch_size=3,
                                  source_image=img, clip=clip, positive_prompt="edit")
                x = torch.zeros(2, ch, 1, 8, 12)
                x[1] = 1
                text = torch.full((2, 15, 3), -3.0)
                mask = torch.ones(2, 15, dtype=torch.bool)
                options = {"cond_or_uncond": [0, 1], "uuids": ["pos", "neg"]}
                c = {"c_crossattn": text, "attention_mask": mask, "transformer_options": options}
                lengths = set()
                batches = set()
                def forward(z, t, c_crossattn, attention_mask, transformer_options, pooled_output=None):
                    roles = transformer_options["cond_or_uncond"]
                    self.assertEqual(len(set(roles)), 1)
                    n, length, _ = c_crossattn.shape
                    self.assertEqual((len(roles), len(t), z.shape[0]), (n, n, n))
                    self.assertEqual(tuple(attention_mask.shape), (n, length))
                    self.assertEqual(attention_mask.dtype, torch.bool)
                    role = roles[0]
                    self.assertEqual(transformer_options["uuids"], [["pos", "neg"][role]] * n)
                    self.assertTrue((z == role).all())
                    if role == 0:
                        lengths.add(length)
                        self.assertIn(length, (77, 180))
                        self.assertIsNotNone(pooled_output)
                    else:
                        self.assertEqual(length, 15)
                        self.assertIsNone(pooled_output)
                        self.assertTrue((c_crossattn == -3).all())
                    batches.add(n)
                    return z + c_crossattn[:, 0, 0].reshape(-1, 1, 1, 1, 1)
                tiles = grid.plan_window_grid(8, 12, run.config)
                for sigma in (1.0, 0.7):
                    result = run(forward, args(x, c, sigma))
                    self.assertEqual(result.shape, x.shape)
                    self.assertTrue((result[0] >= 1.9999).all())
                    torch.testing.assert_close(result[1], torch.full_like(result[1], -2))
                    self.assertEqual(len(clip.calls), len(tiles))
                self.assertEqual(lengths, {77, 180})
                self.assertTrue(any(n > 1 for n in batches))
                for (prompt, crop), tile in zip(clip.calls, tiles):
                    self.assertEqual(prompt, "edit")
                    self.assertTrue(torch.equal(crop, img[:, stride * tile.y0:stride * tile.y1,
                                                          stride * tile.x0:stride * tile.x1, :]))
                self.assertIs(c["c_crossattn"], text)
                self.assertIs(c["attention_mask"], mask)
                self.assertEqual(options["cond_or_uncond"], [0, 1])
                self.assertTrue(all(cross.device.type == "cpu" for cross, _ in run.vlm_encoder.cache.values()))

    def test_single_tile_vlm_generic_multi_image_reversed_cfg_and_negative_prompt(self):
        clip = CropClip()
        img = torch.cat((torch.zeros(1, 24, 32, 3), torch.ones(1, 24, 32, 3)))
        run = patch_model(model(channels=20, ratio=8), backbone_preset="generic", source_image=img, clip=clip,
                          positive_prompt="pos", negative_prompt="neg", per_window_vlm_uncond=True)
        x = torch.arange(4.0).reshape(4, 1, 1, 1).expand(4, 20, 4, 4)
        roles = [1, 0]
        call = args(x, {"c_crossattn": torch.zeros(4, 15, 3)}, cond_or_uncond=roles)
        call["timestep"] = torch.tensor([0.1, 0.2, 0.1, 0.2])
        seen = []
        def forward(z, t, c_crossattn, transformer_options, **kw):
            seen.append((int(z[0, 0, 0, 0]), transformer_options["cond_or_uncond"][0], c_crossattn.shape[1]))
            return z + c_crossattn[:, 0, 0].reshape(-1, 1, 1, 1) + t.reshape(-1, 1, 1, 1)
        result = run(forward, call)
        self.assertEqual(seen, [(0, 1, 9), (1, 1, 9), (2, 0, 77), (3, 0, 180)])
        torch.testing.assert_close(result[:, 0, 0, 0], torch.tensor([-1.9, -0.8, 4.1, 6.2]))
        self.assertEqual([prompt for prompt, _ in clip.calls], ["neg", "neg", "pos", "pos"])
        self.assertNotIn("transformer_options", call["c"])
        self.assertEqual(call["cond_or_uncond"], roles)
        run(forward, call)
        self.assertEqual(len(clip.calls), 4)

    def test_multi_image_cfg_slices_shared_references_sigmas_and_control_hints(self):
        img = torch.cat((torch.zeros(1, 32, 32, 3), torch.ones(1, 32, 32, 3)))
        run = patch_model(backbone_preset="krea2", source_image=img, clip=CropClip())
        x = torch.arange(4.0).reshape(4, 1, 1, 1, 1).expand(4, 16, 1, 4, 4)
        shared = x[:2] + 20
        hint = shared[:, 0].repeat_interleave(8, -1).repeat_interleave(8, -2)
        control = SimpleNamespace(cond_hint_original=hint, cond_hint=None)
        mask = torch.eye(4, dtype=torch.bool)  # HW, with H coincidentally equal to the CFG batch size.
        ts = torch.tensor([0.7, 0.5])
        c = {"reference_latents": [shared], "control": control, "mask": mask, "c_crossattn": torch.zeros(4, 15, 3),
             "transformer_options": {"sigmas": ts, "cond_or_uncond": [1, 0]}}
        sizes = []
        def forward(z, t, reference_latents, transformer_options, mask, **kwargs):
            count = len(z)
            index = int(z[0, 0, 0, 0, 0]) % 2
            self.assertTrue(torch.equal(reference_latents[0], shared[index:index + count]))
            self.assertTrue(torch.equal(kwargs["control"].cond_hint_original, hint[index:index + count]))
            self.assertTrue(torch.equal(transformer_options["sigmas"], ts[index:index + count]))
            self.assertTrue(torch.equal(mask, torch.eye(4, dtype=torch.bool)))
            sizes.append(count)
            return z
        self.assertTrue(torch.equal(run(forward, args(x, c)), x))
        self.assertEqual(sizes, [2, 1, 1])
        self.assertIs(control.cond_hint_original, hint)
        self.assertIs(c["reference_latents"][0], shared)

    def test_pure_text_families_skip_vlm_and_preserve_text(self):
        for family in ("flux2", "flux3", "flux1", "sd3", "sdxl_sd15", "wan_5d"):
            clip = CropClip()
            spec = backbones.BACKBONE_PRESETS[family]
            run = patch_model(backbone_preset=family, source_image=source_image(32, 64), clip=clip,
                              window_px=32, min_overlap_px=0)
            x = torch.zeros(1, spec.latent_channels, 4, 8)
            text = torch.ones(1, 13, 4)
            seen = []
            def forward(z, t, c_crossattn, **kw):
                self.assertIs(c_crossattn, text)
                seen.append(True)
                return z
            with self.subTest(family=family), self.assertLogs(wrapper.log, "INFO") as messages:
                for sigma in (1, 0.5):
                    run(forward, args(x, {"c_crossattn": text}, sigma))
                self.assertEqual(len(messages.output), 1)
                self.assertGreater(len(seen), 1)
                self.assertEqual(clip.calls, [])

    def test_registered_encoders_grounding_and_both_qwen_signatures(self):
        calls = []
        def conditioning(clip, prompt, crop, extra):
            calls.append((clip, prompt, crop, extra))
            return ([[torch.full((1, 11, 3), 4.0), {"pooled_output": torch.tensor([[5.0]])}]],)
        class Grounded:
            def encode(self, clip, prompt, *, image, grounding_px):
                return conditioning(clip, prompt, image, grounding_px)
        class QwenPlus:
            def encode(self, clip, prompt, vae, image1=None, image2=None, image3=None):
                return conditioning(clip, prompt, image1, vae)
        class QwenEdit:
            def encode(self, clip, prompt, vae, image=None):
                return conditioning(clip, prompt, image, vae)
        for family, registrations, extra in (
            ("krea2", {"Krea2EditGroundedEncode": Grounded}, 1024),
            ("krea2", {"TextEncodeQwenImageEditPlus": QwenPlus}, None),
            ("qwen_image_1x", {"TextEncodeQwenImageEditPlus": QwenPlus, "TextEncodeQwenImageEdit": object}, None),
            ("qwen_image_1x", {"TextEncodeQwenImageEdit": QwenEdit}, None),
        ):
            with self.subTest(family=family, mode=sorted(registrations)), registry(**registrations):
                img, clip = source_image(32, 32), CropClip()
                run = patch_model(backbone_preset=family, source_image=img, clip=clip, positive_prompt="paint", window_px=64,
                                  min_overlap_px=0)
                cells = 32 // run.config.latent_stride_px
                x = torch.zeros(1, run.backbone.latent_channels, 1, cells, cells)
                def forward(z, t, c_crossattn, pooled_output, **kw):
                    self.assertEqual(tuple(c_crossattn.shape), (1, 11, 3))
                    self.assertEqual(float(pooled_output[0, 0]), 5)
                    return z + c_crossattn[0, 0, 0]
                calls.clear()
                for sigma in (1, 0.5):
                    self.assertTrue(torch.equal(run(forward, args(x, sigma=sigma)), x + 4))
                self.assertEqual(len(calls), 1)
                used_clip, prompt, crop, actual_extra = calls[0]
                self.assertIs(used_clip, clip)
                self.assertEqual(prompt, "paint")
                self.assertTrue(torch.equal(img, crop))
                self.assertEqual(actual_extra, extra)
                self.assertEqual(clip.calls, [])

    def test_qwen21_keep_vision_rgba_composite_and_image_slots(self):
        calls = []
        class Qwen21Clip:
            def tokenize(self, prompt, *, images, keep_vision, prevent_empty_text):
                calls.append((prompt, images[0].clone(), keep_vision, prevent_empty_text))
                return keep_vision
            def encode_from_tokens_scheduled(self, tokens):
                slots = [12] if not tokens else []
                return [[torch.full((1, 16, 3), 2.0 if tokens else 3.0), {"image_slots": slots}]]
        rgba = torch.full((1, 32, 32, 4), 0.5)
        rgba[..., 3] = 0.0  # fully transparent -> composites over white (1.0)
        run = patch_model(backbone_preset="qwen_image_2_1", source_image=rgba, clip=Qwen21Clip(),
                          positive_prompt="edit", window_px=64, min_overlap_px=0)
        x = torch.zeros(1, 64, 2, 2)
        def forward_with_ref(z, t, c_crossattn, image_slots, **kw):
            self.assertEqual(image_slots, [12])
            self.assertEqual(float(c_crossattn[0, 0, 0]), 3.0)
            return z
        run(forward_with_ref, args(x, {"reference_latents": [x], "transformer_options": {}, "image_slots": [99]}))
        def forward_no_ref(z, t, c_crossattn, image_slots, **kw):
            self.assertEqual(image_slots, [])
            self.assertEqual(float(c_crossattn[0, 0, 0]), 2.0)
            return z
        run(forward_no_ref, args(x, {"image_slots": [99]}))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][2:], (False, True))
        self.assertEqual(calls[1][2:], (True, True))
        self.assertEqual(tuple(calls[0][1].shape), (1, 32, 32, 3))
        self.assertTrue(torch.equal(calls[0][1], torch.ones(1, 32, 32, 3)))

    def test_prewarm_vlm_encodes_before_forward_and_reloads_dit_only_on_cache_miss(self):
        img, clip = source_image(64, 96), CropClip()
        p = model("QwenImage21", 64, 16)
        patched = Patcher().patch(p, window_px=64, min_overlap_px=16, source_image=img, clip=clip, positive_prompt="edit")[0]
        run = patched.model_options["model_function_wrapper"]
        events = []
        orig_encode = run.vlm_encoder.encode_tile
        def tracked_encode(*a, **kw):
            before = len(run.vlm_encoder.cache)
            out = orig_encode(*a, **kw)
            if len(run.vlm_encoder.cache) > before:
                events.append("vlm")
            return out
        run.vlm_encoder.encode_tile = tracked_encode
        reloaded = []
        mm_mod = ModuleType("comfy.model_management")
        mm_mod.load_models_gpu = lambda models: (reloaded.extend(models), events.append("reload"))
        comfy_mod = ModuleType("comfy")
        comfy_mod.model_management = mm_mod
        x = torch.zeros(1, 64, 4, 6)
        def forward(z, t, **kw):
            events.append("forward")
            return z
        with patch.dict(sys.modules, comfy=comfy_mod, **{"comfy.model_management": mm_mod}):
            run(forward, args(x, sigma=1.0))
            run(forward, args(x, sigma=0.5))
        tiles = grid.plan_window_grid(4, 6, run.config)
        self.assertEqual(len(reloaded), 1)
        self.assertIs(reloaded[0], patched)
        # All unique tiles encoded -> DiT reloaded -> all tile forwards (step 0) -> all tile forwards (step 1)
        self.assertEqual(events, ["vlm"] * len(tiles) + ["reload"] + ["forward"] * (2 * len(tiles)))

    def test_clip_fallbacks_image_rank_text_only_and_return_dict(self):
        tile = grid.WindowTile(0, 4, 0, 4)
        img = source_image(32, 32)
        class Broken:
            def encode(self, *args, **kwargs):
                raise RuntimeError("missing vision backend")
        class TextOnly:
            def tokenize(self, prompt):
                return prompt
            def encode_from_tokens(self, tokens, *, return_pooled, return_dict):
                assert return_pooled and return_dict and tokens == "edit"
                return {"cond": torch.ones(1, 5, 2), "pooled_output": torch.ones(1, 2),
                        "attention_mask": torch.ones(1, 5, dtype=torch.int64)}
        enc = vlm.PerWindowVLMEncoder(img, TextOnly(), "edit", vlm_encoder_mode="krea2_grounded")
        with registry(Krea2EditGroundedEncode=Broken), self.assertLogs(vlm.log, "WARNING") as messages:
            for _ in range(2):
                cross, meta = enc.encode_tile(tile, 0, (4, 4), 8, "cpu", torch.float16)
                self.assertEqual(cross.dtype, torch.float16)
                self.assertEqual(meta["attention_mask"].dtype, torch.int64)
                self.assertEqual(tuple(meta["pooled_output"].shape), (1, 2))
            self.assertEqual(len(messages.output), 1)
            self.assertEqual(next(iter(enc.cache))[-2], "clip_tokenize")
        class HWCClip(CropClip):
            def tokenize(self, prompt, images):
                if images[0].ndim != 3:
                    raise ValueError("expected HWC")
                return super().tokenize(prompt, images=images)
        clip = HWCClip()
        enc = vlm.PerWindowVLMEncoder(img, clip, vlm_encoder_mode="clip_tokenize")
        enc.encode_tile(tile, 0, (4, 4), 8, "cpu", torch.float32)
        self.assertTrue(torch.equal(clip.calls[0][1], img[0]))

    def test_proportional_crop_resize_padding_cache_fingerprint_and_stride(self):
        img, clip = source_image(9, 23), CropClip()
        enc = vlm.PerWindowVLMEncoder(img, clip, vlm_max_side_px=8, vlm_encoder_mode="clip_tokenize")
        tile = grid.WindowTile(2, 8, 3, 15)
        self.assertEqual(enc.pixel_rect(tile, (7, 13), 8), (2, 9, 5, 23))
        self.assertEqual(enc.pixel_rect(grid.WindowTile(7, 8, 13, 14), (7, 13), 8), (8, 9, 22, 23))
        for stride in (8, 8, 16):
            enc.encode_tile(tile, 0, (7, 13), stride, "cpu", torch.float32)
        self.assertEqual(len(clip.calls), 2)
        expected = F.interpolate(img[:, 2:9, 5:23].movedim(-1, 1), (3, 8), mode="bilinear",
                                 align_corners=False).movedim(1, -1)
        torch.testing.assert_close(clip.calls[0][1], expected)
        img.add_(0.01)
        enc.encode_tile(tile, 0, (7, 13), 16, "cpu", torch.float32)
        self.assertEqual(len(clip.calls), 3)
        view = img.transpose(1, 2)
        self.assertEqual(vlm.sampled_values(view), tuple(view.flatten()[::max(1, view.numel()//16)][:16].tolist()))
        with torch.inference_mode():
            enc.source_image = img.clone()
            self.assertIsNone(enc.image_fingerprint()[-2])

    def test_reference_image_crops_modes_side_limit_logging_and_content_cache_key(self):
        class RefClip:
            def __init__(self):
                self.calls = []

            def tokenize(self, prompt, *, images):
                self.calls.append([image.clone() for image in images])
                return prompt, len(images)

            def encode_from_tokens_scheduled(self, tokens):
                prompt, count = tokens
                return [[torch.full((1, 4, 3), float(count)), {}]]

        img = source_image(64, 64)
        refs = torch.arange(2 * 64 * 64 * 3, dtype=torch.float32).reshape(2, 64, 64, 3)
        refs = (refs / refs.max()).contiguous()
        canvas, stride = (8, 8), 8
        tile_left, tile_right = grid.WindowTile(0, 4, 0, 4), grid.WindowTile(0, 4, 4, 8)

        def encode(encoder, tile=tile_left):
            return encoder.encode_tile(tile, 0, canvas, stride, "cpu", torch.float32,
                                       fingerprint=encoder.image_fingerprint())

        clip = RefClip()
        enc = vlm.PerWindowVLMEncoder(img, clip, backbone_family="generic", ref_images=refs, ref_window="auto")
        out, meta = encode(enc)
        self.assertEqual((tuple(out.shape), float(out[0, 0, 0])), ((1, 4, 3), 3.0))
        self.assertEqual(len(clip.calls), 1)
        self.assertEqual([tuple(c.shape) for c in clip.calls[0]], [(1, 32, 32, 3)] * 3)
        self.assertTrue(torch.equal(clip.calls[0][0], img[:, :32, :32]))
        self.assertTrue(torch.equal(clip.calls[0][1], refs[0:1, :32, :32]))
        self.assertTrue(torch.equal(clip.calls[0][2], refs[1:2, :32, :32]))
        encode(enc)
        self.assertEqual(len(clip.calls), 1)  # cached by tile rect, source and reference content
        encode(enc, tile_right)
        self.assertEqual(len(clip.calls), 2)
        self.assertTrue(torch.equal(clip.calls[1][1], refs[0:1, :32, 32:]))
        self.assertTrue(torch.equal(clip.calls[1][2], refs[1:2, :32, 32:]))
        refs[0, 0, 0, 0] += 1
        encode(enc, tile_right)
        self.assertEqual(len(clip.calls), 3)  # mutated reference content breaks the cache
        self.assertEqual(len(enc.cache), 3)

        small = torch.linspace(0, 1, 3 * 32 * 32).reshape(1, 32, 32, 3)
        aligned = torch.linspace(0, 1, 64 * 64 * 3).reshape(1, 64, 64, 3)

        def encode_with(ref, mode, max_side=1024):
            clip = RefClip()
            encoder = vlm.PerWindowVLMEncoder(img, clip, backbone_family="generic", vlm_max_side_px=max_side,
                                              ref_images=ref, ref_window=mode)
            encode(encoder)
            return [image for image in clip.calls[0]]

        # auto keeps a half-size reference whole, logs the decision once and caches by that decision.
        clip = RefClip()
        with self.assertLogs(vlm.log, "INFO") as logged:
            encoder = vlm.PerWindowVLMEncoder(img, clip, backbone_family="generic", ref_images=small,
                                              ref_window="auto")
            encode(encoder)
            encode(encoder)
        self.assertEqual(sum("reference image batch" in line for line in logged.output), 1)
        self.assertIn("Keeping whole", "\n".join(logged.output))
        self.assertEqual([tuple(c.shape) for c in clip.calls[0]], [(1, 32, 32, 3), (1, 32, 32, 3)])
        self.assertTrue(torch.equal(clip.calls[0][1], small))

        # enable crops the same reference proportionally per window.
        images = encode_with(small, "enable")
        self.assertEqual([tuple(c.shape) for c in images], [(1, 32, 32, 3), (1, 16, 16, 3)])
        self.assertTrue(torch.equal(images[1], small[:, :16, :16]))

        # disable keeps a full-size reference whole; vlm_max_side_px still bounds the crop.
        images = encode_with(aligned, "disable")
        self.assertEqual([tuple(c.shape) for c in images], [(1, 32, 32, 3), (1, 64, 64, 3)])
        self.assertTrue(torch.equal(images[1], aligned))
        images = encode_with(aligned, "disable", max_side=32)
        self.assertEqual([tuple(c.shape) for c in images], [(1, 32, 32, 3), (1, 32, 32, 3)])

        with self.assertRaises(ValueError):
            encode(vlm.PerWindowVLMEncoder(img, RefClip(), backbone_family="generic",
                                           ref_images=torch.zeros(1, 8, 8)))

    def test_reference_images_in_registered_encoders_and_single_image_tokenizer_fallback(self):
        img = source_image(32, 32)
        refs = torch.zeros(3, 32, 32, 3)
        for index in range(3):
            refs[index] = 0.25 * (index + 1)

        class SingleClip:
            def tokenize(self, prompt, *, images):
                if len(images) != 1:
                    raise ValueError("this tokenizer accepts one image")
                return prompt, float(images[0].reshape(-1)[0])

            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.full((1, 4, 3), tokens[1]), {}]]

        # A tokenizer that only accepts one image still encodes the source crop alone.
        enc = vlm.PerWindowVLMEncoder(img, SingleClip(), backbone_family="generic", ref_images=refs,
                                      ref_window="disable")
        out, _ = enc.encode_tile(grid.WindowTile(0, 4, 0, 4), 0, (4, 4), 8, "cpu", torch.float32)
        self.assertEqual(float(out[0, 0, 0]), float(img[0, 0, 0, 0]))

        seen = []
        class QwenPlus:
            def encode(self, clip, prompt, vae, image1=None, image2=None, image3=None):
                seen.append((image1, image2, image3))
                return ([[torch.full((1, 4, 3), 1.0), {}]],)

        class QwenEdit:
            def encode(self, clip, prompt, vae, image=None):
                seen.append((image,))
                return ([[torch.full((1, 4, 3), 1.0), {}]],)

        tile = grid.WindowTile(0, 4, 0, 4)
        enc = vlm.PerWindowVLMEncoder(img, SingleClip(), backbone_family="qwen_image_1x", vlm_encoder_mode="auto",
                                      ref_images=refs, ref_window="auto")
        with registry(TextEncodeQwenImageEditPlus=QwenPlus), self.assertLogs(vlm.log, "INFO") as messages:
            for _ in range(2):
                out, _ = enc.encode_tile(tile, 0, (4, 4), 8, "cpu", torch.float32)
        self.assertEqual(float(out[0, 0, 0]), 1.0)
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(seen[0][0], img))
        self.assertTrue(torch.equal(seen[0][1], refs[0:1]))
        self.assertTrue(torch.equal(seen[0][2], refs[1:2]))
        self.assertEqual(sum("crop encoder takes 2" in line for line in messages.output), 1)

        seen.clear()
        enc2 = vlm.PerWindowVLMEncoder(img, SingleClip(), backbone_family="qwen_image_1x", vlm_encoder_mode="auto",
                                       ref_images=refs, ref_window="auto")
        with registry(TextEncodeQwenImageEdit=QwenEdit), self.assertLogs(vlm.log, "INFO") as messages:
            enc2.encode_tile(tile, 0, (4, 4), 8, "cpu", torch.float32)
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen[0]), 1)
        self.assertIn("takes 0 reference image(s)", "\n".join(messages.output))

        seen.clear()
        class Grounded:
            def encode(self, clip, prompt, *, image, grounding_px):
                seen.append(image)
                return ([[torch.full((1, 4, 3), 2.0), {}]],)

        enc3 = vlm.PerWindowVLMEncoder(img, SingleClip(), backbone_family="krea2", vlm_encoder_mode="auto",
                                       ref_images=refs, ref_window="disable")
        with registry(Krea2EditGroundedEncode=Grounded), self.assertLogs(vlm.log, "INFO") as messages:
            enc3.encode_tile(tile, 0, (4, 4), 8, "cpu", torch.float32)
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(seen[0], img))
        self.assertIn("reference images apply to latents only", "\n".join(messages.output))


class WrapperContractTests(unittest.TestCase):
    def test_chained_wrapper_batched_tiles_cfg_metadata_and_timesteps(self):
        p = model("UNetModel", 4, 8)
        batches = []
        def previous(fn, call):
            self.assertEqual(call["extra"], "keep")
            self.assertEqual(call["cond_or_uncond"], call["c"]["transformer_options"]["cond_or_uncond"])
            batches.append(call["input"].shape[0])
            return fn(call["input"], call["timestep"], **call["c"]) + 1
        p.model_options["model_function_wrapper"] = previous
        x = torch.arange(4 * 8 * 12).reshape(4, 1, 8, 12).float() / 32
        text = torch.arange(4.0).reshape(4, 1, 1)
        ts = torch.tensor([0.1, 0.2, 0.1, 0.2])
        schedule = torch.tensor([1, 0.75, 0.5, 0.0])
        opts = {"cond_or_uncond": [1, 0], "sample_sigmas": schedule}
        mask = x[:, 0]
        call = args(x, {"transformer_options": opts, "c_crossattn": text, "mask": mask}, extra="keep")
        call["timestep"] = ts
        def forward(z, t, c_crossattn, transformer_options, mask):
            count = len(z) // 4
            self.assertEqual(transformer_options["cond_or_uncond"], [1, 0] * count)
            self.assertIs(transformer_options["sample_sigmas"], schedule)
            self.assertTrue(torch.equal(t, ts.repeat(count)))
            self.assertTrue(torch.equal(c_crossattn, text.repeat(count, 1, 1)))
            self.assertTrue(torch.equal(mask, z[:, 0]))
            return z * 0.5 + t.view(-1, 1, 1, 1) + c_crossattn.view(-1, 1, 1, 1)
        for cap in (1, 3):
            run = patch_model(p, window_px=32, min_overlap_px=0, tile_batch_size=cap)
            batches.clear()
            result = run(forward, call)
            self.assertEqual(batches, [4 * cap] * (6 // cap))
            torch.testing.assert_close(result, x * 0.5 + ts[:, None, None, None] + text[:, :, :, None] + 1)
        self.assertIs(p.model_options["model_function_wrapper"], previous)
        self.assertIs(call["c"]["transformer_options"], opts)

    def test_disabled_and_aligned_single_tile_call_original_wrapper_verbatim(self):
        x = torch.ones(1, 16, 4, 4)
        for enabled, window in ((True, 32), (False, 16)):
            p = model("Flux", 16, 8)
            call = args(x, {"transformer_options": {"extra": 42}})
            def previous(fn, forwarded):
                self.assertIs(forwarded, call)
                return fn(forwarded["input"], forwarded["timestep"], **forwarded["c"])
            p.model_options["model_function_wrapper"] = Mock(side_effect=previous)
            run = patch_model(p, window_px=window, min_overlap_px=0, enabled=enabled)
            with patch.object(wrapper, "plan_window_grid", side_effect=AssertionError("unexpected grid planning")):
                self.assertIs(run(lambda z, t, **c: z, call), x)
            p.model_options["model_function_wrapper"].assert_called_once()

    def test_rope_patch_units_compose_with_existing_transforms_and_control_batching(self):
        for family, key in (("flux1", "rope_options"), ("krea2", "tile_rope"), ("qwen_image_2_1", "tile_rope")):
            for mode in ("disable", "enable", "auto"):
                run = patch_model(backbone_preset=family, window_px=64, min_overlap_px=16, tile_batch_size=3, rope_patch=mode)
                x = torch.zeros(1, run.backbone.latent_channels, 12, 16)
                old = {"scale_y": 2, "scale_x": 0.5, "shift_y": 4, "shift_x": -2}
                opts = {key: old} if mode != "disable" else {}
                calls = []
                tiles = grid.plan_window_grid(12, 16, run.config)
                def forward(z, t, transformer_options):
                    if mode == "disable":
                        self.assertNotIn(key, transformer_options)
                    else:
                        tile = tiles[len(calls)]
                        patch_size = run.backbone.patch_size
                        self.assertEqual(transformer_options[key], dict(old, shift_y=4 + 2 * tile.y0 / patch_size,
                                                                       shift_x=-2 + 0.5 * tile.x0 / patch_size))
                    calls.append(z.shape[0])
                    return z
                run(forward, args(x, {"transformer_options": opts}))
                self.assertEqual(sum(calls), len(tiles))
                self.assertEqual(max(calls), 3 if mode == "disable" else 1)
                self.assertEqual(old, {"scale_y": 2, "scale_x": 0.5, "shift_y": 4, "shift_x": -2})
        run = patch_model(backbone_preset="sd3", window_px=32, min_overlap_px=0, rope_patch="enable")
        def no_rope(z, t, transformer_options):
            self.assertFalse({"rope_options", "tile_rope"} & transformer_options.keys())
            return z
        run(no_rope, args(torch.zeros(1, 16, 8, 12)))

    def test_non_aligned_single_and_multi_tile_padding_preserves_spatial_conditioning(self):
        for h, w in ((1, 1), (3, 5), (7, 11)):
            x = torch.arange(2 * h * w).reshape(1, 1, 2, h, w).float()
            expected = F.pad(x.flatten(0, 1), (0, w % 2, 0, h % 2), mode="replicate").unsqueeze(0)
            img_mask = x.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)
            run = patch_model(backbone_preset="krea2", window_px=48, min_overlap_px=16)
            tiles = iter(grid.plan_window_grid(*expected.shape[-2:], run.config))
            def forward(z, t, c_concat, mask, transformer_options, reference_latents):
                tl = next(tiles)
                wanted = expected[..., tl.y0:tl.y1, tl.x0:tl.x1]
                self.assertTrue(torch.equal(z, wanted))
                self.assertTrue(torch.equal(c_concat, wanted))
                self.assertTrue(torch.equal(transformer_options["source_latent"], wanted))
                self.assertTrue(torch.equal(reference_latents[0], wanted))
                self.assertTrue(torch.equal(mask, wanted.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)))
                return z + 2
            c = {"c_concat": x, "mask": img_mask, "transformer_options": {"source_latent": x}, "reference_latents": [x]}
            result = run(forward, args(x, c))
            self.assertEqual(result.shape, x.shape)
            torch.testing.assert_close(result, x + 2)
            self.assertIs(c["mask"], img_mask)

    def test_half_precision_overlap_accumulates_in_fp32(self):
        x = torch.full((2, 4, 8, 12), 50000.0, dtype=torch.float16)
        run = patch_model(backbone_preset="sdxl_sd15", window_px=32, min_overlap_px=24,
                          tile_batch_size=4, weight_mode="uniform")
        output = run(lambda z, t, **c: z, args(x))
        self.assertEqual(output.dtype, x.dtype)
        self.assertTrue(torch.equal(output, x))

    def test_standalone_copied_folder_fresh_python_without_lab_or_comfy(self):
        script = textwrap.dedent("""
            import importlib, importlib.util, pathlib, sys
            # -I -S excludes the editable checkout, PYTHONPATH and site .pth hooks.
            sys.path.append(sys.argv[1])  # PyTorch installation and its bundled dependencies.
            folder = pathlib.Path.cwd() / 'ComfyUI' / 'custom_nodes'
            sys.path.insert(0, str(folder))
            # Also isolate an environment where someone installed a non-editable lab wheel.
            class ExcludeHost:
                def find_spec(self, fullname, path, target=None):
                    if fullname.split('.')[0] in {'native_edit_lab', 'nodes'}:
                        raise ModuleNotFoundError(fullname, name=fullname)
            sys.meta_path.insert(0, ExcludeHost())
            for excluded in ('native_edit_lab', 'nodes'):
                try:
                    importlib.import_module(excluded)
                except ModuleNotFoundError as exc:
                    assert exc.name == excluded
                else:
                    raise AssertionError(excluded)
            plugin = importlib.import_module('ComfyUI-NativeWindowedDense')
            import torch
            from types import SimpleNamespace
            class Patcher:
                model = SimpleNamespace()
                model_options = {}
                def clone(self): return Patcher()
                def set_model_unet_function_wrapper(self, fn): self.wrapper = fn
            node = plugin.NODE_CLASS_MAPPINGS['NativeWindowedDensePatcher']()
            patched = node.patch(Patcher(), backbone_preset='sdxl_sd15', window_px=32, min_overlap_px=8)[0]
            x = torch.ones(1, 4, 8, 12, device='cpu')
            call = dict(input=x, timestep=torch.ones(1), c={})
            torch.testing.assert_close(patched.wrapper(lambda z, t, **kw: z + 2, call), x + 2)
            assert not any(name.startswith('native_edit_lab') for name in sys.modules)
            print('standalone CPU forward passed')
        """)
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "ComfyUI" / "custom_nodes" / PLUGIN.name
            shutil.copytree(PLUGIN, destination, ignore=shutil.ignore_patterns("__pycache__", ".git", ".pytest_cache"))
            result = subprocess.run([sys.executable, "-I", "-S", "-c", script, str(Path(torch.__file__).resolve().parents[1])],
                                    cwd=tmp, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("standalone CPU forward passed", result.stdout)

    def test_patcher_wires_ref_inputs_splits_batched_ref_latent_and_logs_grid_info(self):
        p = model("Krea2", 16, 8)
        p.model.latent_format.process_in = Mock(side_effect=lambda z: z + 2)
        source = torch.ones(1, 16, 1, 4, 8)
        refs = torch.full((2, 16, 1, 4, 8), 7.0)
        refs[1] = 9.0
        run = patch_model(p, window_px=32, min_overlap_px=0, reference_latent={"samples": source},
                          ref_latent={"samples": refs}, ref_window="enable")
        self.assertEqual([arg.args for arg in p.model.latent_format.process_in.call_args_list],
                         [(source,), (refs,)])
        x = torch.zeros(1, 16, 1, 4, 8)
        tiles = iter(grid.plan_window_grid(4, 8, run.config))

        def forward(z, t, ref_latents, **kw):
            tile = next(tiles)
            self.assertEqual(len(ref_latents), 3)
            for entry, value in zip(ref_latents, (3.0, 9.0, 11.0)):
                self.assertEqual(tuple(entry.shape), tuple(z.shape))
                self.assertTrue((entry == value).all())
            return z

        self.assertTrue(torch.equal(run(forward, args(x)), x))
        self.assertIsNone(next(tiles, None))

        ref_image = torch.zeros(1, 32, 64, 3)
        patched = patch_model(model("Krea2", 16, 8), window_px=32, min_overlap_px=0,
                              source_image=source_image(32, 64), clip=CropClip(), ref_image=ref_image,
                              ref_window="disable")
        self.assertIs(patched.vlm_encoder.ref_images, ref_image)
        self.assertEqual((patched.vlm_encoder.ref_window, patched.config.ref_window, patched.slicer.ref_window),
                         ("disable", "disable", "disable"))

        ui = GridInfo.INPUT_TYPES()["optional"]
        self.assertEqual(ui["ref_window"][0], ["auto", "enable", "disable"])
        self.assertEqual((ui["ref_height_px"][1]["default"], ui["ref_width_px"][1]["default"]), (0, 0))
        summary, even, odd = GridInfo().inspect_grid(4096, 4096, backbone_preset="flux2",
                                                     ref_height_px=2048, ref_width_px=2048, ref_window="auto")
        self.assertIn("Reference 2048 × 2048 px → kept whole in every window", summary)
        self.assertEqual((even, odd), GridInfo().inspect_grid(4096, 4096, backbone_preset="flux2")[1:])

    def test_wired_global_ref_latent_matches_canvas_dtype_and_device(self):
        small_ref = torch.full((1, 16, 1, 2, 4), 5.0, dtype=torch.float32)
        run = patch_model(model("Krea2", 16, 8), window_px=32, min_overlap_px=0,
                          ref_latent={"samples": small_ref}, ref_window="auto")
        x = torch.zeros(1, 16, 1, 4, 8, dtype=torch.bfloat16)

        def forward(z, t, ref_latents, **kw):
            self.assertEqual(len(ref_latents), 1)
            ref = ref_latents[0]
            self.assertEqual(ref.dtype, x.dtype)
            self.assertEqual(ref.device, x.device)
            self.assertEqual(tuple(ref.shape), (1, 16, 1, 2, 4))
            return z

        self.assertTrue(torch.equal(run(forward, args(x)), x))


if __name__ == "__main__":
    unittest.main()
