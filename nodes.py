"""
ComfyUI-LASED-mask nodes
========================

Thin ComfyUI adapters over the `LasedSwarm` core (`lased_core.py`), implementing the node
family specified in `LASED-grounding.md` section 11:

* LASED Swarm Edge  -- one-shot batch run: spawn at a point, simulate, return the
  edge-pheromone field as IMAGE plus a MASK (thresholded edges, or the Stage 2 cleaned
  sticky-latch mask in masking mode).
* LASED Multi-Seed  -- several swarms (one per colour region), edge fields merged.
* LASED Food Map    -- a MASK used as standing food so the swarm is biased toward
  user-chosen contours (the offline analogue of interactive "success clicks").
* LASED Overlay     -- composite the glowing contour over the original image.
* LASED Animate     -- the simulation as an IMAGE frame batch for video/preview nodes.

Conventions:
- ComfyUI IMAGE tensors are (B, H, W, C) float32 in [0, 1]; MASK tensors are (B, H, W).
- All randomness is seeded; batch item i runs with `seed + i` so batches are reproducible.
- The simulation runs at a downsampled resolution (`max_side`, grounding section 3.1);
  outputs are resampled back to the input resolution (bilinear for fields, nearest for
  masks). `max_side = 0` runs at full resolution.
- Coordinates (`seed_x`, `seed_y`, food positions) are given in input-image pixels.
"""

from __future__ import annotations

import os
import uuid
from typing import List, Optional, Tuple

import numpy as np
import torch

try:
    from .lased_core import LasedSwarm
except ImportError:  # imported outside the package (tests, standalone use)
    from lased_core import LasedSwarm

try:  # only available inside a running ComfyUI; used for the point-picker preview
    import folder_paths
    from PIL import Image as _PILImage
except ImportError:
    folder_paths = None
    _PILImage = None

CATEGORY = "LASED"

MAX_SEED = 2 ** 64 - 1


# ----------------------------------------------------------------------------------------------- #
# Tensor <-> array helpers
# ----------------------------------------------------------------------------------------------- #
def _batch_to_uint8(image: torch.Tensor) -> List[np.ndarray]:
    """(B, H, W, C) float [0,1] -> list of (H, W, 3) uint8."""
    arr = (image.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    out = []
    for a in arr:
        if a.ndim == 2:
            a = np.stack([a] * 3, axis=-1)
        if a.shape[-1] == 1:
            a = np.repeat(a, 3, axis=-1)
        out.append(np.ascontiguousarray(a[..., :3]))
    return out


def _uint8_to_image(frames: List[np.ndarray]) -> torch.Tensor:
    """list of (H, W, 3) uint8 -> (B, H, W, 3) float [0,1]."""
    return torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0)


def _gray_to_image(fields: List[np.ndarray]) -> torch.Tensor:
    """list of (H, W) float [0,1] -> (B, H, W, 3) float."""
    g = np.stack(fields).astype(np.float32)
    return torch.from_numpy(np.repeat(g[..., None], 3, axis=-1))


def _fields_to_mask(fields: List[np.ndarray]) -> torch.Tensor:
    """list of (H, W) float [0,1] -> (B, H, W) MASK."""
    return torch.from_numpy(np.stack(fields).astype(np.float32))


def _resize_2d(field: np.ndarray, h: int, w: int, mode: str = "bilinear") -> np.ndarray:
    """(H, W) float -> (h, w) float."""
    if field.shape == (h, w):
        return field.astype(np.float32)
    t = torch.from_numpy(field.astype(np.float32))[None, None]
    t = torch.nn.functional.interpolate(t, size=(h, w), mode=mode)
    return t[0, 0].numpy()


def _resize_rgb(img: np.ndarray, h: int, w: int, mode: str = "bilinear") -> np.ndarray:
    """(H, W, 3) uint8 -> (h, w, 3) uint8."""
    if img.shape[:2] == (h, w):
        return img
    t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None]
    t = torch.nn.functional.interpolate(t, size=(h, w), mode=mode)
    return t[0].permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)


def _sim_shape(H: int, W: int, max_side: int) -> Tuple[int, int]:
    """Downsampled simulation grid size (grounding section 3.1)."""
    if max_side <= 0 or max(H, W) <= max_side:
        return H, W
    s = max_side / max(H, W)
    return max(1, round(H * s)), max(1, round(W * s))


def _scale_xy(x: int, y: int, W: int, H: int, w: int, h: int) -> Tuple[int, int]:
    """Map input-image pixel coords onto the sim grid."""
    sx = int(np.clip(round(x * w / max(W, 1)), 0, w - 1))
    sy = int(np.clip(round(y * h / max(H, 1)), 0, h - 1))
    return sx, sy


def _parse_color(hex_str: str) -> Tuple[int, int, int]:
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"expected a #RRGGBB colour, got {hex_str!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _save_ui_preview(img_u8: np.ndarray) -> List[dict]:
    """Write a temp PNG and return ComfyUI ui-image records (empty outside ComfyUI)."""
    if folder_paths is None or _PILImage is None:
        return []
    d = folder_paths.get_temp_directory()
    os.makedirs(d, exist_ok=True)
    name = f"lased_pick_{uuid.uuid4().hex[:12]}.png"
    _PILImage.fromarray(img_u8).save(os.path.join(d, name), compress_level=1)
    return [{"filename": name, "subfolder": "", "type": "temp"}]


# ----------------------------------------------------------------------------------------------- #
# Shared input spec for the swarm-running nodes
# ----------------------------------------------------------------------------------------------- #
def _swarm_inputs(extra_required: Optional[dict] = None) -> dict:
    required = {
        "image": ("IMAGE",),
    }
    if extra_required:
        required.update(extra_required)
    required.update({
        "tolerance": ("FLOAT", {"default": 40.0, "min": 1.0, "max": 250.0, "step": 0.5,
                                "tooltip": "Colour tolerance (tau). Lower = tighter region. "
                                           "Lab distances run smaller; try 10-25 there."}),
        "ants": ("INT", {"default": 250, "min": 1, "max": 5000}),
        "steps": ("INT", {"default": 600, "min": 1, "max": 20000,
                          "tooltip": "Simulation ticks. More steps = cleaner, more complete contours."}),
        "color_space": (["rgb", "weighted", "lab"], {"default": "rgb"}),
        "hand": (["both", "left", "right"], {"default": "both",
                 "tooltip": "Wall-following handedness; 'both' splits the swarm into "
                            "clockwise and counter-clockwise cohorts."}),
        "beta": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 12.0, "step": 0.1,
                           "tooltip": "Softmax temperature. Higher = greedier edge following."}),
        "epsilon": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01,
                              "tooltip": "Random-move floor; prevents the swarm freezing."}),
        "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED,
                         "control_after_generate": True}),
        "mode": (["classic", "masking"], {"default": "masking",
                 "tooltip": "classic: MASK = thresholded edge pheromone. masking (Stage 2): "
                            "MASK = sticky-latched, gap-closed, despeckled contour."}),
        "mask_threshold": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 0.95, "step": 0.01,
                                     "tooltip": "classic mode only: threshold on the normalised "
                                                "edge map for the MASK output."}),
        "sticky_threshold": ("FLOAT", {"default": 0.2, "min": 0.05, "max": 0.6, "step": 0.01,
                                       "tooltip": "masking mode: latch a cell when its edge pheromone "
                                                  "crosses this fraction of the field maximum."}),
        "freeze_after": ("INT", {"default": 0, "min": 0, "max": 20000,
                                 "tooltip": "masking mode: freeze (and clean) the mask after this many "
                                            "ticks. 0 = run all steps, then freeze."}),
        "no_decay": ("BOOLEAN", {"default": False,
                                 "tooltip": "masking mode: stop edge-pheromone evaporation entirely."}),
        "max_side": ("INT", {"default": 512, "min": 0, "max": 4096,
                             "tooltip": "Downsample the longest side to this for simulation "
                                        "(0 = full resolution). Outputs are resampled back."}),
    })
    return {"required": required}


def _make_swarm(img_u8: np.ndarray, seed: int, p: dict) -> LasedSwarm:
    return LasedSwarm(
        img_u8,
        tolerance=p["tolerance"],
        color_space=p["color_space"],
        seed=seed,
        beta=p["beta"],
        epsilon=p["epsilon"],
        mode=p["mode"],
        mask_theta=p["sticky_threshold"],
        freeze_after=p["freeze_after"],
        no_decay=p["no_decay"],
    )


def _readouts(swarm: LasedSwarm, p: dict, H: int, W: int) -> Tuple[np.ndarray, np.ndarray]:
    """(edge map, mask) at input resolution. Freezes/cleans first in masking mode."""
    mask = swarm.mask_map(theta=p["mask_threshold"])  # runs freeze + cleanup when masking
    em = swarm.edge_map()
    em_full = _resize_2d(em, H, W, "bilinear").clip(0.0, 1.0)
    mask_full = _resize_2d(mask, H, W, "nearest")
    return em_full, mask_full


# ----------------------------------------------------------------------------------------------- #
# LASED Swarm Edge
# ----------------------------------------------------------------------------------------------- #
class LasedSwarmEdge:
    """One-shot run: spawn a swarm at a point, simulate, return the learned edge map."""

    @classmethod
    def INPUT_TYPES(cls):
        return _swarm_inputs({
            "seed_x": ("INT", {"default": 0, "min": 0, "max": 16384,
                               "tooltip": "Spawn point x in input-image pixels (the 'click')."}),
            "seed_y": ("INT", {"default": 0, "min": 0, "max": 16384}),
        })

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("edge_map", "mask")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Learning Ant Swarm Edge Detection: a seeded ant swarm confined to the "
                   "clicked colour region walks and reinforces that region's boundary. "
                   "Outputs the edge-pheromone field and a binary mask.")

    def run(self, image, seed_x, seed_y, **p):
        ems, masks = [], []
        for i, img_u8 in enumerate(_batch_to_uint8(image)):
            H, W = img_u8.shape[:2]
            h, w = _sim_shape(H, W, p["max_side"])
            sim_img = _resize_rgb(img_u8, h, w, "area") if (h, w) != (H, W) else img_u8
            swarm = _make_swarm(sim_img, p["seed"] + i, p)
            sx, sy = _scale_xy(seed_x, seed_y, W, H, w, h)
            swarm.spawn(sx, sy, n_ants=p["ants"], hand=p["hand"])
            swarm.run(p["steps"])
            em, mask = _readouts(swarm, p, H, W)
            ems.append(em)
            masks.append(mask)
        return (_gray_to_image(ems), _fields_to_mask(masks))


# ----------------------------------------------------------------------------------------------- #
# LASED Multi-Seed
# ----------------------------------------------------------------------------------------------- #
class LasedMultiSeed:
    """Spawn several swarms (one per colour region) and merge their edge fields."""

    @classmethod
    def INPUT_TYPES(cls):
        return _swarm_inputs({
            "seeds": ("STRING", {"default": "64,64; 192,128", "multiline": True,
                                 "tooltip": "Spawn points as 'x,y; x,y; ...' in input-image pixels. "
                                            "Each point gets its own swarm and target colour."}),
        })

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("edge_map", "mask")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Runs one LASED swarm per seed point and merges the edge fields "
                   "(element-wise max) and masks (union) into a full-image contour map.")

    @staticmethod
    def _parse_seeds(seeds: str) -> List[Tuple[int, int]]:
        pts = []
        for part in seeds.replace("\n", ";").split(";"):
            part = part.strip()
            if not part:
                continue
            xy = part.split(",")
            if len(xy) != 2:
                raise ValueError(f"bad seed point {part!r}; expected 'x,y'")
            pts.append((int(float(xy[0])), int(float(xy[1]))))
        if not pts:
            raise ValueError("no seed points given; expected 'x,y; x,y; ...'")
        return pts

    def run(self, image, seeds, **p):
        points = self._parse_seeds(seeds)
        ems, masks = [], []
        for i, img_u8 in enumerate(_batch_to_uint8(image)):
            H, W = img_u8.shape[:2]
            h, w = _sim_shape(H, W, p["max_side"])
            sim_img = _resize_rgb(img_u8, h, w, "area") if (h, w) != (H, W) else img_u8
            em_merged = np.zeros((H, W), np.float32)
            mask_merged = np.zeros((H, W), np.float32)
            for j, (x, y) in enumerate(points):
                swarm = _make_swarm(sim_img, p["seed"] + i * len(points) + j, p)
                sx, sy = _scale_xy(x, y, W, H, w, h)
                swarm.spawn(sx, sy, n_ants=p["ants"], hand=p["hand"])
                swarm.run(p["steps"])
                em, mask = _readouts(swarm, p, H, W)
                em_merged = np.maximum(em_merged, em)
                mask_merged = np.maximum(mask_merged, mask)
            ems.append(em_merged)
            masks.append(mask_merged)
        return (_gray_to_image(ems), _fields_to_mask(masks))


# ----------------------------------------------------------------------------------------------- #
# LASED Food Map
# ----------------------------------------------------------------------------------------------- #
class LasedFoodMap:
    """Use a MASK as standing food so the swarm is biased toward user-chosen contours."""

    @classmethod
    def INPUT_TYPES(cls):
        spec = _swarm_inputs({
            "food": ("MASK", {"tooltip": "Where to reward: standing food is laid under this mask "
                                         "every tick — the offline analogue of 'success clicks'."}),
            "seed_x": ("INT", {"default": 0, "min": 0, "max": 16384}),
            "seed_y": ("INT", {"default": 0, "min": 0, "max": 16384}),
            "food_amount": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 50.0, "step": 0.1,
                                      "tooltip": "Food potential at fully-masked cells."}),
        })
        return spec

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("edge_map", "mask")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("LASED swarm run with a standing food field shaped by the input MASK: "
                   "ants are rewarded (and their trails reinforced) where the mask is bright, "
                   "steering the learned edges toward the contours you care about.")

    def run(self, image, food, seed_x, seed_y, food_amount, **p):
        food_np = food.detach().cpu().numpy().astype(np.float32)
        ems, masks = [], []
        for i, img_u8 in enumerate(_batch_to_uint8(image)):
            H, W = img_u8.shape[:2]
            h, w = _sim_shape(H, W, p["max_side"])
            sim_img = _resize_rgb(img_u8, h, w, "area") if (h, w) != (H, W) else img_u8
            f = food_np[min(i, len(food_np) - 1)]
            f_sim = _resize_2d(f, h, w, "bilinear").clip(0.0, 1.0)
            standing = (f_sim * food_amount).astype(np.float32)
            swarm = _make_swarm(sim_img, p["seed"] + i, p)
            sx, sy = _scale_xy(seed_x, seed_y, W, H, w, h)
            swarm.spawn(sx, sy, n_ants=p["ants"], hand=p["hand"])
            swarm.Phi = np.maximum(swarm.Phi, standing)

            def replenish(s, _t, _standing=standing):
                # standing food: never depletes below the authored level
                np.maximum(s.Phi, _standing, out=s.Phi)

            swarm.run(p["steps"], on_step=replenish)
            em, mask = _readouts(swarm, p, H, W)
            ems.append(em)
            masks.append(mask)
        return (_gray_to_image(ems), _fields_to_mask(masks))


# ----------------------------------------------------------------------------------------------- #
# LASED Overlay
# ----------------------------------------------------------------------------------------------- #
class LasedOverlay:
    """Composite the glowing contour over the original image for previews."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "edge_map": ("IMAGE", {"tooltip": "Edge-pheromone IMAGE from a LASED swarm node."}),
                "color": ("STRING", {"default": "#00FFFF"}),
                "alpha": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
                "threshold": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.95, "step": 0.01,
                                        "tooltip": "Edge intensity below this is left untouched."}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Overlays a LASED edge map on the source image as a glowing contour."

    def run(self, image, edge_map, color, alpha, threshold):
        col = np.array(_parse_color(color), np.float64)
        imgs = _batch_to_uint8(image)
        em_np = edge_map.detach().cpu().numpy().astype(np.float32)
        frames = []
        for i, img_u8 in enumerate(imgs):
            H, W = img_u8.shape[:2]
            em = em_np[min(i, len(em_np) - 1)]
            if em.ndim == 3:
                em = em.mean(axis=-1)
            em = _resize_2d(em, H, W, "bilinear").clip(0.0, 1.0)
            out = img_u8.astype(np.float64).copy()
            sel = em > threshold
            a = (em * alpha)[..., None]
            out = np.where(sel[..., None], out * (1 - a) + col * a, out)
            frames.append(np.clip(out, 0, 255).astype(np.uint8))
        return (_uint8_to_image(frames),)


# ----------------------------------------------------------------------------------------------- #
# LASED Animate
# ----------------------------------------------------------------------------------------------- #
class LasedAnimate:
    """Emit the simulation as a frame batch for video/preview nodes."""

    @classmethod
    def INPUT_TYPES(cls):
        spec = _swarm_inputs({
            "seed_x": ("INT", {"default": 0, "min": 0, "max": 16384}),
            "seed_y": ("INT", {"default": 0, "min": 0, "max": 16384}),
            "frames": ("INT", {"default": 60, "min": 2, "max": 600,
                               "tooltip": "Number of overlay frames captured across the run."}),
        })
        return spec

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Runs a LASED swarm and captures overlay frames as the contour emerges — "
                   "feed the IMAGE batch to video-combine or preview-animation nodes. "
                   "Uses the first image of the batch.")

    def run(self, image, seed_x, seed_y, frames, **p):
        img_u8 = _batch_to_uint8(image)[0]
        H, W = img_u8.shape[:2]
        h, w = _sim_shape(H, W, p["max_side"])
        sim_img = _resize_rgb(img_u8, h, w, "area") if (h, w) != (H, W) else img_u8
        swarm = _make_swarm(sim_img, p["seed"], p)
        sx, sy = _scale_xy(seed_x, seed_y, W, H, w, h)
        swarm.spawn(sx, sy, n_ants=p["ants"], hand=p["hand"])

        every = max(1, p["steps"] // frames)
        captured: List[np.ndarray] = []

        def hook(s, t):
            if t % every == 0 and len(captured) < frames:
                captured.append(_resize_rgb(s.overlay(), H, W, "bilinear"))

        swarm.run(p["steps"], on_step=hook)
        captured.append(_resize_rgb(swarm.overlay(), H, W, "bilinear"))  # final state
        return (_uint8_to_image(captured),)


# ----------------------------------------------------------------------------------------------- #
# LASED Point Picker
# ----------------------------------------------------------------------------------------------- #
class LasedPointPicker:
    """Visual seed-point picker: click on the image preview, output seed_x / seed_y.

    The companion frontend extension (`web/lased_point_picker.js`) renders the input
    image inside the node, lets the user click/drag a crosshair, and stores the choice
    in the `point` widget. At execution time the point is resolved against the actual
    image dimensions and emitted as INT coordinates plus a 'x,y' STRING (which the
    Multi-Seed `seeds` field also accepts).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "point": ("STRING", {
                    "default": "0.5,0.5",
                    "tooltip": "Picked point. Values <= 1.0 are image fractions (what "
                               "clicking writes); larger values are absolute pixels.",
                }),
            }
        }

    RETURN_TYPES = ("INT", "INT", "STRING")
    RETURN_NAMES = ("seed_x", "seed_y", "point_str")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = ("Point-and-click seed picker: shows the input image inside the node "
                   "(refresh button loads it without running the whole workflow), click "
                   "to place the crosshair, then wire seed_x/seed_y into the LASED swarm "
                   "nodes (convert their seed widgets to inputs).")

    @staticmethod
    def _parse_point(point: str) -> Tuple[float, float]:
        parts = [s.strip() for s in str(point).replace(";", ",").split(",") if s.strip()]
        if len(parts) != 2:
            raise ValueError(f"bad point {point!r}; expected 'x,y'")
        fx, fy = float(parts[0]), float(parts[1])
        if fx < 0 or fy < 0:
            raise ValueError(f"bad point {point!r}; coordinates must be >= 0")
        return fx, fy

    def run(self, image, point):
        fx, fy = self._parse_point(point)
        H, W = int(image.shape[1]), int(image.shape[2])
        if fx <= 1.0 and fy <= 1.0:  # fractional form (what the click UI writes)
            x, y = round(fx * (W - 1)), round(fy * (H - 1))
        else:  # absolute pixels (manual entry)
            x, y = round(fx), round(fy)
        x = int(np.clip(x, 0, W - 1))
        y = int(np.clip(y, 0, H - 1))
        ui_images = _save_ui_preview(_batch_to_uint8(image)[0])
        return {"ui": {"images": ui_images}, "result": (x, y, f"{x},{y}")}


NODE_CLASS_MAPPINGS = {
    "LasedSwarmEdge": LasedSwarmEdge,
    "LasedMultiSeed": LasedMultiSeed,
    "LasedFoodMap": LasedFoodMap,
    "LasedOverlay": LasedOverlay,
    "LasedAnimate": LasedAnimate,
    "LasedPointPicker": LasedPointPicker,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LasedSwarmEdge": "LASED Swarm Edge",
    "LasedMultiSeed": "LASED Multi-Seed",
    "LasedFoodMap": "LASED Food Map",
    "LasedOverlay": "LASED Overlay",
    "LasedAnimate": "LASED Animate",
    "LasedPointPicker": "LASED Point Picker",
}
