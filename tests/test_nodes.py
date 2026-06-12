"""
Node-layer smoke tests for ComfyUI-LASED-mask (needs torch; no ComfyUI required).

Exercises every node with synthetic ComfyUI-shaped tensors and checks output shapes,
value ranges, and per-seed determinism through the tensor adapters.

Run:  python tests/test_nodes.py    # or: pytest tests/test_nodes.py
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import nodes  # noqa: E402


def blob_image(batch=1, size=160):
    """(B, H, W, 3) float tensor: background with one rectangular colour blob."""
    img = np.zeros((size, size, 3), np.float32)
    img[...] = (40 / 255, 90 / 255, 160 / 255)
    img[40:120, 30:130] = (200 / 255, 80 / 255, 40 / 255)
    return torch.from_numpy(np.stack([img] * batch))


BASE = dict(tolerance=40.0, ants=200, steps=300, color_space="rgb", hand="both",
            beta=4.0, epsilon=0.05, seed=7, mode="masking", mask_threshold=0.15,
            sticky_threshold=0.2, freeze_after=0, no_decay=False, max_side=128)


def test_swarm_edge_shapes_and_determinism():
    img = blob_image(batch=2)
    node = nodes.LasedSwarmEdge()
    em, mask = node.run(img, seed_x=80, seed_y=80, **BASE)
    assert em.shape == (2, 160, 160, 3)
    assert mask.shape == (2, 160, 160)
    assert 0.0 <= float(em.min()) and float(em.max()) <= 1.0
    assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}
    assert float(mask.sum()) > 0, "mask should have latched the blob boundary"
    em2, mask2 = node.run(img, seed_x=80, seed_y=80, **BASE)
    assert torch.equal(em, em2) and torch.equal(mask, mask2), "same seed must reproduce"


def test_swarm_edge_classic():
    img = blob_image()
    node = nodes.LasedSwarmEdge()
    p = dict(BASE, mode="classic")
    em, mask = node.run(img, seed_x=80, seed_y=80, **p)
    assert float(mask.sum()) > 0


def test_multi_seed():
    img = blob_image()
    node = nodes.LasedMultiSeed()
    em, mask = node.run(img, seeds="80,80; 5,5", **BASE)
    assert em.shape == (1, 160, 160, 3)
    assert mask.shape == (1, 160, 160)
    assert float(mask.sum()) > 0


def test_multi_seed_parse_errors():
    try:
        nodes.LasedMultiSeed._parse_seeds("nonsense")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for a bad seeds string")


def test_food_map():
    img = blob_image()
    food = torch.zeros((1, 160, 160))
    food[0, 38:42, 30:130] = 1.0  # reward the top edge of the blob
    node = nodes.LasedFoodMap()
    em, mask = node.run(img, food, seed_x=80, seed_y=80, food_amount=5.0, **BASE)
    assert em.shape == (1, 160, 160, 3) and mask.shape == (1, 160, 160)
    # the rewarded top edge should carry more pheromone than the unrewarded bottom edge
    top = float(em[0, 38:42, 30:130].sum())
    bottom = float(em[0, 118:122, 30:130].sum())
    assert top > bottom, f"standing food should bias the swarm (top {top:.1f} vs bottom {bottom:.1f})"


def test_overlay():
    img = blob_image()
    node = nodes.LasedSwarmEdge()
    em, _ = node.run(img, seed_x=80, seed_y=80, **BASE)
    out, = nodes.LasedOverlay().run(img, em, color="#00FFFF", alpha=0.85, threshold=0.05)
    assert out.shape == (1, 160, 160, 3)
    assert not torch.equal(out, img), "overlay should have painted the contour"


def test_overlay_color_parse():
    assert nodes._parse_color("#0ff") == (0, 255, 255)
    assert nodes._parse_color("00FFFF") == (0, 255, 255)
    try:
        nodes._parse_color("#12345")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for a bad colour")


def test_animate():
    img = blob_image()
    p = dict(BASE, steps=120)
    frames, = nodes.LasedAnimate().run(img, seed_x=80, seed_y=80, frames=10, **p)
    assert frames.shape[1:] == (160, 160, 3)
    assert 10 <= frames.shape[0] <= 11  # captured frames + the final state
    assert not torch.equal(frames[0], frames[-1]), "the contour should emerge across frames"


def test_point_picker():
    img = blob_image()  # 160x160
    node = nodes.LasedPointPicker()
    out = node.run(img, point="0.5,0.5")  # fractional form
    assert out["result"] == (80, 80, "80,80")
    assert out["ui"]["images"] == []  # no ComfyUI server in tests -> no preview written
    out = node.run(img, point="30, 40")  # absolute-pixel form
    assert out["result"] == (30, 40, "30,40")
    out = node.run(img, point="500,500")  # clamped to the image
    assert out["result"] == (159, 159, "159,159")


def test_point_picker_parse_errors():
    for bad in ("nonsense", "1,2,3", "-4,8", ""):
        try:
            nodes.LasedPointPicker._parse_point(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for point {bad!r}")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
