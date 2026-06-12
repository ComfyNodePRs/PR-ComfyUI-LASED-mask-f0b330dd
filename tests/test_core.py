"""
Core acceptance tests for ComfyUI-LASED-mask (torch-free; needs only numpy).

These mirror the acceptance checks from the upstream LASED plans:
  F-01  seeded determinism            (Beyond-LASED.md)
  M-01  sticky latch coverage         (stage2-masking-mode-expansion.md)
  M-02  mask persistence vs decay
  M-03  TTF full pause
  M-04  cleanup pass behaviour
  M-05  classic-mode regression (masking additions change nothing in classic)

Run with pytest, or directly:  python tests/test_core.py
"""

import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lased_core import LasedSwarm, cleanup_mask  # noqa: E402


# --------------------------------------------------------------------------------------------- #
# Test world: a 96x96 image with one rectangular colour blob.
# Blob rows 20..69, cols 15..74  ->  boundary ring = 2*50 + 2*60 - 4 = 216 edge cells.
# --------------------------------------------------------------------------------------------- #
def blob_world():
    img = np.zeros((96, 96, 3), np.uint8)
    img[...] = (40, 90, 160)            # background
    img[20:70, 15:75] = (200, 80, 40)   # blob
    return img


SPAWN = (45, 45)  # (x, y) inside the blob
EDGE_CELLS = 216


def e_hash(swarm):
    return hashlib.sha256(np.ascontiguousarray(swarm.E).tobytes()).hexdigest()[:16]


# --------------------------------------------------------------------------------------------- #
# F-01: same seed => byte-identical edge field
# --------------------------------------------------------------------------------------------- #
def test_f01_seeded_determinism():
    hashes = []
    for _ in range(2):
        s = LasedSwarm(blob_world(), seed=42)
        s.spawn(*SPAWN, n_ants=200, hand="both")
        s.run(300)
        hashes.append(e_hash(s))
    assert hashes[0] == hashes[1], "same seed must produce a byte-identical E field"


# --------------------------------------------------------------------------------------------- #
# M-05: masking additions are inert in classic mode
# --------------------------------------------------------------------------------------------- #
def test_m05_classic_regression():
    classic = LasedSwarm(blob_world(), seed=7)
    classic.spawn(*SPAWN, n_ants=200, hand="both")
    classic.run(300)
    assert classic.mask_cells == 0
    assert classic.M.sum() == 0
    assert not classic.frozen

    # masking mode with no freeze and decay on consumes the identical RNG stream,
    # so the E field must byte-match classic for the same seed
    masking = LasedSwarm(blob_world(), seed=7, mode="masking")
    masking.spawn(*SPAWN, n_ants=200, hand="both")
    masking.run(300)
    assert e_hash(masking) == e_hash(classic), \
        "the sticky latch must not perturb the simulation"


# --------------------------------------------------------------------------------------------- #
# M-01: latch coverage and latch locality
# --------------------------------------------------------------------------------------------- #
def test_m01_latch_coverage():
    s = LasedSwarm(blob_world(), seed=42, mode="masking")
    s.spawn(*SPAWN, n_ants=300, hand="both")
    s.run(400)
    assert int(s.is_edge.sum()) == EDGE_CELLS
    raw_cells = s.mask_cells
    assert raw_cells >= 0.8 * EDGE_CELLS, \
        f"expected the latch to cover most of the boundary, got {raw_cells}/{EDGE_CELLS}"
    # the latch only fires on edge deposits: every latched cell is on is_edge
    assert np.all(s.is_edge[s.M.astype(bool)]), "latched a non-edge cell"


# --------------------------------------------------------------------------------------------- #
# M-02: the mask persists while the live field decays
# --------------------------------------------------------------------------------------------- #
def test_m02_persistence():
    s = LasedSwarm(blob_world(), seed=42, mode="masking")
    s.spawn(*SPAWN, n_ants=300, hand="both")
    s.run(400)
    cells_before = s.mask_cells
    for a in s.ants:           # kill the swarm; only evaporation continues
        a.alive = False
    s.run(2000)
    assert s.mask_cells == cells_before, "the latch is one-way; it must never decay"
    assert s.coverage() < 0.2, \
        "the live E field should have decayed away (the '5 seconds and it's gone' observation)"


# --------------------------------------------------------------------------------------------- #
# M-03: TTF freeze is a full pause
# --------------------------------------------------------------------------------------------- #
def test_m03_ttf_full_pause():
    s = LasedSwarm(blob_world(), seed=42, mode="masking", freeze_after=200)
    s.spawn(*SPAWN, n_ants=200, hand="both")
    s.step(500)
    assert s.frozen
    assert s.ticks == 200, f"TTF must fire at tick 200 exactly, froze at {s.ticks}"
    h = e_hash(s)
    s.step(100)
    assert e_hash(s) == h, "frozen means nothing moves or decays"
    s.unfreeze()
    s.step(1)
    assert e_hash(s) != h, "unfreeze must resume the simulation"
    # unfreeze re-armed the TTF: freezes again 200 ticks after the unfreeze (tick 200 + 200)
    s.step(500)
    assert s.frozen and s.ticks == 400


# --------------------------------------------------------------------------------------------- #
# M-04: cleanup pass — close 2px gaps, drop speckle, keep the dominant ring
# --------------------------------------------------------------------------------------------- #
def test_m04_cleanup():
    H, W = 60, 80
    M = np.zeros((H, W), np.uint8)
    # a 40x30 rectangle ring (1px thick) ...
    M[10, 20:60] = 1
    M[40, 20:60] = 1
    M[10:41, 20] = 1
    M[10:41, 59] = 1
    # ... with a 2px gap at the top edge ...
    M[10, 38:40] = 0
    # ... and 7 isolated speckle pixels
    for y, x in [(3, 3), (5, 70), (50, 5), (55, 75), (25, 5), (3, 40), (55, 40)]:
        M[y, x] = 1
    cleaned, count = cleanup_mask(M)
    assert count == int(cleaned.sum())
    # speckle gone
    for y, x in [(3, 3), (5, 70), (50, 5), (55, 75), (25, 5), (3, 40), (55, 40)]:
        assert cleaned[y, x] == 0, f"speckle at ({y},{x}) survived cleanup"
    # gap closed: the ring is one 8-connected component
    from lased_core import _label_components
    _, n = _label_components(cleaned.astype(bool))
    assert n == 1, f"expected one connected ring after closing, got {n} components"
    # the ring itself survived
    assert count > 100


def test_m04_cleanup_empty():
    cleaned, count = cleanup_mask(np.zeros((30, 30), np.uint8))
    assert count == 0 and cleaned.sum() == 0


# --------------------------------------------------------------------------------------------- #
# no-decay keeps more pheromone than decay
# --------------------------------------------------------------------------------------------- #
def test_no_decay():
    a = LasedSwarm(blob_world(), seed=9, mode="masking", no_decay=False)
    b = LasedSwarm(blob_world(), seed=9, mode="masking", no_decay=True)
    for s in (a, b):
        s.spawn(*SPAWN, n_ants=200, hand="both")
        s.run(300)
    assert float(b.E.sum()) > float(a.E.sum()), "no-decay must retain more edge pheromone"


# --------------------------------------------------------------------------------------------- #
# mask_map readout contract
# --------------------------------------------------------------------------------------------- #
def test_mask_map_modes():
    s = LasedSwarm(blob_world(), seed=42, mode="masking")
    s.spawn(*SPAWN, n_ants=300, hand="both")
    s.run(400)
    m = s.mask_map()
    assert s.frozen, "mask_map must freeze (and clean) in masking mode"
    assert set(np.unique(m)).issubset({0.0, 1.0})

    c = LasedSwarm(blob_world(), seed=42)
    c.spawn(*SPAWN, n_ants=300, hand="both")
    c.run(400)
    mc = c.mask_map(theta=0.15)
    assert not c.frozen
    assert set(np.unique(mc)).issubset({0.0, 1.0})
    # classic mask is exactly the thresholded normalised edge map
    assert np.array_equal(mc, (c.edge_map() > 0.15).astype(np.float32))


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
