"""
LASED core -- Learning Ant Swarm Edge Detection (+ Stage 2 masking mode)
========================================================================

This is the simulation core for the ComfyUI-LASED-mask node pack. It is a copy of the
reference implementation (`LASED.py` from the LASED repository, contract:
`LASED-grounding.md`) extended with the Stage 2 masking mode specified in
`stage2-masking-mode-expansion.md`:

* **classic mode** -- byte-identical behaviour to the reference `LasedSwarm`: the masking
  additions never touch the RNG stream or the field updates, so the same seed produces
  the same edge-pheromone field as the reference Python core.
* **masking mode** -- three freeze mechanisms that capture the swarm's answer as a
  permanent, exportable mask:
  1. *Sticky latch*: a persistent `M` layer latches any cell whose edge pheromone crosses
     a most-trodden threshold at deposit time (`E > mask_theta * max(emax, mask_floor)`).
     The latch is one-way; latched cells never decay.
  2. *TTF (time-to-freeze)*: after `freeze_after` ticks since the latest arm (spawn /
     unfreeze) the simulation freezes completely.
  3. *No-decay*: optionally stop edge-pheromone evaporation (explore pheromone still
     evaporates so anti-clumping keeps working).
  On freeze a cleanup pass runs: morphological closing of 1-2px gaps, then connected
  component filtering that keeps the dominant contour(s) (`KEEP_RATIO`) and drops
  stray-ant speckle.

Core deps: numpy. Optional: scipy (faster diffusion + component labelling).
This module is intentionally torch-free and ComfyUI-free so it stays testable standalone.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

# ----------------------------------------------------------------------------------------------- #
# Optional dependencies (graceful fallback)
# ----------------------------------------------------------------------------------------------- #
try:
    from scipy.ndimage import gaussian_filter, label as _scipy_label  # type: ignore
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False

# Headings as (drow, dcol). N=up, E=right, S=down, W=left.
HEADINGS = {
    "N": (-1, 0),
    "E": (0, 1),
    "S": (1, 0),
    "W": (0, -1),
}
_ORDER = ["N", "E", "S", "W"]  # clockwise


def _rotate(heading: str, turn: int) -> str:
    """turn = -1 (left), 0 (straight), +1 (right) in 90-degree steps."""
    i = _ORDER.index(heading)
    return _ORDER[(i + turn) % 4]


# ----------------------------------------------------------------------------------------------- #
# Colour spaces
# ----------------------------------------------------------------------------------------------- #
def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb uint8/float in [0,255], shape (...,3) -> CIELAB (D65). Vectorised."""
    arr = rgb.astype(np.float64) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = r * 0.4124 + g * 0.3576 + b * 0.1805
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = r * 0.0193 + g * 0.1192 + b * 0.9505
    x /= 0.95047
    z /= 1.08883

    def f(t):
        d = 6.0 / 29.0
        return np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4.0 / 29.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return np.stack([L, a, bb], axis=-1)


def _distance_field(world: np.ndarray, target: np.ndarray, color_space: str) -> np.ndarray:
    """Per-pixel colour distance from `target`, shape (H, W)."""
    if color_space == "rgb":
        diff = world.astype(np.float64) - target.astype(np.float64)
        return np.sqrt(np.sum(diff * diff, axis=2))
    if color_space == "weighted":  # luminance-weighted euclidean
        w = np.array([0.30, 0.59, 0.11])
        diff = (world.astype(np.float64) - target.astype(np.float64)) * np.sqrt(w)
        return np.sqrt(np.sum(diff * diff, axis=2))
    if color_space == "lab":
        lab = _srgb_to_lab(world)
        tlab = _srgb_to_lab(target.reshape(1, 1, 3))[0, 0]
        diff = lab - tlab
        return np.sqrt(np.sum(diff * diff, axis=2))
    raise ValueError(f"unknown color_space: {color_space!r}")


# ----------------------------------------------------------------------------------------------- #
# Diffusion helpers
# ----------------------------------------------------------------------------------------------- #
def _box_blur(field: np.ndarray) -> np.ndarray:
    """3x3 box blur with edge replication, pure numpy."""
    p = np.pad(field, 1, mode="edge")
    acc = np.zeros_like(field)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            acc += p[dr:dr + field.shape[0], dc:dc + field.shape[1]]
    return acc / 9.0


def _diffuse(field: np.ndarray, k: float, sigma: float = 1.0) -> np.ndarray:
    if k <= 0:
        return field
    blurred = gaussian_filter(field, sigma) if _HAVE_SCIPY else _box_blur(field)
    return (1.0 - k) * field + k * blurred


# ----------------------------------------------------------------------------------------------- #
# Mask cleanup (Stage 2, Algorithm 4)
# ----------------------------------------------------------------------------------------------- #
KEEP_RATIO = 0.25

# Boundary convention (matches the TS/Rust cleanupMask exactly): out-of-bounds counts as
# 0 for dilation and 1 for erosion (border-preserving). Components are 8-connected.


def _dilate(src: np.ndarray) -> np.ndarray:
    """8-neighbourhood dilation; OOB = 0."""
    p = np.pad(src.astype(bool), 1, mode="constant", constant_values=False)
    out = np.zeros(src.shape, bool)
    H, W = src.shape
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            out |= p[dr:dr + H, dc:dc + W]
    return out


def _erode(src: np.ndarray) -> np.ndarray:
    """8-neighbourhood erosion; OOB = 1."""
    p = np.pad(src.astype(bool), 1, mode="constant", constant_values=True)
    out = np.ones(src.shape, bool)
    H, W = src.shape
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            out &= p[dr:dr + H, dc:dc + W]
    return out


def _label_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """8-connected component labelling. Returns (labels int32, n_components)."""
    if _HAVE_SCIPY:
        labels, n = _scipy_label(mask, structure=np.ones((3, 3), int))
        return labels.astype(np.int32), int(n)
    # pure-python BFS fallback (identical result)
    H, W = mask.shape
    labels = np.zeros((H, W), np.int32)
    n = 0
    for sy in range(H):
        for sx in range(W):
            if not mask[sy, sx] or labels[sy, sx]:
                continue
            n += 1
            stack = [(sy, sx)]
            labels[sy, sx] = n
            while stack:
                y, x = stack.pop()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not labels[ny, nx]:
                            labels[ny, nx] = n
                            stack.append((ny, nx))
    return labels, n


def cleanup_mask(M: np.ndarray) -> Tuple[np.ndarray, int]:
    """Close small gaps, keep dominant components.

    M: (H, W) uint8/bool latch layer. Returns (cleaned uint8 mask, kept cell count).
    Integer-exact: same conventions as the TS `cleanupMask` / Rust `cleanup_mask`.
    """
    closed = _erode(_dilate(M.astype(bool)))
    labels, n = _label_components(closed)
    if n == 0:
        return np.zeros(M.shape, np.uint8), 0
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sizes[0] = 0
    floor = sizes.max() * KEEP_RATIO
    keep = sizes >= floor
    keep[0] = False
    out = keep[labels].astype(np.uint8)
    return out, int(out.sum())


# ----------------------------------------------------------------------------------------------- #
# Ant
# ----------------------------------------------------------------------------------------------- #
@dataclass
class Ant:
    r: int
    c: int
    heading: str
    hand: str = "left"            # which side to keep the outside on
    alive: bool = True
    age: int = 0
    stuck: int = 0
    energy: float = 0.0
    last_reward: int = -10000
    trace: deque = field(default_factory=lambda: deque(maxlen=24))


# ----------------------------------------------------------------------------------------------- #
# The swarm / world
# ----------------------------------------------------------------------------------------------- #
class LasedSwarm:
    """A LASED world: an image, its pheromone fields, and a population of ants."""

    def __init__(
        self,
        image: np.ndarray,
        tolerance: float = 40.0,
        color_space: str = "rgb",
        connectivity: int = 8,
        seed: Optional[int] = None,
        # decision weights (w in the grounding doc)
        w_region: float = 1.6,
        w_edge: float = 1.4,
        w_wall: float = 1.0,
        w_explore: float = 0.6,
        w_trail: float = 1.0,
        w_food: float = 1.2,
        # search params
        beta: float = 4.0,
        epsilon: float = 0.05,
        # pheromone params
        delta_X: float = 1.0,
        delta_E: float = 1.0,
        delta_E_reward: float = 2.5,
        reward_cooldown: int = 4,
        rho_X: float = 0.96,
        rho_E: float = 0.995,
        k_food: float = 0.18,
        k_edge: float = 0.05,
        # food / learning
        food_eps: float = 0.05,
        food_value: float = 1.0,
        gamma: float = 0.9,
        lr: float = 0.0,
        # life
        max_age: int = 100000,
        max_stuck: int = 16,
        # Stage 2 masking mode
        mode: str = "classic",
        mask_theta: float = 0.2,
        mask_floor: float = 20.0,
        freeze_after: int = 0,
        no_decay: bool = False,
    ):
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        self.world = np.ascontiguousarray(image[..., :3]).astype(np.uint8)
        self.H, self.W = self.world.shape[:2]
        self.color_space = color_space
        self.connectivity = connectivity
        self.tolerance = float(tolerance)
        self.rng = np.random.default_rng(seed)

        # weights as a dict so the optional policy update (Section 7.3) is trivial
        self.w = dict(region=w_region, edge=w_edge, wall=w_wall,
                      explore=w_explore, trail=w_trail, food=w_food)
        self.beta, self.epsilon = beta, epsilon
        self.delta_X, self.delta_E, self.delta_E_reward = delta_X, delta_E, delta_E_reward
        self.reward_cooldown = reward_cooldown
        self.rho_X, self.rho_E = rho_X, rho_E
        self.k_food, self.k_edge = k_food, k_edge
        self.food_eps, self.food_value, self.gamma, self.lr = food_eps, food_value, gamma, lr
        self.max_age, self.max_stuck = max_age, max_stuck

        # fields
        self.X = np.zeros((self.H, self.W), np.float32)   # explore pheromone
        self.E = np.zeros((self.H, self.W), np.float32)   # edge pheromone (the output)
        self.Phi = np.zeros((self.H, self.W), np.float32)  # food potential

        self.target: Optional[np.ndarray] = None
        self.in_region = np.zeros((self.H, self.W), bool)
        self.is_edge = np.zeros((self.H, self.W), bool)
        self.ants: List[Ant] = []
        self.ticks = 0
        # baselines for the optional policy update
        self._feat_baseline = {k: 0.0 for k in self.w}

        # Stage 2 masking state
        if mode not in ("classic", "masking"):
            raise ValueError(f"unknown mode: {mode!r}")
        self.mode = mode
        self.mask_theta = float(mask_theta)
        self.mask_floor = float(mask_floor)
        self.freeze_after = int(freeze_after)
        self.no_decay = bool(no_decay)
        self.M = np.zeros((self.H, self.W), np.uint8)     # sticky latch layer (one-way)
        self.mask_cells = 0
        self.frozen = False
        self._arm_tick = 0

    # ---- masks ---------------------------------------------------------------------------------
    def _recompute_masks(self) -> None:
        dist = _distance_field(self.world, self.target, self.color_space)
        self.in_region = dist <= self.tolerance
        inr = self.in_region
        out = ~inr
        touches_out = np.zeros_like(inr)
        if self.connectivity == 8:
            shifts = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                      (0, 1), (1, -1), (1, 0), (1, 1)]
        else:
            shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        padded = np.pad(out, 1, mode="constant", constant_values=True)  # off-grid counts as outside
        for dr, dc in shifts:
            touches_out |= padded[1 + dr:1 + dr + self.H, 1 + dc:1 + dc + self.W]
        self.is_edge = inr & touches_out

    def set_tolerance(self, tolerance: float) -> None:
        self.tolerance = float(tolerance)
        if self.target is not None:
            self._recompute_masks()

    # ---- population ----------------------------------------------------------------------------
    def spawn(self, x: int, y: int, n_ants: int = 200, hand: str = "left") -> None:
        """Spawn a swarm at pixel (x=col, y=row). Adopts that pixel's colour as the target."""
        x = int(np.clip(x, 0, self.W - 1))
        y = int(np.clip(y, 0, self.H - 1))
        self.target = self.world[y, x].astype(np.float64)
        self._recompute_masks()
        for i in range(n_ants):
            h = _ORDER[self.rng.integers(0, 4)]
            hd = hand if hand in ("left", "right") else ("left" if i % 2 == 0 else "right")
            self.ants.append(Ant(r=y, c=x, heading=h, hand=hd))
        self._arm_tick = self.ticks  # re-arm TTF on any spawn

    def add_food(self, x: int, y: int, amount: float = 5.0, radius: int = 6) -> None:
        """Drop a food/reward source at (x=col, y=row) -- the 'success' click."""
        x = int(np.clip(x, 0, self.W - 1))
        y = int(np.clip(y, 0, self.H - 1))
        yy, xx = np.ogrid[:self.H, :self.W]
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        bump = amount * np.exp(-d2 / (2.0 * (radius ** 2)))
        self.Phi += bump.astype(np.float32)

    # ---- Stage 2: freeze lifecycle ---------------------------------------------------------------
    def freeze(self) -> None:
        """Freeze the simulation and run the mask cleanup pass. Idempotent."""
        if self.frozen or self.mode != "masking":
            return
        self.frozen = True
        self.M, self.mask_cells = cleanup_mask(self.M)

    def unfreeze(self) -> None:
        self.frozen = False
        self._arm_tick = self.ticks  # re-arm TTF relative to now

    def set_mode(self, mode: str) -> None:
        if mode not in ("classic", "masking"):
            raise ValueError(f"unknown mode: {mode!r}")
        if mode == self.mode:
            return
        self.mode = mode
        if mode == "classic" and self.frozen:
            self.unfreeze()
        self._arm_tick = self.ticks

    # ---- decision rule -------------------------------------------------------------------------
    def _features(self, ant: Ant, turn: int,
                  xmax: float, emax: float, phimax: float) -> Optional[Tuple[dict, int, int, str]]:
        """Return (feature dict, nr, nc, new_heading) for a candidate move, or None if off-grid."""
        nh = _rotate(ant.heading, turn)
        dr, dc = HEADINGS[nh]
        nr, nc = ant.r + dr, ant.c + dc
        if not (0 <= nr < self.H and 0 <= nc < self.W):
            return None
        inr = bool(self.in_region[nr, nc])
        edge = bool(self.is_edge[nr, nc])
        # wall term: keep the outside on the ant's chosen hand after the move
        hand_turn = -1 if ant.hand == "left" else +1
        hh = _rotate(nh, hand_turn)
        hdr, hdc = HEADINGS[hh]
        sr, sc = nr + hdr, nc + hdc
        if not (0 <= sr < self.H and 0 <= sc < self.W):
            wall = 1.0  # off-grid is "outside" -> wall present
        else:
            wall = 1.0 if not self.in_region[sr, sc] else 0.0
        explore = 1.0 - (self.X[nr, nc] / xmax if xmax > 0 else 0.0)
        trail = (self.E[nr, nc] / emax) if emax > 0 else 0.0
        food = 0.0
        if phimax > 0:
            food = float(np.clip((self.Phi[nr, nc] - self.Phi[ant.r, ant.c]) / phimax, 0.0, 1.0))
        feats = dict(region=1.0 if inr else 0.0, edge=1.0 if edge else 0.0,
                     wall=wall, explore=explore, trail=trail, food=food)
        return feats, nr, nc, nh

    def _choose(self, candidates) -> int:
        """Softmax over candidate desirabilities with an epsilon random floor."""
        scores = np.array([sum(self.w[k] * f[k] for k in self.w) for (f, *_rest) in candidates])
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, len(candidates)))
        scores = scores - scores.max()
        p = np.exp(self.beta * scores)
        p /= p.sum()
        return int(self.rng.choice(len(candidates), p=p))

    # ---- one tick ------------------------------------------------------------------------------
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self._tick()

    def _tick(self) -> None:
        if self.frozen or self.target is None:
            return
        emax_raw = float(self.E.max())  # latch reference (Stage 2); raw, before the `or` fallback
        xmax = float(self.X.max()) or 1.0
        emax = emax_raw or 1.0
        phimax = float(self.Phi.max())
        masking = self.mode == "masking"
        latch_ref = self.mask_theta * max(emax_raw, self.mask_floor)
        for ant in self.ants:
            if not ant.alive:
                continue
            cands = []
            for turn in (0, -1, 1):  # forward, left, right -- never reverse (Snake rule)
                cand = self._features(ant, turn, xmax, emax, phimax)
                if cand is not None:
                    cands.append(cand)
            if not cands:
                ant.stuck += 1
            else:
                idx = self._choose(cands)
                feats, nr, nc, nh = cands[idx]
                ant.r, ant.c, ant.heading = nr, nc, nh
                ant.trace.append((nr, nc))
                self.X[nr, nc] += self.delta_X
                if self.is_edge[nr, nc]:
                    self.E[nr, nc] += self.delta_E
                    # Stage 2 sticky latch: one-way, O(1), only on edge deposits
                    if masking and not self.M[nr, nc] and float(self.E[nr, nc]) > latch_ref:
                        self.M[nr, nc] = 1
                        self.mask_cells += 1
                ant.stuck = 0 if self.in_region[nr, nc] else ant.stuck + 1
                if self.Phi[nr, nc] > self.food_eps:
                    self._eat(ant, feats)
            ant.age += 1
            if ant.age > self.max_age or ant.stuck > self.max_stuck:
                ant.alive = False
        # field updates (Stage 2 no-decay: E evaporation skipped; X always evaporates)
        self.X *= self.rho_X
        if not (masking and self.no_decay):
            self.E *= self.rho_E
        self.Phi = _diffuse(self.Phi, self.k_food)
        if self.k_edge > 0:
            self.E = _diffuse(self.E, self.k_edge)
        self.ticks += 1
        # Stage 2 TTF
        if masking and self.freeze_after > 0 and self.ticks - self._arm_tick >= self.freeze_after:
            self.freeze()

    def _eat(self, ant: Ant, feats: dict) -> None:
        """Consume local food and reinforce the path that found it (Section 7)."""
        if ant.age - ant.last_reward < self.reward_cooldown:
            return
        ant.last_reward = ant.age
        r, c = ant.r, ant.c
        consumed = min(self.Phi[r, c], self.food_value)
        self.Phi[r, c] -= consumed
        ant.energy += consumed
        # credit assignment: reinforce the eligibility trace with decaying edge pheromone
        for k, (tr, tc) in enumerate(reversed(ant.trace)):
            self.E[tr, tc] += self.delta_E_reward * (self.gamma ** k)
        # optional policy update (REINFORCE-style, disabled when lr == 0)
        if self.lr > 0:
            reward = consumed
            for key in self.w:
                base = self._feat_baseline[key]
                self._feat_baseline[key] = 0.99 * base + 0.01 * feats[key]
                self.w[key] = float(np.clip(
                    self.w[key] + self.lr * reward * (feats[key] - base), 0.0, 4.0))

    # ---- convenience ---------------------------------------------------------------------------
    def run(self, steps: int = 400, on_step=None) -> None:
        for t in range(steps):
            if self.frozen:
                break
            self._tick()
            if on_step is not None:
                on_step(self, t)

    @property
    def alive_count(self) -> int:
        return sum(1 for a in self.ants if a.alive)

    def coverage(self, floor: float = 1.0) -> float:
        """Fraction of true boundary cells whose raw edge pheromone exceeds `floor`."""
        truth = self.is_edge
        n = int(truth.sum())
        if n == 0:
            return 0.0
        return float(((self.E > floor) & truth).sum()) / n

    # ---- output --------------------------------------------------------------------------------
    def edge_map(self, normalize: bool = True) -> np.ndarray:
        em = self.E.copy()
        if normalize:
            m = em.max()
            if m > 0:
                em = em / m
        return em

    def mask_map(self, theta: float = 0.15) -> np.ndarray:
        """The MASK output: cleaned latch layer in masking mode, thresholded E in classic.

        In masking mode this freezes first (idempotent) so the cleanup pass has run.
        Returns (H, W) float in {0, 1}.
        """
        if self.mode == "masking":
            self.freeze()
            return self.M.astype(np.float32)
        em = self.edge_map()
        return (em > theta).astype(np.float32)

    def overlay(self, color: Tuple[int, int, int] = (0, 255, 255), alpha: float = 0.85,
                theta: float = 0.05) -> np.ndarray:
        em = self.edge_map()
        out = self.world.astype(np.float64).copy()
        mask = em > theta
        a = (np.clip(em, 0, 1) * alpha)[..., None]
        col = np.array(color, np.float64)
        out = np.where(mask[..., None], out * (1 - a) + col * a, out)
        return np.clip(out, 0, 255).astype(np.uint8)
