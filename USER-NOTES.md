# USER NOTES — ComfyUI-LASED-mask

Practical notes on installing and using the LASED (Learning Ant Swarm Edge Detection) node pack.

## Installation

### Via ComfyUI-Manager (recommended)

Search for **ComfyUI-LASED-mask** in ComfyUI-Manager and install. The Manager reads
`requirements.txt` automatically, so dependencies are handled for you.

### Manual install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/MushroomFleet/ComfyUI-LASED-mask
```

Then restart ComfyUI. The nodes appear under the **LASED** category:

| Node | What it does |
|---|---|
| **LASED Swarm Edge** | One-shot run: spawn a swarm at a point, trace that colour region's boundary. Outputs `edge_map` (IMAGE) and `mask` (MASK). |
| **LASED Multi-Seed** | One swarm per seed point ("x,y; x,y; ..."), merged into a full-image contour map. |
| **LASED Food Map** | Reward-guided variant: a MASK input marks where ants get extra reinforcement. |
| **LASED Overlay** | Composites an edge map over the source image in a chosen colour. |
| **LASED Animate** | Captures the simulation as a frame batch — feed it to video-combine or preview-animation nodes. |

### Do I need to run `pip install -r requirements.txt`?

**For almost all users: no.**

- The only hard dependency is **numpy**, which every ComfyUI install already ships (torch
  requires it). The core simulation (`lased_core.py`) was deliberately written torch-free and
  ComfyUI-free, with numpy as its single requirement.
- **scipy is optional.** When present it is used for faster Gaussian diffusion and
  connected-component labelling; when absent the code falls back to a pure-numpy box blur and
  BFS labelling. The test suite passes 9/9 both with and without scipy, so the fallback paths
  are verified, not theoretical. Most ComfyUI installs have scipy anyway.
- `requirements.txt` lists only `numpy` (with scipy commented out as optional), so running it
  will almost always report "already satisfied."

The one case where it matters is a minimal or portable ComfyUI environment that somehow lacks
numpy. Then run:

```bash
pip install -r requirements.txt
```

using the **same Python environment ComfyUI runs in** — on Windows portable builds that means
the embedded interpreter, e.g.:

```
python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-LASED-mask\requirements.txt
```

## Quick start

A smoke-test workflow is included at `workflows/lased_smoke.json`:
load an image, run **LASED Swarm Edge**, composite with **LASED Overlay**, and save.
Load it via ComfyUI's *Load* menu (or drag the JSON onto the canvas) and swap in your own image.

## Usage tips

### Placing the seed

- **Coordinates are in input-image pixels.** `seed_x` / `seed_y` must land *inside* the colour
  region you want traced — think of it as the "click" — not on the edge itself.
- For several regions at once, use **LASED Multi-Seed** and list points as `x,y; x,y; ...`.
  Each point gets its own swarm and its own target colour.

### The knobs that matter

- **`tolerance` is the most important parameter** (default 40 for RGB). Lower values give a
  tighter region. In the `lab` colour space distances run smaller — try 10–25 there.
- **`mode` defaults to `masking`**: the MASK output is the cleaned sticky-latch contour
  (gap-closed, despeckled). Switch to `classic` for the raw thresholded pheromone field
  (then `mask_threshold` applies).
- **`max_side` (default 512)** caps the simulation grid; outputs are resampled back to the
  input resolution. Set it to `0` to simulate at full resolution (slower, sharper).
- **`steps`** controls simulation length — more steps give cleaner, more complete contours.

### Reproducibility

Same seed + same parameters = identical output. In a batch, item *i* runs with `seed + i`,
so every image in the batch is independently reproducible.

## Troubleshooting

- **Nodes don't appear after install:** make sure the folder sits directly in
  `ComfyUI/custom_nodes/` and restart ComfyUI fully (not just a browser refresh).
- **`ModuleNotFoundError: numpy`:** you're in a stripped-down environment — run
  `pip install -r requirements.txt` with ComfyUI's own Python (see above).
- **Mask grabs too much / too little:** adjust `tolerance` first; also confirm the seed point
  actually lands inside the target region, not on its boundary.
- **Output looks blocky:** raise `max_side` (or set it to 0) so the simulation runs closer to
  the input resolution.
