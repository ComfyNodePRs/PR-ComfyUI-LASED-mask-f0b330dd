"""ComfyUI-LASED-mask — Learning Ant Swarm Edge Detection nodes for ComfyUI.

A colour-region-aware, learnable edge/contour extractor (an alternative to Canny/HED):
a seeded ant swarm confined to a clicked colour region converges on that region's
boundary and, in masking mode, latches it into a clean exportable MASK.

Algorithm contract: LASED-grounding.md; masking mode: stage2-masking-mode-expansion.md
(both in the upstream LASED repository).
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
