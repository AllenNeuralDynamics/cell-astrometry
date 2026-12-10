"""cell-astrometry: blind slice-to-volume localization of cells, using the Astrometry.net approach.

Finds where a 2D imaging plane sits inside a 3D cell volume, with no starting pose.
"""
from .api import Priors, Result, localize
from .core import Config, VolumeIndex, apply, design, search, verify
from .stack import SliceResult, StackConfig, Window, anchor_order, localize_stack, predict, warm_slice
from .warm import axis_from_solved, plane_normal, window_poses, window_search

__version__ = "0.2.1"

__all__ = ["Priors", "Result", "localize", "Config", "VolumeIndex", "apply", "design", "search", "verify",
           "axis_from_solved", "plane_normal", "window_poses", "window_search", "SliceResult", "StackConfig",
           "Window", "anchor_order", "localize_stack", "predict", "warm_slice", "__version__"]
