"""Stage 2: Green net confidence map and trimap generation."""

import os

import cv2
import numpy as np

from .utils.color_utils import compute_hsv_green_mask, compute_exg_mask
from .utils.mask_utils import generate_trimap, morph_close_open
from .utils.viz_utils import apply_heatmap_overlay, make_panel, save_debug


def compute_green_confidence(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Compute per-pixel green-net confidence map in [0, 1].

    Combines a soft HSV mask and the Excess Green index.

    Args:
        frame: BGR uint8 HxWx3 image.
        cfg:   Full pipeline config dict.

    Returns:
        HxW float32 array, higher = more likely green net.
    """
    s2 = cfg["stage2_green_confidence"]

    hsv_conf = compute_hsv_green_mask(
        frame,
        hsv_lower=s2["hsv_lower"],
        hsv_upper=s2["hsv_upper"],
        blur_kernel=s2["blur_kernel"],
    )

    exg_conf = compute_exg_mask(frame)
    # Only keep ExG values above a small threshold
    exg_conf = np.where(exg_conf > s2["exg_threshold"], exg_conf, 0.0).astype(np.float32)

    combined = (
        s2["hsv_weight"] * hsv_conf + s2["exg_weight"] * exg_conf
    ).astype(np.float32)
    combined = np.clip(combined, 0.0, 1.0)

    # Morphological clean-up
    combined = morph_close_open(
        combined,
        close_k=s2["morph_close_kernel"],
        open_k=s2["morph_open_kernel"],
    )

    return combined


def get_trimap(frame: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (confidence, trimap) for a single frame.

    Convenience wrapper that runs compute_green_confidence then generate_trimap.
    """
    s2 = cfg["stage2_green_confidence"]
    conf = compute_green_confidence(frame, cfg)
    trimap = generate_trimap(
        conf,
        fg_threshold=s2["trimap_fg_threshold"],
        bg_threshold=s2["trimap_bg_threshold"],
        erode_px=s2["trimap_erode_px"],
        dilate_px=s2["trimap_dilate_px"],
    )
    return conf, trimap


def save_green_conf_debug(
    frame: np.ndarray,
    hsv_conf: np.ndarray,
    exg_conf: np.ndarray,
    combined_conf: np.ndarray,
    trimap: np.ndarray,
    output_path: str,
    downsample: int = 1,
) -> None:
    """Save a 5-panel debug image: orig | HSV | ExG | combined | trimap."""
    # Trimap as colour: BG=black, unknown=grey, FG=white
    trimap_vis = np.zeros((*trimap.shape, 3), dtype=np.uint8)
    trimap_vis[trimap == 128] = (128, 128, 128)
    trimap_vis[trimap == 255] = (255, 255, 255)

    hsv_overlay = apply_heatmap_overlay(frame, hsv_conf, alpha=0.65)
    exg_overlay = apply_heatmap_overlay(frame, exg_conf, alpha=0.65)
    comb_overlay = apply_heatmap_overlay(frame, combined_conf, alpha=0.65)

    panel = make_panel(
        [frame, hsv_overlay, exg_overlay, comb_overlay, trimap_vis],
        ["Original", "HSV conf", "ExG conf", "Combined", "Trimap"],
        target_height=360,
    )
    save_debug(panel, output_path, downsample=downsample)
