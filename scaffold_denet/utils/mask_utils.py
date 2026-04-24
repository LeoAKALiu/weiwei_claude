"""Mask and trimap utilities."""

import cv2
import numpy as np


def generate_trimap(
    confidence: np.ndarray,
    fg_threshold: float = 0.7,
    bg_threshold: float = 0.3,
    erode_px: int = 10,
    dilate_px: int = 20,
) -> np.ndarray:
    """Convert a float confidence map to a trimap (0/128/255).

    Returns:
        uint8 HxW array where:
          255 = definite foreground (net)
          128 = unknown (transition zone)
            0 = definite background
    """
    fg_mask = (confidence > fg_threshold).astype(np.uint8) * 255
    bg_mask = (confidence <= bg_threshold).astype(np.uint8) * 255

    # Erode the FG region to get a conservative definite-FG core
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        fg_eroded = cv2.erode(fg_mask, k, iterations=1)
    else:
        fg_eroded = fg_mask

    # Dilate the FG region to define the unknown band boundary
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        fg_dilated = cv2.dilate(fg_mask, k, iterations=1)
    else:
        fg_dilated = fg_mask

    trimap = np.zeros_like(fg_mask)
    trimap[fg_dilated > 0] = 128      # unknown band
    trimap[bg_mask > 0] = 0           # explicit background overrides unknown
    trimap[fg_eroded > 0] = 255       # definite foreground overrides unknown

    return trimap


def morph_close_open(
    mask: np.ndarray,
    close_k: int = 7,
    open_k: int = 3,
) -> np.ndarray:
    """Close small holes, then open small blobs in a float confidence map."""
    u8 = (mask * 255).clip(0, 255).astype(np.uint8)
    if close_k > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, k)
    if open_k > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, k)
    return (u8.astype(np.float32) / 255.0).clip(0, 1)


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove connected components smaller than min_area pixels from a binary mask."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for lbl in range(1, n_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lbl] = 255
    return cleaned
