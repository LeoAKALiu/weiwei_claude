"""Stage 4: Scaffold tube line detection and protection mask generation."""

import cv2
import numpy as np

from .utils.viz_utils import draw_lines_overlay, red_mask_overlay, make_panel, save_debug


def compute_protection_mask(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Detect scaffold tube line segments and return a binary protection mask.

    Protected pixels (mask == 255) must not be modified by fusion or inpainting.

    Args:
        frame: BGR uint8 HxWx3 reference frame.
        cfg:   Full pipeline config dict.

    Returns:
        HxW uint8 binary mask (255 = protected tube pixel).
    """
    s4 = cfg["stage4_scaffold_protect"]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # CLAHE pre-processing to enhance tube contrast through semi-transparent net
    clahe = cv2.createCLAHE(
        clipLimit=s4["clahe_clip_limit"],
        tileGridSize=(s4["clahe_tile_size"], s4["clahe_tile_size"]),
    )
    gray = clahe.apply(gray)

    lines = _detect_lines(gray, s4)
    mask = _draw_protection_mask(
        lines,
        shape=(frame.shape[0], frame.shape[1]),
        thickness=s4["line_thickness"],
        dilate_kernel=s4["dilate_kernel"],
        dilate_iterations=s4["dilate_iterations"],
    )
    return mask


def _detect_lines(gray: np.ndarray, s4: dict) -> list[tuple[int, int, int, int]]:
    """Run LSD then fall back to HoughLinesP if too few lines found."""
    method = s4["method"]
    lines = []

    if method in ("lsd", "lsd_hough"):
        lines = _detect_lines_lsd(
            gray,
            min_length=s4["lsd_min_length"],
            allowed_angles=s4["lsd_allowed_angles"],
            angle_tol=s4["lsd_angle_tolerance"],
        )

    use_hough = (method == "hough") or (
        method == "lsd_hough" and len(lines) < s4["lsd_min_lines"]
    )
    if use_hough:
        hough_lines = _detect_lines_hough(
            gray,
            canny_low=s4["canny_low"],
            canny_high=s4["canny_high"],
            threshold=s4["hough_threshold"],
            min_line_length=s4["hough_min_line_length"],
            max_line_gap=s4["hough_max_line_gap"],
            allowed_angles=s4["lsd_allowed_angles"],
            angle_tol=s4["lsd_angle_tolerance"],
        )
        if method == "hough":
            lines = hough_lines
        else:
            lines = lines + hough_lines   # merge both sets

    return lines


def _angle_ok(x1: float, y1: float, x2: float, y2: float,
               allowed: list[float], tol: float) -> bool:
    """Return True if the line angle is within tol of any allowed angle."""
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
    return any(abs(angle - a) < tol or abs(angle - a - 180) < tol for a in allowed)


def _detect_lines_lsd(
    gray: np.ndarray,
    min_length: float,
    allowed_angles: list[float],
    angle_tol: float,
) -> list[tuple[int, int, int, int]]:
    """LSD line detection with length and angle filtering."""
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        result = lsd.detect(gray)
        if result is None or result[0] is None:
            return []
        raw_lines = result[0]
    except Exception:
        return []

    out = []
    for ln in raw_lines[:, 0, :]:
        x1, y1, x2, y2 = ln
        length = np.hypot(x2 - x1, y2 - y1)
        if length >= min_length and _angle_ok(x1, y1, x2, y2, allowed_angles, angle_tol):
            out.append((int(x1), int(y1), int(x2), int(y2)))
    return out


def _detect_lines_hough(
    gray: np.ndarray,
    canny_low: int,
    canny_high: int,
    threshold: int,
    min_line_length: float,
    max_line_gap: float,
    allowed_angles: list[float],
    angle_tol: float,
) -> list[tuple[int, int, int, int]]:
    """HoughLinesP line detection with angle filtering."""
    edges = cv2.Canny(gray, canny_low, canny_high)
    raw = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    if raw is None:
        return []
    out = []
    for ln in raw[:, 0, :]:
        x1, y1, x2, y2 = ln
        if _angle_ok(x1, y1, x2, y2, allowed_angles, angle_tol):
            out.append((int(x1), int(y1), int(x2), int(y2)))
    return out


def _draw_protection_mask(
    lines: list[tuple[int, int, int, int]],
    shape: tuple[int, int],
    thickness: int,
    dilate_kernel: int,
    dilate_iterations: int,
) -> np.ndarray:
    """Draw lines on blank mask and dilate to form protection zone."""
    mask = np.zeros(shape, dtype=np.uint8)
    for x1, y1, x2, y2 in lines:
        cv2.line(mask, (x1, y1), (x2, y2), 255, thickness)
    if dilate_kernel > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_kernel, dilate_kernel)
        )
        mask = cv2.dilate(mask, k, iterations=dilate_iterations)
    return mask


def merge_protection_masks(masks: list[np.ndarray]) -> np.ndarray:
    """OR-merge a list of binary protection masks (temporal union)."""
    if not masks:
        raise ValueError("No masks to merge")
    result = masks[0].copy()
    for m in masks[1:]:
        result = cv2.bitwise_or(result, m)
    return result


def save_protect_debug(
    frame: np.ndarray,
    lines: list[tuple],
    protect_mask: np.ndarray,
    output_path: str,
    downsample: int = 1,
) -> None:
    """Save 3-panel debug: orig | line overlay | protection mask overlay."""
    lines_vis = draw_lines_overlay(frame, lines, color=(0, 255, 0), thickness=2)
    mask_vis = red_mask_overlay(frame, protect_mask, alpha=0.45)
    panel = make_panel(
        [frame, lines_vis, mask_vis],
        ["Original", "Detected lines", "Protection mask"],
        target_height=400,
    )
    save_debug(panel, output_path, downsample=downsample)
