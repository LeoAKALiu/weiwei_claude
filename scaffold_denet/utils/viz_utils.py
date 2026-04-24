"""Debug visualisation utilities."""

import cv2
import numpy as np


def _to_bgr(img: np.ndarray) -> np.ndarray:
    """Ensure image is HxWx3 BGR uint8."""
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def make_panel(
    images: list,
    labels: list[str],
    target_height: int = 300,
) -> np.ndarray:
    """Tile images side-by-side with text labels at target_height."""
    rendered = []
    for img, label in zip(images, labels):
        img = _to_bgr(img)
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = target_height / h
        new_w = max(1, int(w * scale))
        resized = cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA)
        # Add label bar
        bar = np.zeros((24, new_w, 3), dtype=np.uint8)
        cv2.putText(bar, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        rendered.append(np.vstack([bar, resized]))

    if not rendered:
        return np.zeros((target_height, 100, 3), dtype=np.uint8)
    # Pad all to same height
    max_h = max(r.shape[0] for r in rendered)
    padded = []
    for r in rendered:
        dh = max_h - r.shape[0]
        if dh:
            r = np.vstack([r, np.zeros((dh, r.shape[1], 3), dtype=np.uint8)])
        padded.append(r)
    return np.hstack(padded)


def apply_heatmap_overlay(
    base_img: np.ndarray,
    heatmap: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend a float [0,1] heatmap over a BGR base image."""
    base = _to_bgr(base_img)
    u8 = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(u8, colormap)
    return cv2.addWeighted(base, 1 - alpha, colored, alpha, 0)


def draw_lines_overlay(
    img: np.ndarray,
    lines: list[tuple],
    color: tuple = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw line segments [(x1,y1,x2,y2), ...] on a copy of img."""
    out = img.copy()
    for x1, y1, x2, y2 in lines:
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
    return out


def red_mask_overlay(
    img: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Overlay a binary mask as a red tint on img."""
    out = img.copy()
    red = np.zeros_like(out)
    red[:, :] = (0, 0, 255)
    mask_bool = mask > 0
    overlay_region = cv2.addWeighted(out, 1 - alpha, red, alpha, 0)
    out[mask_bool] = overlay_region[mask_bool]
    return out


def checkerboard_blend(
    img_a: np.ndarray,
    img_b: np.ndarray,
    tile_size: int = 64,
) -> np.ndarray:
    """Alternate tiles from img_a and img_b for alignment verification."""
    h, w = img_a.shape[:2]
    result = img_a.copy()
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            if ((y // tile_size) + (x // tile_size)) % 2 == 1:
                result[y:y + tile_size, x:x + tile_size] = img_b[
                    y:y + tile_size, x:x + tile_size
                ]
    return result


def make_diff_heatmap(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    """Absolute difference heatmap between two BGR images."""
    diff = cv2.absdiff(img_a, img_b).mean(axis=2).astype(np.float32)
    diff = diff / max(diff.max(), 1e-6)
    return apply_heatmap_overlay(img_a, diff, colormap=cv2.COLORMAP_HOT, alpha=0.7)


def make_final_compare_panel(
    original: np.ndarray,
    green_conf: np.ndarray,
    protect_mask: np.ndarray,
    fused: np.ndarray,
    inpainted: np.ndarray,
    target_height: int = 400,
) -> np.ndarray:
    """5-panel canonical comparison: orig | green_conf | protect | fused | final."""
    green_vis = apply_heatmap_overlay(original, green_conf, alpha=0.6)
    protect_vis = red_mask_overlay(original, protect_mask)
    return make_panel(
        [original, green_vis, protect_vis, fused, inpainted],
        ["Original", "Green conf", "Protection", "Fused", "Inpainted"],
        target_height=target_height,
    )


def save_debug(panel: np.ndarray, path: str, downsample: int = 1) -> None:
    """Save a panel image, optionally downsampled."""
    if downsample > 1:
        h, w = panel.shape[:2]
        panel = cv2.resize(
            panel, (w // downsample, h // downsample), interpolation=cv2.INTER_AREA
        )
    cv2.imwrite(path, panel)
