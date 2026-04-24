"""Stage 3: Alpha matting via PyMatting."""

import cv2
import numpy as np

from .utils.viz_utils import make_panel, save_debug


def compute_alpha_matte(
    frame: np.ndarray,
    trimap: np.ndarray,
    cfg: dict,
) -> dict:
    """Compute alpha matte and optionally foreground/background estimates.

    Args:
        frame:  BGR uint8 HxWx3.
        trimap: HxW uint8 (0=BG, 128=unknown, 255=FG).
        cfg:    Full pipeline config dict.

    Returns:
        dict with keys:
            alpha:      HxW float32 [0,1]
            foreground: HxWx3 float32 [0,1] or None
            background: HxWx3 float32 [0,1] or None
    """
    s3 = cfg["stage3_matting"]

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    trimap_norm = _normalise_trimap(trimap)

    H, W = image_rgb.shape[:2]
    max_size = s3.get("matting_max_size", 0)  # 0 = no downsampling
    if max_size > 0 and max(H, W) > max_size:
        scale = max_size / max(H, W)
        sH, sW = max(1, int(H * scale)), max(1, int(W * scale))
        image_small   = cv2.resize(image_rgb,  (sW, sH), interpolation=cv2.INTER_AREA)
        trimap_small  = cv2.resize(trimap_norm, (sW, sH), interpolation=cv2.INTER_NEAREST)
        alpha_small   = _run_pymatting(image_small, trimap_small, method=s3["method"])
        alpha = cv2.resize(alpha_small, (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        alpha = _run_pymatting(image_rgb, trimap_norm, method=s3["method"])
    alpha = np.clip(alpha, s3["alpha_clip_low"], s3["alpha_clip_high"]).astype(np.float32)

    foreground, background = None, None
    if s3.get("foreground_estimate", True):
        try:
            foreground, background = _estimate_foreground(image_rgb, alpha)
        except Exception:
            pass  # foreground estimation can fail on degenerate alpha maps

    return {"alpha": alpha, "foreground": foreground, "background": background}


def _normalise_trimap(trimap: np.ndarray) -> np.ndarray:
    """Convert uint8 trimap (0/128/255) to float32 (0.0/0.5/1.0)."""
    out = np.zeros_like(trimap, dtype=np.float32)
    out[trimap == 128] = 0.5
    out[trimap == 255] = 1.0
    return out


def _run_pymatting(
    image_rgb: np.ndarray,
    trimap_norm: np.ndarray,
    method: str = "knn",
) -> np.ndarray:
    """Run PyMatting alpha estimation.

    method: "knn" (faster) | "cf" (closed-form, slower but more accurate)
    """
    try:
        import pymatting
    except ImportError as e:
        raise ImportError("pymatting is required: pip install pymatting") from e

    if method == "knn":
        alpha = pymatting.estimate_alpha_knn(image_rgb, trimap_norm)
    elif method == "cf":
        alpha = pymatting.estimate_alpha_cf(image_rgb, trimap_norm)
    else:
        raise ValueError(f"Unknown matting method: {method!r}")

    return alpha.astype(np.float32)


def _estimate_foreground(
    image_rgb: np.ndarray,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate foreground and background colors using PyMatting."""
    import pymatting
    foreground, background = pymatting.estimate_foreground_ml(image_rgb, alpha)
    return foreground.astype(np.float32), background.astype(np.float32)


def warp_alpha(
    alpha: np.ndarray,
    H_inv: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Approximate a neighbor's alpha by warping the reference alpha.

    Args:
        alpha: Reference frame alpha HxW float32.
        H_inv: Inverse of the homography that maps neighbor → ref.
        shape: (height, width) of the neighbor frame.

    Returns:
        HxW float32 warped alpha for the neighbor frame.
    """
    h, w = shape
    warped = cv2.warpPerspective(alpha, H_inv, (w, h), flags=cv2.INTER_LINEAR)
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def save_matting_debug(
    frame: np.ndarray,
    trimap: np.ndarray,
    alpha: np.ndarray,
    foreground: np.ndarray | None,
    output_path: str,
    downsample: int = 1,
) -> None:
    """Save 4-panel debug: orig | trimap | alpha | foreground."""
    trimap_vis = np.zeros((*trimap.shape, 3), dtype=np.uint8)
    trimap_vis[trimap == 128] = (128, 128, 128)
    trimap_vis[trimap == 255] = (255, 255, 255)

    alpha_vis = (alpha * 255).clip(0, 255).astype(np.uint8)

    fg_vis = frame  # fallback
    if foreground is not None:
        fg_bgr = cv2.cvtColor(
            (foreground * 255).clip(0, 255).astype(np.uint8),
            cv2.COLOR_RGB2BGR,
        )
        fg_vis = fg_bgr

    panel = make_panel(
        [frame, trimap_vis, alpha_vis, fg_vis],
        ["Original", "Trimap", "Alpha matte", "Foreground (decontam.)"],
        target_height=360,
    )
    save_debug(panel, output_path, downsample=downsample)
