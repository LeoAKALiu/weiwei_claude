"""Color space helpers for green net detection."""

import cv2
import numpy as np


def bgr_to_hsv(frame: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 to HSV uint8."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def compute_hsv_green_mask(
    frame: np.ndarray,
    hsv_lower: list[int],
    hsv_upper: list[int],
    blur_kernel: int = 5,
) -> np.ndarray:
    """Soft HSV green-net confidence map in [0, 1].

    Rather than a hard threshold we return a soft score proportional to
    how deep inside the green-hue band the pixel sits.
    """
    if blur_kernel > 1:
        blurred = cv2.GaussianBlur(frame, (blur_kernel, blur_kernel), 0)
    else:
        blurred = frame

    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    lo_h, lo_s, lo_v = hsv_lower
    hi_h, hi_s, hi_v = hsv_upper

    # Soft membership: distance from boundaries normalised to [0,1]
    h_score = np.clip((h - lo_h) / max(hi_h - lo_h, 1), 0, 1) * np.clip(
        (hi_h - h) / max(hi_h - lo_h, 1), 0, 1
    )
    h_score = np.sqrt(4.0 * h_score)  # peak 1.0 at midpoint

    s_score = np.clip((s - lo_s) / max(255 - lo_s, 1), 0, 1)
    v_score = np.clip((v - lo_v) / max(255 - lo_v, 1), 0, 1)

    confidence = (h_score * 0.6 + s_score * 0.25 + v_score * 0.15).astype(np.float32)
    return np.clip(confidence, 0.0, 1.0)


def compute_exg_mask(frame: np.ndarray) -> np.ndarray:
    """Excess Green index: ExG = 2G - R - B, normalised to [0, 1]."""
    f = frame.astype(np.float32)
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    exg = 2.0 * g - r - b          # range roughly [-510, 510]
    exg_min, exg_max = -510.0, 510.0
    normalised = (exg - exg_min) / (exg_max - exg_min)
    return np.clip(normalised, 0.0, 1.0).astype(np.float32)
