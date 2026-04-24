"""I/O utilities: frame extraction, loading, saving, video encoding, windowing."""

import os
import subprocess
from pathlib import Path

import cv2
import numpy as np


def extract_frames(
    video_path: str,
    output_dir: str,
    sample_rate: int = 1,
    ext: str = "png",
) -> list[str]:
    """Extract frames from video using ffmpeg.

    Args:
        video_path: Path to input video.
        output_dir: Directory to write frame images.
        sample_rate: Keep every Nth frame (1 = all frames).
        ext: Output image extension.

    Returns:
        Sorted list of extracted frame paths.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    pattern = os.path.join(output_dir, f"frame_%06d.{ext}")

    if sample_rate <= 1:
        vf_arg = "fps=fps"   # keep all frames at original fps
    else:
        vf_arg = f"select=not(mod(n\\,{sample_rate})),setpts=N/FRAME_RATE/TB"

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", vf_arg,
        "-vsync", "vfr",
        pattern,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg extraction failed:\n{result.stderr}")

    paths = sorted(Path(output_dir).glob(f"frame_*.{ext}"))
    return [str(p) for p in paths]


def load_frame(path: str) -> np.ndarray:
    """Load an image as BGR uint8."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def save_frame(frame: np.ndarray, path: str) -> None:
    """Save a BGR uint8 frame."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, frame)


def get_video_info(video_path: str) -> dict:
    """Return fps and frame count of a video using OpenCV."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "n_frames": n_frames, "width": width, "height": height}


def get_temporal_windows(
    frame_paths: list[str],
    window_size: int = 9,
    stride: int = 1,
) -> list[dict]:
    """Generate centered sliding temporal windows.

    Each window dict contains:
        ref_idx:         index in frame_paths of the reference frame
        ref_path:        path to reference frame
        neighbor_paths:  ordered list of neighbor frame paths
        neighbor_offsets: offsets from ref (e.g. [-4,-3,-2,-1,1,2,3,4])
    """
    n = len(frame_paths)
    half = window_size // 2
    windows = []

    for ref_idx in range(0, n, stride):
        nbr_indices = []
        for offset in range(-half, half + 1):
            if offset == 0:
                continue
            idx = ref_idx + offset
            if 0 <= idx < n:
                nbr_indices.append(idx)

        windows.append({
            "ref_idx": ref_idx,
            "ref_path": frame_paths[ref_idx],
            "neighbor_paths": [frame_paths[i] for i in nbr_indices],
            "neighbor_offsets": [i - ref_idx for i in nbr_indices],
        })
    return windows


def select_reference_frame(frame_paths: list[str]) -> int:
    """Return the index of the sharpest frame (highest Laplacian variance)."""
    best_idx, best_score = 0, -1.0
    for i, path in enumerate(frame_paths):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        score = cv2.Laplacian(img, cv2.CV_64F).var()
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def frames_to_video(
    frame_dir: str,
    output_path: str,
    fps: float,
    pattern: str = "frame_%06d.png",
    codec: str = "libx264",
    crf: int = 18,
) -> None:
    """Encode a directory of frames into a video using ffmpeg."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    input_pattern = os.path.join(frame_dir, pattern)
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", input_pattern,
        "-c:v", codec,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg encoding failed:\n{result.stderr}")
