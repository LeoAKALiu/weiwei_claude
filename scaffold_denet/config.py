"""Configuration loader for scaffold_denet pipeline."""

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(yaml_path: str, overrides: dict[str, Any] | None = None) -> dict:
    """Load YAML config and apply any CLI overrides."""
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    if overrides:
        _deep_update(cfg, overrides)

    validate_config(cfg)
    return cfg


def _deep_update(base: dict, updates: dict) -> None:
    """Recursively merge updates into base dict."""
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        elif v is not None:
            base[k] = v


def validate_config(cfg: dict) -> None:
    """Check required fields and types."""
    mode = cfg["processing"]["mode"]
    if mode not in ("image", "video"):
        raise ValueError(f"processing.mode must be 'image' or 'video', got {mode!r}")

    if mode == "video":
        video_path = cfg["io"].get("input_video", "")
        if not video_path:
            raise ValueError("io.input_video must be set for video mode")

    matting_method = cfg["stage3_matting"]["method"]
    if matting_method not in ("knn", "cf"):
        raise ValueError(f"stage3_matting.method must be 'knn' or 'cf', got {matting_method!r}")

    inpaint_method = cfg["stage6_inpaint"]["method"]
    if inpaint_method not in ("lama", "cv2", "none"):
        raise ValueError(f"stage6_inpaint.method must be 'lama', 'cv2', or 'none', got {inpaint_method!r}")


def setup_output_dirs(cfg: dict) -> None:
    """Create all output directories referenced in config."""
    debug_dir = cfg["io"]["debug_dir"]
    dirs = [
        cfg["io"]["frames_in_dir"],
        cfg["io"]["frames_out_dir"],
        cfg["io"]["video_out_dir"],
        os.path.join(debug_dir, "registration"),
        os.path.join(debug_dir, "green_conf"),
        os.path.join(debug_dir, "protect_mask"),
        os.path.join(debug_dir, "fusion_weights"),
        os.path.join(debug_dir, "compare"),
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def get_device(cfg: dict) -> str:
    """Return 'cuda' if GPU requested and available, else 'cpu'."""
    if cfg["processing"].get("gpu", True):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
    return "cpu"
