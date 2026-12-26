"""Shared image preprocessing for training and inference.

The contract is intentionally small and CPU/PIL based so the training dataset and
standalone inference package can use the same foreground, crop, and premultiply
semantics without importing the model pipeline.
"""
from typing import Callable, Dict, Optional

import numpy as np
from PIL import Image


IMAGE_PREPROCESS_VERSION = "foreground_square_v1"
DEFAULT_IMAGE_PREPROCESS_CONFIG = {
    "version": IMAGE_PREPROCESS_VERSION,
    "max_input_size": 1024,
    "alpha_threshold": 0.8,
    "require_informative_alpha": False,
}


def normalize_image_preprocess_config(config: Optional[Dict] = None) -> Dict:
    """Return a validated copy of the image preprocessing configuration."""
    cfg = dict(DEFAULT_IMAGE_PREPROCESS_CONFIG)
    if config:
        cfg.update(config)
    if cfg.get("version") != IMAGE_PREPROCESS_VERSION:
        raise ValueError(
            f"unsupported image preprocessing version: {cfg.get('version')!r}; "
            f"expected {IMAGE_PREPROCESS_VERSION!r}"
        )
    max_input_size = int(cfg["max_input_size"])
    if max_input_size <= 0:
        raise ValueError("image preprocessing max_input_size must be positive")
    alpha_threshold = float(cfg["alpha_threshold"])
    if not 0.0 <= alpha_threshold <= 1.0:
        raise ValueError("image preprocessing alpha_threshold must be in [0, 1]")
    cfg["max_input_size"] = max_input_size
    cfg["alpha_threshold"] = alpha_threshold
    cfg["require_informative_alpha"] = bool(cfg["require_informative_alpha"])
    return cfg


def _resize_long_side(image: Image.Image, max_input_size: int) -> Image.Image:
    max_size = max(image.size)
    if max_size <= max_input_size:
        return image
    scale = max_input_size / max_size
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _as_rgba(output) -> Image.Image:
    if isinstance(output, Image.Image):
        return output.convert("RGBA")
    array = np.asarray(output)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("background remover must return an RGB/RGBA image")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.shape[2] == 3:
        alpha = np.full(array.shape[:2] + (1,), 255, dtype=np.uint8)
        array = np.concatenate([array, alpha], axis=2)
    return Image.fromarray(array)


def prepare_condition_image(
    input_image: Image.Image,
    *,
    crop_scale: float = 1.0,
    background_remover: Optional[Callable[[Image.Image], Image.Image]] = None,
    max_input_size: int = 1024,
    alpha_threshold: float = 0.8,
    require_informative_alpha: bool = False,
) -> Image.Image:
    """Convert an input image to the shared square RGB condition image.

    Contract:
      1. resize the long side to ``max_input_size``;
      2. use informative alpha directly, otherwise call ``background_remover``;
         optionally require alpha for training renders so RGB inputs cannot
         silently bypass the inference background-removal stage;
      3. threshold foreground alpha at ``alpha_threshold``;
      4. crop a centered square around the foreground with ``crop_scale``;
      5. premultiply RGB by alpha, using black outside the foreground.

    An empty inference mask falls back to the whole resized image so
    preprocessing remains deterministic. Training renders configured to require
    alpha fail closed when that alpha contains no foreground.
    """
    if not isinstance(input_image, Image.Image):
        raise TypeError(f"input_image must be PIL.Image.Image, got {type(input_image)!r}")
    if crop_scale < 1.0:
        raise ValueError("crop_scale must be >= 1.0")
    if max_input_size <= 0:
        raise ValueError("max_input_size must be positive")
    if not 0.0 <= alpha_threshold <= 1.0:
        raise ValueError("alpha_threshold must be in [0, 1]")

    image = _resize_long_side(input_image.copy(), int(max_input_size))
    has_informative_alpha = False
    if "A" in image.getbands():
        alpha = np.asarray(image.getchannel("A"))
        has_informative_alpha = not np.all(alpha == 255)

    if has_informative_alpha:
        output = image.convert("RGBA")
    elif require_informative_alpha:
        raise ValueError("training image has no informative alpha; provide a transparent render")
    elif background_remover is not None:
        output = _as_rgba(background_remover(image.convert("RGB")))
    else:
        output = image.convert("RGBA")

    output_np = np.asarray(output)
    alpha = output_np[:, :, 3]
    threshold = int(round(alpha_threshold * 255.0))
    foreground = np.argwhere(alpha > threshold)
    if foreground.size == 0:
        if require_informative_alpha:
            raise ValueError("training image alpha contains no foreground above the configured threshold")
        # Full-image fallback keeps inference total and deterministic.
        foreground = np.array(
            [[0, 0], [alpha.shape[0] - 1, alpha.shape[1] - 1]], dtype=np.int64
        )

    y_min, x_min = foreground.min(axis=0)
    y_max, x_max = foreground.max(axis=0)
    cx = (float(x_min) + float(x_max)) / 2.0
    cy = (float(y_min) + float(y_max)) / 2.0
    size = max(int(x_max - x_min), int(y_max - y_min))
    size = max(1, int(size * float(crop_scale)))
    left = int(cx - size // 2)
    top = int(cy - size // 2)
    output = output.crop((left, top, left + size, top + size))

    cropped = np.asarray(output).astype(np.float32) / 255.0
    cropped = cropped[:, :, :3] * cropped[:, :, 3:4]
    return Image.fromarray(np.clip(cropped * 255.0, 0, 255).astype(np.uint8))
