"""Decode untrusted uploads into clean pixel arrays and encode result layers.

Uploads are decoded straight to a numpy array: EXIF/XMP/ICC/text chunks and any other
metadata never leave this module, and the original bytes are never written anywhere.
"""

from __future__ import annotations

import base64
import io
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ALLOWED_FORMATS = {"PNG", "JPEG", "TIFF", "BMP", "WEBP"}
_MAGIC = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"II*\x00",
    b"MM\x00*",
    b"BM",
    b"RIFF",
)


class ImageError(ValueError):
    """Raised for uploads that are not acceptable images. ``status`` maps to HTTP."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


def decode_upload(data: bytes, max_side: int = 2048, min_side: int = 32) -> np.ndarray:
    """Bytes → (H, W, 3) uint8 RGB. Applies EXIF orientation, then drops all metadata."""
    if not data:
        raise ImageError("empty file", 400)
    if not data.startswith(_MAGIC):
        raise ImageError("unsupported file type: upload a PNG, JPEG, TIFF, BMP or WebP slice", 415)
    Image.MAX_IMAGE_PIXELS = max_side * max_side
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            if img.format not in ALLOWED_FORMATS:
                raise ImageError(f"unsupported image format {img.format}", 415)
            w, h = img.size
            if max(w, h) > max_side or min(w, h) < min_side:
                raise ImageError(f"image must be between {min_side} and {max_side} px per side")
            arr = _to_rgb_array(ImageOps.exif_transpose(img) or img)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise ImageError("image is too large", 413) from e
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise ImageError("could not decode image", 422) from e
    return np.ascontiguousarray(arr)


def _to_rgb_array(img: Image.Image) -> np.ndarray:
    if getattr(img, "n_frames", 1) > 1:
        img.seek(0)  # multi-page TIFF: first page only
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5])
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        return np.repeat(a.astype(np.uint8)[..., None], 3, axis=2)
    if img.mode in ("RGBA", "LA", "P", "PA"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(bg, img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def preprocess(image: np.ndarray, size: int) -> np.ndarray:
    """(H, W, 3) uint8 → (3, size, size) float32, identical to ``neuroseg.inference.prepare``."""
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def to_native(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a (s, s) float map back to the image's (H, W)."""
    h, w = shape
    if arr.shape == (h, w):
        return arr.astype(np.float32)
    return cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def encode_png(arr: np.ndarray) -> bytes:
    """uint8 (H, W) or (H, W, 3 RGB) → PNG bytes with no metadata."""
    a = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def png_data_url(arr: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(encode_png(arr)).decode("ascii")


def to_u8(x: np.ndarray) -> np.ndarray:
    """[0, 1] float → uint8."""
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)
