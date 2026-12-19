from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from neuroseg_api.imaging import ImageError, decode_upload, encode_png, preprocess
from tests.conftest import encode, lesion_image


def test_decode_png_jpeg_tiff_roundtrip() -> None:
    img = lesion_image()
    assert np.array_equal(decode_upload(encode(img, "PNG")), img)
    assert np.array_equal(decode_upload(encode(img, "TIFF")), img)
    jpg = decode_upload(encode(img, "JPEG", quality=95))
    assert jpg.shape == img.shape and np.abs(jpg.astype(int) - img).mean() < 3


def test_grayscale_rgba_and_16bit_become_rgb() -> None:
    gray = Image.fromarray(lesion_image()[..., 1])
    out = decode_upload(encode(np.asarray(gray), "PNG"))
    assert out.shape == (96, 96, 3) and np.array_equal(out[..., 0], out[..., 2])
    rgba = np.dstack([lesion_image(), np.full((96, 96), 255, np.uint8)])
    assert decode_upload(encode(rgba, "PNG")).shape == (96, 96, 3)
    a16 = (np.linspace(0, 65535, 96 * 96).reshape(96, 96)).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(a16).save(buf, format="PNG")
    out16 = decode_upload(buf.getvalue())
    assert out16.dtype == np.uint8 and out16.max() == 255 and out16.min() == 0


def test_metadata_is_dropped() -> None:
    img = Image.fromarray(lesion_image())
    exif = Image.Exif()
    exif[0x010E] = "Patient: Jane Doe"  # ImageDescription
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    assert b"Jane Doe" in buf.getvalue()
    arr = decode_upload(buf.getvalue())
    assert b"Jane Doe" not in encode_png(arr)
    assert isinstance(arr, np.ndarray)  # only pixels leave the decoder


def test_exif_orientation_applied() -> None:
    img = Image.fromarray(np.zeros((40, 80, 3), np.uint8))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    assert decode_upload(buf.getvalue()).shape[:2] == (80, 40)


@pytest.mark.parametrize(
    ("data", "status"),
    [(b"", 400), (b"%PDF-1.7 hello", 415), (b"\x89PNG\r\n\x1a\nnot really", 422)],
)
def test_rejects_bad_files(data: bytes, status: int) -> None:
    with pytest.raises(ImageError) as e:
        decode_upload(data)
    assert e.value.status == status


def test_rejects_wrong_dimensions() -> None:
    with pytest.raises(ImageError):
        decode_upload(encode(np.zeros((16, 16, 3), np.uint8)))
    with pytest.raises(ImageError):
        decode_upload(encode(np.zeros((64, 300, 3), np.uint8)), max_side=256)


def test_preprocess_matches_training_pipeline() -> None:
    x = preprocess(np.full((256, 256, 3), 128, np.uint8), 128)
    assert x.shape == (3, 128, 128) and x.dtype == np.float32
    # Same pinned values as ml/tests (neuroseg.data.transforms.preprocess).
    assert np.allclose(x[:, 0, 0], [0.0741, 0.2052, 0.4265], atol=1e-4)
