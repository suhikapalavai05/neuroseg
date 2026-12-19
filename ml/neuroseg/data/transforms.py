"""Augmentation pipelines (Albumentations) and the shared preprocessing contract.

``preprocess`` is deliberately numpy-only: the backend re-implements exactly these four lines
for ONNX inference, and ``tests/test_transforms.py`` pins the numbers so the two can't drift.
"""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np

from neuroseg.config import AugConfig

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_rgb_uint8: np.ndarray) -> np.ndarray:
    """uint8 RGB (H, W, 3) -> float32 CHW, ImageNet-normalised."""
    x = image_rgb_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def build_train_transforms(img_size: int, aug: AugConfig) -> A.Compose:
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=aug.hflip_p),
            A.Affine(
                rotate=(-aug.rotate_limit, aug.rotate_limit),
                scale=(1 - aug.scale_limit, 1 + aug.scale_limit),
                translate_percent=(-0.05, 0.05),
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT,
                p=aug.affine_p,
            ),
            A.ElasticTransform(alpha=30, sigma=6, border_mode=cv2.BORDER_CONSTANT, p=aug.elastic_p),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=aug.brightness_contrast_p
            ),
        ]
    )


def build_eval_transforms(img_size: int) -> A.Compose:
    return A.Compose([A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR)])
