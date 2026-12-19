"""Synthetic shape images + augmentation.

Four classes (circle, square, triangle, cross) drawn as filled binary
masks on a 16x16 canvas at random positions/scales with pixel noise.
Position/scale jitter is the point: a raw-pixel linear model must
memorise every location, while convolution + pooling is (approximately)
translation invariant, so the comparison in train.py is meaningful.
These are synthetic shapes, not photographs -- see README.
"""
from __future__ import annotations

import numpy as np

CLASSES = ["circle", "square", "triangle", "cross"]
IMAGE_SIZE = 16


def _draw_shape(rng: np.random.Generator, label: int) -> np.ndarray:
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=float)
    cy, cx = rng.uniform(5, 11, size=2)          # centre (jittered)
    r = rng.uniform(3.0, 4.6)                    # radius / half-size
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    dy, dx = yy - cy, xx - cx
    if label == 0:      # circle
        mask = dx**2 + dy**2 <= r**2
    elif label == 1:    # square
        mask = (np.abs(dx) <= r * 0.85) & (np.abs(dy) <= r * 0.85)
    elif label == 2:    # triangle (apex up)
        mask = (dy <= r * 0.8) & (dy >= -r) & (np.abs(dx) <= (dy + r) * 0.55)
    else:               # cross / plus
        w = r * 0.38
        mask = ((np.abs(dx) <= w) & (np.abs(dy) <= r)) | (
            (np.abs(dy) <= w) & (np.abs(dx) <= r)
        )
    img[mask] = 1.0
    img += rng.normal(0.0, 0.12, size=img.shape)     # sensor noise
    flip = rng.random(img.shape) < 0.01              # salt-and-pepper
    img[flip] = 1.0 - img[flip]
    return np.clip(img, 0.0, 1.0)


def generate_dataset(
    n_per_class: int = 400, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return X (N, 1, 16, 16) float32-ish and y (N,) int labels."""
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for label in range(len(CLASSES)):
        for _ in range(n_per_class):
            images.append(_draw_shape(rng, label))
            labels.append(label)
    X = np.array(images)[:, None, :, :]
    y = np.array(labels)
    order = rng.permutation(len(y))
    return X[order], y[order]


def augment(
    X: np.ndarray, y: np.ndarray, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """One augmented copy per image: random shift (+-2 px) and/or h-flip.

    Shifts use zero padding (np.roll would wrap the shape around the
    border, teaching the model nonsense).  Labels are unchanged: shape
    identity is invariant to these transforms.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros_like(X)
    for i in range(len(X)):
        img = X[i, 0]
        if rng.random() < 0.5:
            img = img[:, ::-1]
        dy, dx = rng.integers(-2, 3, size=2)
        shifted = np.zeros_like(img)
        src_y = slice(max(0, -dy), img.shape[0] - max(0, dy))
        dst_y = slice(max(0, dy), img.shape[0] - max(0, -dy))
        src_x = slice(max(0, -dx), img.shape[1] - max(0, dx))
        dst_x = slice(max(0, dx), img.shape[1] - max(0, -dx))
        shifted[dst_y, dst_x] = img[src_y, src_x]
        out[i, 0] = shifted
    return out, y.copy()


def train_test_split(
    X: np.ndarray, y: np.ndarray, test_fraction: float = 0.25, seed: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    n_test = int(len(y) * test_fraction)
    test_idx, train_idx = order[:n_test], order[n_test:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]
