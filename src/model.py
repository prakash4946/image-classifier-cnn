"""CNN forward pass from scratch in numpy + trained softmax head.

Architecture:  Conv(8 filters, 3x3, pad 1) -> ReLU -> MaxPool(2x2)
               -> flatten -> Linear -> Softmax

Honesty note (also in README): the convolutional filters are fixed
edge/shape detectors (hand-designed orientations + seeded random
filters); only the softmax classification head is trained, by full-batch
gradient descent on cross-entropy.  Training conv filters by backprop
is exactly what a framework (PyTorch, see src/torch_model.py) is for;
this project demonstrates the forward mechanics -- im2col convolution,
pooling, translation invariance -- and measures their value against a
no-convolution raw-pixel baseline trained the same way.
"""
from __future__ import annotations

import numpy as np


def im2col(X: np.ndarray, kernel_h: int, kernel_w: int, pad: int = 1) -> np.ndarray:
    """Extract sliding patches: (N,C,H,W) -> (N, H*W, C*kh*kw)."""
    n, c, h, w = X.shape
    Xp = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((n, h, w, c, kernel_h, kernel_w))
    for i in range(kernel_h):
        for j in range(kernel_w):
            cols[:, :, :, :, i, j] = Xp[:, :, i : i + h, j : j + w].transpose(0, 2, 3, 1)
    return cols.reshape(n, h * w, c * kernel_h * kernel_w)


def conv2d(X: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """2-D cross-correlation (as in deep-learning frameworks), stride 1."""
    n, c, h, w = X.shape
    n_filters, _, kh, kw = weights.shape
    cols = im2col(X, kh, kw, pad=kh // 2)                 # (N, H*W, C*kh*kw)
    out = cols @ weights.reshape(n_filters, -1).T + bias  # (N, H*W, F)
    return out.transpose(0, 2, 1).reshape(n, n_filters, h, w)


def relu(X: np.ndarray) -> np.ndarray:
    return np.maximum(X, 0.0)


def maxpool2x2(X: np.ndarray) -> np.ndarray:
    n, c, h, w = X.shape
    return X.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def default_filters(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """8 filters: 4 oriented edge detectors + 4 seeded random filters."""
    edge = np.array(
        [
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],      # vertical edges
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],      # horizontal edges
            [[-2, -1, 0], [-1, 0, 1], [0, 1, 2]],      # diagonal /
            [[0, 1, 2], [-1, 0, 1], [-2, -1, 0]],      # diagonal \
        ],
        dtype=float,
    ) / 4.0
    rng = np.random.default_rng(seed)
    random_filters = rng.normal(0, 0.6, size=(4, 3, 3))
    weights = np.concatenate([edge, random_filters])[:, None, :, :]
    return weights, np.zeros(len(weights))


class ShapeCNN:
    """Fixed conv feature extractor + trainable softmax head."""

    def __init__(self, n_classes: int = 4, seed: int = 0) -> None:
        self.conv_w, self.conv_b = default_filters(seed)
        self.n_classes = n_classes
        self.head_w: np.ndarray | None = None
        self.head_b: np.ndarray | None = None
        self.loss_history: list[float] = []

    def features(self, X: np.ndarray) -> np.ndarray:
        pooled = maxpool2x2(relu(conv2d(X, self.conv_w, self.conv_b)))
        # Second pooling stage: 16x16 -> 8x8 -> 4x4 per filter.
        pooled = maxpool2x2(pooled)
        return pooled.reshape(len(X), -1)

    def fit_head(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 300,
        lr: float = 0.5,
        l2: float = 1e-4,
    ) -> "ShapeCNN":
        feats = self.features(X)
        self.head_w, self.head_b, self.loss_history = train_softmax_head(
            feats, y, self.n_classes, epochs=epochs, lr=lr, l2=l2
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.features(X) @ self.head_w + self.head_b  # type: ignore[operator]
        return logits.argmax(axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == y).mean())


def train_softmax_head(
    feats: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    epochs: int = 300,
    lr: float = 0.5,
    l2: float = 1e-4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Multinomial logistic regression by full-batch gradient descent.

    Features are standardised using training statistics baked into the
    returned weights' input scaling via a fixed normalisation of feats
    (callers pass raw features; we standardise inside and fold the
    scaling back into W so prediction needs no extra state).
    """
    rng = np.random.default_rng(seed)
    mean, std = feats.mean(axis=0), feats.std(axis=0) + 1e-8
    Z = (feats - mean) / std
    W = rng.normal(0, 0.01, size=(feats.shape[1], n_classes))
    b = np.zeros(n_classes)
    one_hot = np.eye(n_classes)[y]
    losses = []
    for _ in range(epochs):
        probs = softmax(Z @ W + b)
        losses.append(float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean()))
        grad = (probs - one_hot) / len(y)
        W -= lr * (Z.T @ grad + l2 * W)
        b -= lr * grad.sum(axis=0)
    # Fold standardisation into the weights: logits = X @ W' + b'.
    W_raw = W / std[:, None]
    b_raw = b - (mean / std) @ W
    return W_raw, b_raw, losses


class RawPixelBaseline:
    """No-convolution baseline: logistic regression on flattened pixels."""

    def __init__(self, n_classes: int = 4) -> None:
        self.n_classes = n_classes
        self.w: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 300) -> "RawPixelBaseline":
        self.w, self.b, _ = train_softmax_head(
            X.reshape(len(X), -1), y, self.n_classes, epochs=epochs, lr=0.5
        )
        return self

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        logits = X.reshape(len(X), -1) @ self.w + self.b  # type: ignore[operator]
        return float((logits.argmax(axis=1) == y).mean())
