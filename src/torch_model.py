"""OPTIONAL PyTorch version -- NOT run in this environment.

PyTorch is not installed here, so this file is guarded by try/except
and importing it is always safe.  It shows how the same architecture
would be written for end-to-end training (conv filters learned by
backprop) on a real dataset such as CIFAR-10, which realistically
needs torch + a GPU for full-scale training.  No results in this
repository come from this file.
"""
from __future__ import annotations

try:
    import torch
    from torch import nn

    HAS_TORCH = True
except ImportError:  # pragma: no cover - torch absent in this env
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


if HAS_TORCH:

    class ShapeCNN(nn.Module):
        """Trainable CNN: conv blocks -> global pool -> linear head."""

        def __init__(self, n_classes: int = 4) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Linear(64, n_classes)

        def forward(self, x):  # type: ignore[no-untyped-def]
            return self.classifier(self.features(x).flatten(1))

else:

    class ShapeCNN:  # type: ignore[no-redef]
        """Placeholder raised only if instantiated without torch."""

        def __init__(self, *args, **kwargs) -> None:
            raise ImportError(
                "PyTorch is not installed; this optional model was not run. "
                "Install torch (ideally with GPU) to train it end-to-end."
            )
