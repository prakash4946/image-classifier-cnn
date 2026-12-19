# Image Classifier — CNN Forward Pass from Scratch

A convolutional neural network forward pass implemented in numpy —
im2col convolution, ReLU, max-pooling, softmax head — classifying
synthetic shape images, compared against a no-convolution baseline.

## Problem

Classify images whose subject can appear at different positions and
scales. Raw-pixel models must memorise every location; convolution
plus pooling builds in (approximate) translation invariance. This
project implements those mechanics by hand and measures their value.

## Approach

- **Data (synthetic, honestly labelled):** 1,600 greyscale 16×16
  images of four shapes (circle, square, triangle, cross) at random
  positions/scales with Gaussian and salt-and-pepper noise.
  Training data is augmented with random shifts (±2 px, zero-padded)
  and horizontal flips, doubling it to 2,400 images.
- **Model:** Conv(8 filters, 3×3, pad 1) → ReLU → MaxPool(2×2) →
  MaxPool(2×2) → flatten (128 features) → softmax head.
- **What is trained, honestly:** the conv filters are fixed
  (4 hand-designed edge detectors + 4 seeded random filters) and only
  the softmax head is trained, by full-batch gradient descent.
  Learning conv filters by backprop is what a framework is for:
  `src/torch_model.py` contains an equivalent trainable PyTorch model
  guarded by try/except. **It was not run here** (PyTorch is not
  installed in this environment), and no result comes from it.
- **Baseline:** multinomial logistic regression on raw pixels,
  trained identically on the same augmented data.

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests
```

## Results (actual run, seed 42 — see `results.json`)

| Model | Test accuracy (400 images) |
|---|---|
| CNN features + softmax head | **0.800** |
| CNN head, no augmentation | 0.823 |
| Raw-pixel logistic regression (no conv) | 0.425 |

Convolution features nearly double the raw-pixel baseline (0.800 vs
0.425; chance is 0.25), which is the translation-invariance effect
the project set out to show. Per-class accuracy ranged from 0.74
(square) to 0.90 (triangle).

One honest negative result: augmentation did **not** help here
(0.800 with vs 0.823 without). With fixed filters and only 400 test
images, that gap is within noise, and shifted shapes are clipped at
the canvas edge — a reminder that augmentation is not automatically
beneficial and should be validated, not assumed.

## Limitations

- Synthetic binary shapes are far easier than photographs; nothing
  here transfers quantitatively to CIFAR-10/ImageNet-style tasks.
- Fixed conv filters cap accuracy well below a trained CNN; the
  head-only training is a deliberate scope choice for a numpy demo.
- Full-scale training (learned filters, real dataset, many epochs)
  needs PyTorch and realistically a GPU — see `src/torch_model.py`.
