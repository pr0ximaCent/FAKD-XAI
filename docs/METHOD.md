# Method in detail

## Shapes for a 224 x 224 image

| Step | Layer | Shape |
|---|---|---|
| Teacher features | ResNet-50 `layer3` | 1024 x 14 x 14 |
| Student features | MobileNetV3-Large `features.16` | 960 x 7 x 7 |
| Student features, resized | bilinear | 960 x 14 x 14 |
| Student features, aligned | 1 x 1 convolution | 1024 x 14 x 14 |
| Both answers | final linear layer | 4 |

The features are recorded with a forward hook, so neither network has to be rewritten (`FeatureExtractor` in `models.py`).

## Loss

With student logits $z_s$, teacher logits $z_t$, temperature $T$, and feature maps $F_s$, $F_t$:

$$L_{\text{label}} = \text{CE}(z_s, y)$$

$$L_{\text{teacher answer}} = T^2 \cdot \text{KL}\left(\text{softmax}(z_t/T)\ \Vert\ \text{softmax}(z_s/T)\right)$$

$$L_{\text{features}} = \text{MSE}\left(\text{align}(F_s),\ F_t\right)$$

$$L = (1-\alpha)L_{\text{label}} + \alpha L_{\text{teacher answer}} + \beta L_{\text{features}}$$

**Why $T^2$:** dividing by $T$ shrinks the gradients by about $T^2$. Multiplying brings them back to the size of the label loss.

## Why the loss levels off near 0.39 in the original run

The training accuracy goes above 99.7%, but the loss stays near 0.39. In the original run, the teacher's 4-class output layer was new and untrained, so its answers were close to random. The student cannot match those answers and the true labels at the same time, and part of the loss remains. With `--teacher finetuned`, both goals point in the same direction.

## Image preparation

1. Open as RGB. Transparent areas become white.
2. Resize to 224 x 224.
3. Training only: random horizontal flip and rotation up to 15 degrees.
4. Scale each channel to the range -1 to 1.

## LIME

1. Split the scan into regions of similar pixels.
2. Hide random combinations of regions, 1,000 times, and record how the answer changes.
3. Fit a simple linear model to these records. Its weights say how much each region matters.
4. Draw the 3 strongest regions for the answer (green) and the 3 strongest against it (red).

LIME depends on random sampling and on how the regions are cut. The seed is fixed here, so a picture can be repeated.

## What differs from the original notebook

| Topic | Original notebook | This repo |
|---|---|---|
| Teacher | ImageNet weights, untrained output layer | Fine-tuned first by default. `--teacher imagenet` gives the original behaviour. |
| Baseline without teacher | No code | `--mode baseline` |
| Repeated images | Not checked | Counted by the download script |
| Dataset version | Whatever Kaggle served at the time (version 1) | Version 1 by default |
| Layout | One notebook | Package, tests, command line |

The student, aligner, loss, split, seed and training settings are the same.
