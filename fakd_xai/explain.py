"""LIME explanations: which image regions pushed the student towards its answer?

python -m fakd_xai.explain --run runs/distill_finetuned --per-class 2
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from lime import lime_image
from PIL import Image
from skimage.segmentation import mark_boundaries

from .data import build_transform, load_rgb, make_splits
from .evaluate import load_student

GREEN, RED = np.array([0, 1, 0]), np.array([1, 0, 0])


def make_predictor(student, size, device):
    """A function LIME can call: uint8 images in, class probabilities out."""
    transform = build_transform(size)

    @torch.no_grad()
    def predict(images):
        batch = torch.stack([transform(Image.fromarray(np.uint8(i))) for i in images])
        return student(batch.to(device))[1].softmax(1).cpu().numpy()

    return predict


def explain_image(image, predict, samples=1000, regions=3, seed=42):
    """Return the predicted class and masks of the regions for and against it."""
    label = int(predict(image[None])[0].argmax())
    explanation = lime_image.LimeImageExplainer(random_state=seed).explain_instance(
        image, predict, top_labels=None, labels=(label,), hide_color=0,
        num_samples=samples, num_features=10, batch_size=16,
        random_seed=seed,
    )
    weights = sorted(explanation.local_exp[label], key=lambda w: -abs(w[1]))
    top = lambda keep: [s for s, w in weights if keep(w)][:regions]
    support = np.isin(explanation.segments, top(lambda w: w > 0))
    against = np.isin(explanation.segments, top(lambda w: w < 0))
    return label, support, against


def draw(image, support, against, title, path):
    base = image / 255.0
    overlay = base.copy()
    overlay[support] = 0.4 * overlay[support] + 0.6 * GREEN
    overlay[against] = 0.4 * overlay[against] + 0.6 * RED
    panels = [(base, title),
              (mark_boundaries(base, support.astype(int), color=GREEN, mode="thick"), "Supports the answer"),
              (mark_boundaries(base, against.astype(int), color=RED, mode="thick"), "Speaks against it"),
              (overlay, "Both")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    for ax, (panel, name) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(name, fontsize=11)
        ax.axis("off")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--samples", type=int, default=1000)
    a = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, classes, cfg = load_student(a.run, device)
    test = make_splits(a.data_dir or cfg.data_dir, cfg.val_fraction, cfg.seed)[2]
    predict = make_predictor(student, cfg.image_size, device)
    out = Path(a.run) / "lime"
    out.mkdir(exist_ok=True)
    for name in classes:
        rows = test[test["label"] == name].sample(a.per_class, random_state=cfg.seed)
        for i, path in enumerate(rows["path"]):
            image = np.array(load_rgb(path).resize((cfg.image_size, cfg.image_size)))
            label, support, against = explain_image(image, predict, a.samples)
            draw(image, support, against, f"True: {name} | Model: {classes[label]}", out / f"{name}_{i}.png")
            print(f"{name}_{i}.png  model says {classes[label]}")


if __name__ == "__main__":
    main()
