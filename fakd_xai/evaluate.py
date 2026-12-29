"""Score a trained student on the test images.

python -m fakd_xai.evaluate --run runs/distill_finetuned
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from .config import Config
from .data import make_loaders
from .models import build_student
from .plots import plot_confusion, plot_curves, plot_roc


def load_student(run, device="cpu"):
    saved = torch.load(Path(run) / "student.pt", map_location=device, weights_only=True)
    cfg = Config(**saved["config"])
    student = build_student(len(saved["classes"]), cfg.student_layer, pretrained=False)
    student.model.load_state_dict(saved["model"])
    return student.to(device).eval(), saved["classes"], cfg


@torch.no_grad()
def predict(student, loader, device):
    """Return true labels and class probabilities for every image."""
    labels, probs = [], []
    for images, y in loader:
        probs.append(student(images.to(device))[1].softmax(1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def score(labels, probs, classes):
    """Accuracy, per-class report, confusion matrix, AUC, and tumours called healthy."""
    ids, pred = list(range(len(classes))), probs.argmax(1)
    matrix = confusion_matrix(labels, pred, labels=ids)
    report = classification_report(labels, pred, labels=ids, target_names=classes,
                                   output_dict=True, zero_division=0)
    result = {"accuracy": float((labels == pred).mean()), "images": len(labels),
              "macro_f1": report["macro avg"]["f1-score"]}
    if len(np.unique(labels)) == len(classes):
        result["macro_auc"] = float(roc_auc_score(np.eye(len(classes))[labels], probs, average="macro"))
    if "notumor" in classes:
        healthy = classes.index("notumor")
        result["tumours_called_healthy"] = int(matrix[:, healthy].sum() - matrix[healthy, healthy])
    return result, pd.DataFrame(report).T, pd.DataFrame(matrix, index=classes, columns=classes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    run, device = Path(a.run), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, classes, cfg = load_student(run, device)
    if a.data_dir:
        cfg.data_dir = a.data_dir
    test = make_loaders(cfg, a.limit, a.workers)[2]
    labels, probs = predict(student, test, device)
    result, report, matrix = score(labels, probs, classes)
    (run / "metrics.json").write_text(json.dumps(result, indent=2))
    report.to_csv(run / "classification_report.csv")
    matrix.to_csv(run / "confusion_matrix.csv")
    plot_confusion(matrix, run / "confusion_matrix.png")
    plot_roc(labels, probs, classes, run / "roc_curves.png")
    plot_curves(pd.read_csv(run / "training_log.csv"), run / "training_curves.png")
    print(json.dumps(result, indent=2))
    print(report.round(4).to_string())


if __name__ == "__main__":
    main()
