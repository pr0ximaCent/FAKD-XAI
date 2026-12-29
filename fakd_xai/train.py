"""Train the teacher, then distil it into the student.

python -m fakd_xai.train                       # fine-tuned teacher, then distillation
python -m fakd_xai.train --teacher imagenet    # same setup as the original run
python -m fakd_xai.train --mode baseline       # student alone, no teacher
python -m fakd_xai.train --quick               # small check that everything works
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import Config
from .data import make_loaders
from .losses import distillation_loss
from .models import build_aligner, build_student, build_teacher, count_parameters


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(net, loader, loss_fn, device, optimizer=None, scaler=None, extra=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only measures."""
    training = optimizer is not None
    net.train(training)
    if extra is not None:
        extra.train(training)
    total_loss = correct = seen = 0
    use_amp = training and device.type == "cuda"
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device.type, enabled=use_amp):
                features, logits = net(images)
                loss = loss_fn(images, features, logits, labels)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += len(labels)
    return total_loss / seen, correct / seen


def fit(net, loaders, loss_fn, cfg, device, checkpoint, meta, extra=None):
    """Train with cosine decay and early stopping. Keeps the best validation accuracy."""
    params = list(net.parameters()) + (list(extra.parameters()) if extra else [])
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best, waiting, history = -1.0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = run_epoch(net, loaders[0], loss_fn, device, optimizer, scaler, extra)
        val_loss, val_acc = run_epoch(net, loaders[1], loss_fn, device, extra=extra)
        schedule.step()
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc))
        print(f"epoch {epoch:2d}  train {train_loss:.4f} / {train_acc:.4f}"
              f"  val {val_loss:.4f} / {val_acc:.4f}")
        if val_acc > best:
            best, waiting = val_acc, 0
            torch.save({"model": net.model.state_dict(), "epoch": epoch, "val_acc": val_acc, **meta},
                       checkpoint)
        else:
            waiting += 1
            if waiting >= cfg.patience:
                print(f"stopped early: no improvement for {cfg.patience} epochs")
                break
    net.model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
    return pd.DataFrame(history)


def train(cfg, out, mode="distill", teacher="finetuned", limit=None, workers=2, pretrained=True):
    set_seed(cfg.seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    *loaders, classes = make_loaders(cfg, limit, workers)
    meta = {"classes": classes, "config": cfg.to_dict()}
    ce = lambda images, features, logits, labels: F.cross_entropy(logits, labels)
    print(f"device {device} | classes {classes} | train images {len(loaders[0].dataset)}")

    student = build_student(len(classes), cfg.student_layer, pretrained).to(device)
    if mode == "baseline":
        history = fit(student, loaders, ce, cfg, device, out / "student.pt", meta)
    else:
        teach = build_teacher(len(classes), cfg.teacher_layer, pretrained).to(device)
        print(f"teacher {count_parameters(teach):,} parameters, student {count_parameters(student):,}")
        if teacher == "finetuned":
            print("step 1: fine-tune the teacher on MRI scans")
            fit(teach, loaders, ce, cfg, device, out / "teacher.pt", meta).to_csv(
                out / "teacher_log.csv", index=False)
        teach.eval().requires_grad_(False)
        aligner = build_aligner(student, teach, cfg.image_size)

        def distil(images, features, logits, labels):
            with torch.no_grad():
                teacher_features, teacher_logits = teach(images)
            return distillation_loss(logits, teacher_logits, features, teacher_features, labels,
                                     aligner, cfg.temperature, cfg.alpha, cfg.beta)[0]

        print("step 2: distil into the student")
        history = fit(student, loaders, distil, cfg, device, out / "student.pt", meta, aligner)

    history.to_csv(out / "training_log.csv", index=False)
    (out / "run.json").write_text(json.dumps(
        {"mode": mode, "teacher": teacher if mode == "distill" else None, **cfg.to_dict()}, indent=2))
    print(f"saved to {out}")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", default=Config.data_dir)
    parser.add_argument("--out", default=None, help="default: runs/<name of the setup>")
    parser.add_argument("--mode", choices=["distill", "baseline"], default="distill")
    parser.add_argument("--teacher", choices=["finetuned", "imagenet"], default="finetuned")
    parser.add_argument("--quick", action="store_true", help="1 epoch on a few images")
    parser.add_argument("--workers", type=int, default=2)
    for name in ("epochs", "batch_size", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Config, name))
    for name in ("lr", "alpha", "beta", "temperature"):
        parser.add_argument("--" + name, type=float, default=getattr(Config, name))
    a = parser.parse_args()
    cfg = Config(data_dir=a.data_dir, epochs=1 if a.quick else a.epochs, batch_size=a.batch_size,
                 seed=a.seed, lr=a.lr, alpha=a.alpha, beta=a.beta, temperature=a.temperature)
    name = "baseline" if a.mode == "baseline" else f"distill_{a.teacher}"
    out = a.out or f"runs/{name}{'_quick' if a.quick else ''}"
    train(cfg, out, a.mode, a.teacher, limit=160 if a.quick else None, workers=a.workers)


if __name__ == "__main__":
    main()
