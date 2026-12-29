"""The three-part loss: labels, teacher answers, teacher features."""

import torch.nn.functional as F


def kd_loss(student_logits, teacher_logits, temperature=3.0):
    """KL divergence between softened answers, scaled by T^2."""
    return (
        F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction="batchmean",
        )
        * temperature**2
    )


def distillation_loss(
    student_logits, teacher_logits, student_features, teacher_features, labels, aligner,
    temperature=3.0, alpha=0.5, beta=1.0,
):
    """(1 - alpha) * cross-entropy + alpha * KD + beta * feature distance.

    Returns the total and each part, so training can show what drives the loss.
    """
    ce = F.cross_entropy(student_logits, labels)
    kd = kd_loss(student_logits, teacher_logits, temperature)
    aligned = aligner(student_features, teacher_features.shape[-2:])
    feature = F.mse_loss(aligned, teacher_features.detach())
    total = (1 - alpha) * ce + alpha * kd + beta * feature
    return total, {"ce": ce.item(), "kd": kd.item(), "feature": feature.item()}
