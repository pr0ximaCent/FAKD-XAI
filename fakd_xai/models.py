"""Teacher, student, and the pieces that make their features comparable."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FeatureExtractor(nn.Module):
    """Runs a model and also returns the output of one inner layer."""

    def __init__(self, model, layer):
        super().__init__()
        self.model = model
        self._feature = None
        modules = dict(model.named_modules())
        if layer not in modules:
            raise ValueError(f"layer '{layer}' does not exist in {type(model).__name__}")
        modules[layer].register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self._feature = output

    def forward(self, x):
        logits = self.model(x)
        return self._feature, logits


def build_teacher(classes, layer="layer3", pretrained=True):
    """ResNet-50 with a new final layer for our classes."""
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet50(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, classes)
    return FeatureExtractor(net, layer)


def build_student(classes, layer="features.16", pretrained=True):
    """MobileNetV3-Large with a new final layer for our classes."""
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.mobilenet_v3_large(weights=weights)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, classes)
    return FeatureExtractor(net, layer)


class FeatureAligner(nn.Module):
    """Gives student features the shape of teacher features.

    1. Resize height and width with bilinear interpolation.
    2. Change the number of channels with a learned 1x1 convolution.
    """

    def __init__(self, student_channels=960, teacher_channels=1024):
        super().__init__()
        self.project = nn.Conv2d(student_channels, teacher_channels, kernel_size=1)

    def forward(self, features, size):
        resized = F.interpolate(features, size=size, mode="bilinear", align_corners=False)
        return self.project(resized)


@torch.no_grad()
def build_aligner(student, teacher, image_size=224):
    """Read both feature shapes from a dummy image and build a matching aligner."""
    student.eval(), teacher.eval()
    dummy = torch.zeros(1, 3, image_size, image_size, device=next(student.parameters()).device)
    s, t = student(dummy)[0], teacher(dummy)[0]
    return FeatureAligner(s.shape[1], t.shape[1]).to(dummy.device)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
