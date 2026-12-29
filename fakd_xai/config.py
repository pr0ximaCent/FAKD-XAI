"""Every setting in one place. The defaults are the ones used in the original run."""

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # data
    data_dir: str = "data/brain-tumor-mri"
    image_size: int = 224
    val_fraction: float = 0.2
    seed: int = 42

    # student training
    epochs: int = 15
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-5
    patience: int = 5

    # distillation loss: (1 - alpha) * CE + alpha * KD + beta * feature
    temperature: float = 3.0
    alpha: float = 0.5
    beta: float = 1.0

    # which layers are compared
    teacher_layer: str = "layer3"
    student_layer: str = "features.16"

    def to_dict(self):
        return asdict(self)
