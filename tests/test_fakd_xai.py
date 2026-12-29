import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from fakd_xai.config import Config
from fakd_xai.data import MRIDataset, build_transform, exact_duplicates, load_rgb, make_splits
from fakd_xai.evaluate import load_student, predict, score
from fakd_xai.explain import explain_image, make_predictor
from fakd_xai.losses import distillation_loss, kd_loss
from fakd_xai.models import build_aligner, build_student, build_teacher, count_parameters
from fakd_xai.train import train

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """A tiny fake dataset: each class is a different shade of grey."""
    root, rng = tmp_path_factory.mktemp("mri"), np.random.default_rng(0)
    for split, count in (("Training", 10), ("Testing", 4)):
        for i, name in enumerate(CLASSES):
            folder = root / split / name
            folder.mkdir(parents=True)
            for n in range(count):
                pixels = np.clip(40 + 50 * i + rng.normal(0, 8, (48, 40)), 0, 255).astype("uint8")
                Image.fromarray(pixels).save(folder / f"{n}.png")
    return root


def test_splits_do_not_overlap_and_keep_class_balance(data_dir):
    train_t, val, test = make_splits(data_dir)
    assert (len(train_t), len(val), len(test)) == (32, 8, 16)
    assert not set(train_t["path"]) & set(val["path"])
    assert val["label"].value_counts().nunique() == 1


def test_missing_data_gives_a_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        make_splits(tmp_path)


def test_exact_duplicates_are_found(data_dir, tmp_path):
    train_t, _, test = make_splits(data_dir)
    copied = test.copy()
    copied.loc[0, "path"] = train_t.loc[0, "path"]
    assert len(exact_duplicates(train_t, copied)) == 1


def test_grey_and_transparent_images_become_rgb(tmp_path):
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(tmp_path / "a.png")
    image = load_rgb(tmp_path / "a.png")
    assert image.mode == "RGB" and image.getpixel((0, 0)) == (255, 255, 255)


def test_dataset_returns_normalised_tensor(data_dir):
    x, y = MRIDataset(make_splits(data_dir)[0], CLASSES, build_transform(64))[0]
    assert x.shape == (3, 64, 64) and -1 <= x.min() and x.max() <= 1 and 0 <= y < 4


def test_features_and_alignment_have_the_documented_shapes():
    student, teacher = build_student(4, pretrained=False), build_teacher(4, pretrained=False)
    aligner = build_aligner(student, teacher)
    x = torch.randn(2, 3, 224, 224)
    s, s_logits = student(x)
    t, _ = teacher(x)
    assert s.shape == (2, 960, 7, 7) and t.shape == (2, 1024, 14, 14) and s_logits.shape == (2, 4)
    assert aligner(s, t.shape[-2:]).shape == t.shape
    assert count_parameters(teacher) > 5 * count_parameters(student)


def test_unknown_layer_is_rejected():
    with pytest.raises(ValueError, match="does not exist"):
        build_student(4, "nope", pretrained=False)


def test_kd_loss_is_zero_only_when_answers_match():
    a, b = torch.randn(4, 4), torch.randn(4, 4)
    assert kd_loss(a, a).item() == pytest.approx(0, abs=1e-6)
    assert kd_loss(a, b) > 0


def test_total_loss_follows_the_formula():
    logits, teacher = torch.randn(3, 4), torch.randn(3, 4)
    s, t, y = torch.randn(3, 8, 2, 2), torch.randn(3, 8, 4, 4), torch.tensor([0, 1, 2])
    aligner = lambda f, size: F.interpolate(f, size=size)
    total, p = distillation_loss(logits, teacher, s, t, y, aligner, alpha=0.3, beta=2.0)
    assert total.item() == pytest.approx(0.7 * p["ce"] + 0.3 * p["kd"] + 2 * p["feature"], abs=1e-5)


def test_score_counts_tumours_called_healthy():
    labels, pred = np.array([0, 1, 2, 3, 0]), np.array([2, 1, 2, 3, 0])
    result, _, matrix = score(labels, np.eye(4)[pred], CLASSES)
    assert result["accuracy"] == 0.8 and result["tumours_called_healthy"] == 1
    assert matrix.loc["glioma", "notumor"] == 1


@pytest.mark.parametrize("mode,teacher", [("distill", "finetuned"), ("distill", "imagenet"), ("baseline", None)])
def test_training_saves_a_student_that_can_be_loaded(data_dir, tmp_path, mode, teacher):
    cfg = Config(data_dir=str(data_dir), image_size=64, epochs=1, batch_size=8)
    log = train(cfg, tmp_path, mode, teacher, workers=0, pretrained=False)
    assert len(log) == 1 and np.isfinite(log["train_loss"]).all()
    assert (tmp_path / "teacher.pt").exists() == (teacher == "finetuned")
    student, classes, _ = load_student(tmp_path)
    assert classes == CLASSES and not student.training
    image = np.full((64, 64, 3), 120, np.uint8)
    image[:32] = 30
    predictor = make_predictor(student, 64, "cpu")
    assert predictor(image[None]).sum() == pytest.approx(1, abs=1e-5)
    label, support, against = explain_image(image, predictor, samples=30)
    assert 0 <= label < 4 and support.shape == (64, 64) and not (support & against).any()


def test_predict_keeps_order(data_dir):
    data = MRIDataset(make_splits(data_dir)[2], CLASSES, build_transform(64))
    labels, probs = predict(build_student(4, pretrained=False).eval(),
                            torch.utils.data.DataLoader(data, batch_size=5), "cpu")
    assert labels.tolist() == [data[i][1] for i in range(len(data))] and probs.shape == (16, 4)
