# FAKD-XAI: A Small Brain Tumour Classifier That Shows Its Reasons

**A large network teaches a small one to recognise brain tumours in MRI scans. The small one is then asked which parts of the scan led to its answer.**

![Framework](assets/framework.png)

| | |
|---|---|
| **Task** | Sort an MRI slice into glioma, meningioma, pituitary tumour or no tumour |
| **Teacher** | ResNet-50, 23.5 million parameters |
| **Student** | MobileNetV3-Large, 4.2 million parameters (about 5.6 times smaller) |
| **Teaching method** | Feature-aligned knowledge distillation (FAKD) |
| **Explanations** | LIME |
| **Test accuracy** | **99.47%** on 1,311 scans (original run) |

## Contents

[The idea](#the-idea) · [Method](#method) · [Results](#results) · [How to run](#how-to-run) · [Files](#files) · [Ideas for changing it](#ideas-for-changing-it) · [Limitations](#limitations) · [Data](#data)

## The idea

Large networks classify scans well, but they need memory and computing power that a small clinic or a phone may not have. Small networks fit, but learn less from the same data.

**Knowledge distillation** closes part of that gap. A small "student" learns from the correct labels and also from a large "teacher". This project uses two kinds of teaching at once:

1. **Copy the answers.** The student matches the teacher's full set of probabilities, not only the winning class.
2. **Copy the way of seeing.** The student's inner feature maps are pushed towards the teacher's. This is the *feature-aligned* part.

A doctor also needs to know why a model gave its answer, so each prediction can be explained with LIME.

## Method

```
MRI slice, 224 x 224
   |---> ResNet-50 (frozen) ------> feature map 1024 x 14 x 14 ----.
   |                          '---> teacher answer ------------.    |
   |                                                           |    |  compared
   '---> MobileNetV3-Large -------> feature map 960 x 7 x 7    |    |
                              |      '-> 1 x 1 conv, resize ---|----'
                              '---> student answer <-----------'
                                          '--- also compared with the true label
```

The three comparisons are added up:

$$L = (1-\alpha)\,L_{\text{label}} + \alpha\,L_{\text{teacher answer}} + \beta\,L_{\text{features}}$$

| Part | What it compares | Weight |
|---|---|---|
| Label | Student answer and true class (cross-entropy) | 1 − α = 0.5 |
| Teacher answer | Softened probabilities of both networks (KL divergence, temperature 3) | α = 0.5 |
| Features | Feature maps of both networks (mean squared error) | β = 1.0 |

The two feature maps differ in size, so a 1 × 1 convolution and a resize translate the student's map into the teacher's shape. That layer is only used in training. The finished model is a plain MobileNetV3.

**Training:** AdamW, learning rate 1e-4 with cosine decay, batch size 32, up to 15 epochs, early stopping after 5 epochs without improvement. The formulas and layer names are in [docs/METHOD.md](docs/METHOD.md).

### Two kinds of teacher

| Option | What the teacher knows | Use it for |
|---|---|---|
| `--teacher finetuned` *(default)* | First trained on the MRI training scans, then frozen | Distillation with a teacher that knows tumours |
| `--teacher imagenet` | Everyday photos only. Its new 4-class output layer is untrained. | Repeating the original run |

In the original run, the teacher's feature maps carried useful general knowledge, but its answers did not contain tumour knowledge. Comparing both options shows how much each kind of teaching adds.

## Results

All numbers in this section come from the **original run** (`--teacher imagenet`, one seed). The run with a fine-tuned teacher has not been done yet.

### Overall

| Measure | Value |
|---|---|
| Test accuracy | **99.47%** (1,304 of 1,311) |
| Macro F1 | 0.9944 |
| Best epoch | 10 of 15 |
| Plain MobileNetV3 without a teacher | 99.08%, as reported earlier. No training log was kept. |

The gap between 99.08% and 99.47% is about 5 scans out of 1,311 from single runs. Several seeds are needed to say whether it is real.

### By class

| Class | Precision | Recall | F1 | Test scans |
|---|---|---|---|---|
| Glioma | 1.000 | 0.990 | 0.995 | 300 |
| Meningioma | 0.987 | 0.990 | 0.989 | 306 |
| No tumour | 0.995 | 1.000 | 0.998 | 405 |
| Pituitary | 0.997 | 0.997 | 0.997 | 300 |

| Confusion matrix | Training curves |
|---|---|
| ![Confusion matrix](assets/confusion_matrix.png) | ![Training curves](assets/training_curves.png) |

There were 7 errors. The most serious kind is a tumour that is called healthy, and this happened for 2 meningiomas.

<details>
<summary>ROC curves</summary>

![ROC curves](assets/roc_curves.png)
</details>

### Explanations

Green regions pushed the model towards its answer, red regions pushed against it.

![Glioma](assets/lime_glioma.png)
![Meningioma](assets/lime_meningioma.png)

<details>
<summary>Pituitary tumour and healthy scan</summary>

![Pituitary](assets/lime_pituitary.png)
![No tumour](assets/lime_notumor.png)
</details>

**How to read them:** the regions are large and often cover skull or healthy tissue next to the tumour. In the glioma above, the green area only touches the tumour's edge. The maps show what the model used. They do not show that it found the tumour. The dataset has no tumour outlines, so this cannot be scored here.

## How to run

### 1. Set up

Needs Python 3.10 or newer. Tested with Python 3.12.

```bash
git clone https://github.com/pr0ximaCent/FAKD-XAI.git
cd FAKD-XAI
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first. The code picks the GPU by itself when there is one.

### 2. Check that it works

```bash
pytest                                     # small made-up images, no download of the dataset
```

### 3. Get the data

```bash
python scripts/download_data.py            # about 160 MB, no account needed
```

This fetches version 1 of the dataset, the one used in the original run. The dataset page now offers a newer version with other images. More in [data/README.md](data/README.md).

### 4. Train, score, explain

```bash
python -m fakd_xai.train --quick                     # optional: a few images, to check the setup
python -m fakd_xai.train                             # fine-tuned teacher, then the student
python -m fakd_xai.evaluate --run runs/distill_finetuned
python -m fakd_xai.explain  --run runs/distill_finetuned --per-class 2
```

For a full comparison, also run:

```bash
python -m fakd_xai.train --teacher imagenet          # original setup      -> runs/distill_imagenet
python -m fakd_xai.train --mode baseline             # student on its own  -> runs/baseline
```

| `train` option | Default | Meaning |
|---|---|---|
| `--epochs` | 15 | Passes over the training scans |
| `--batch-size` | 32 | Lower it if the GPU runs out of memory |
| `--lr` | 1e-4 | Learning rate |
| `--alpha` | 0.5 | Weight of the teacher's answers against the true labels |
| `--beta` | 1.0 | Weight of the feature maps. 0 turns this part off. |
| `--temperature` | 3 | Higher makes the teacher's answers softer |
| `--seed` | 42 | Change it to repeat a run. The data split changes with it. |

Each run folder then holds `student.pt`, `training_log.csv`, `metrics.json`, `classification_report.csv`, `confusion_matrix.csv`, three figures and a `lime/` folder.

## Files

```
fakd_xai/
  config.py      every setting, with the original values as defaults
  data.py        image list, split, duplicate check, loaders
  models.py      teacher, student, and the layer that aligns their features
  losses.py      the three-part loss (start here)
  train.py       fine-tunes the teacher, then trains the student
  evaluate.py    test scores
  explain.py     LIME maps
  plots.py       figures
scripts/         dataset download
tests/           checks on made-up images
data/            dataset notes. Images are downloaded, not stored here.
docs/METHOD.md   shapes, formulas, and what differs from the original notebook
notebooks/       the original notebook, without images
results/original_run/   training log and confusion matrix as CSV
assets/          figures of the original run
```

## Ideas for changing it

| Idea | Where |
|---|---|
| Turn off one part of the loss and see what it adds | `--alpha 0` or `--beta 0` |
| Compare several seeds | `--seed`, with a different `--out` each time |
| Align other layers | `teacher_layer` and `student_layer` in `config.py` |
| Try another student or teacher | `build_student` and `build_teacher` in `models.py` |
| Try another explanation method, such as Grad-CAM | A new function in `explain.py` |
| Remove repeated images before training | `exact_duplicates` in `data.py` finds them |

## Limitations

- **Repeated images.** 103 of the 1,311 test scans are byte-for-byte copies of scans in the training folder, 96 of them healthy. Accuracy without them may differ. The download script prints this count.
- **No patient information.** The dataset does not say which scans belong to the same person, so one person may appear in both training and test.
- **One seed.** Small differences between methods should not be over-read.
- **Single slices from one public collection.** Results may not carry over to other scanners or hospitals.
- This is a research project, not a medical tool.

## Data

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), CC BY 4.0. The scans are not stored in this repo, except for the examples in the figures.
