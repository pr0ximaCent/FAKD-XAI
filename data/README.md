# Data

The scans are downloaded, not stored in this repo:

```bash
python scripts/download_data.py                # version 1 -> data/brain-tumor-mri
python scripts/download_data.py --version 2    # newer     -> data/brain-tumor-mri-v2
```

Source: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) on Kaggle, CC BY 4.0. If the script fails, download the zip in a browser and unpack it so that the folders look like this:

```
data/brain-tumor-mri/
  Training/  glioma/  meningioma/  notumor/  pituitary/
  Testing/   glioma/  meningioma/  notumor/  pituitary/
```

## Version 1, used in the original run

| Part | Glioma | Meningioma | No tumour | Pituitary | Total |
|---|---|---|---|---|---|
| Training | 1,057 | 1,071 | 1,276 | 1,165 | 4,569 |
| Validation | 264 | 268 | 319 | 292 | 1,143 |
| Test | 300 | 306 | 405 | 300 | 1,311 |

Validation is 20% of the `Training` folder, drawn with seed 42 and the same class balance. The test part is the `Testing` folder.

## Repeated images

| Check, version 1 | Count |
|---|---|
| Repeated files inside `Training` | 191 |
| Test scans with an identical copy in `Training` | 103 |
| ... of these: no tumour / pituitary / meningioma / glioma | 96 / 5 / 2 / 0 |

Only identical files are counted. Resized or slightly changed copies would not be found.

## Version 2

The page now serves a second version with 5,600 training and 1,600 test scans, balanced over the classes. It has no test scans with an identical copy in `Training`. Its images differ, so scores on version 1 and version 2 cannot be compared directly. To use it:

```bash
python -m fakd_xai.train --data-dir data/brain-tumor-mri-v2
```
