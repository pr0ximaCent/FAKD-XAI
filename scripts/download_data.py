"""Download the Brain Tumor MRI dataset (about 160 MB) into data/brain-tumor-mri.

python scripts/download_data.py                # version 1, used in the original run
python scripts/download_data.py --version 2    # the newer version, goes to data/brain-tumor-mri-v2

No Kaggle account needed. If it fails, download it by hand from
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
and unzip it there.
"""

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fakd_xai.data import exact_duplicates, make_splits  # noqa: E402

URL = "https://www.kaggle.com/api/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--version", type=int, default=1)
    version = parser.parse_args().version
    target = ROOT / "data" / ("brain-tumor-mri" if version == 1 else f"brain-tumor-mri-v{version}")
    if not (target / "Training").is_dir():
        target.mkdir(parents=True, exist_ok=True)
        archive = target.with_suffix(".zip")
        print(f"downloading version {version} ...")
        urllib.request.urlretrieve(f"{URL}?datasetVersionNumber={version}", archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
        archive.unlink()
    train, val, test = make_splits(target)
    for name, table in (("train", train), ("validation", val), ("test", test)):
        print(f"{name:10s} {len(table):5d}  {table['label'].value_counts().to_dict()}")
    both = exact_duplicates(pd.concat([train, val]), test)
    print(f"test images with an identical copy in train or validation: {len(both)}")


if __name__ == "__main__":
    main()
