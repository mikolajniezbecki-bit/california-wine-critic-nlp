"""Download the Wine Reviews dataset into data/ and verify its md5 checksum.

Original source: https://www.kaggle.com/datasets/zynicide/wine-reviews
We download the TidyTuesday mirror of the same file, so no Kaggle account is needed.

Usage:
    uv run python download_data.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

DATA_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "main/data/2019/2019-05-28/winemag-data-130k-v2.csv"
)
EXPECTED_MD5 = "9b7c2ad48ec2fe6a531cfe88a235f947"

# Relative to this file, so the script works from any working directory
DATA_PATH = Path(__file__).resolve().parent / "data" / "winemag-data-130k-v2.csv"

CHUNK_SIZE = 1024 * 1024  # 1 MB


def file_md5(path):
    """Compute the md5 in chunks, without loading the whole file into memory."""
    md5 = hashlib.md5()
    with open(path, "rb") as f_in:
        while chunk := f_in.read(CHUNK_SIZE):
            md5.update(chunk)
    return md5.hexdigest()


def download_data():
    """Make sure a verified copy of the CSV is in data/ and return its path."""
    if DATA_PATH.exists() and file_md5(DATA_PATH) == EXPECTED_MD5:
        print(f"Already downloaded, md5 OK: data/{DATA_PATH.name}")
        return DATA_PATH

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Download to a temporary name first: an interrupted or corrupted download
    # then never ends up under the final file name.
    tmp_path = DATA_PATH.with_name(DATA_PATH.name + ".part")

    print(f"Downloading {DATA_URL}")
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        with open(tmp_path, "wb") as f_out:
            while chunk := response.read(CHUNK_SIZE):
                f_out.write(chunk)

    actual_md5 = file_md5(tmp_path)
    if actual_md5 != EXPECTED_MD5:
        tmp_path.unlink()
        raise ValueError(f"md5 mismatch: expected {EXPECTED_MD5}, got {actual_md5}")

    tmp_path.replace(DATA_PATH)
    size_mb = DATA_PATH.stat().st_size / 1e6
    print(f"Saved {size_mb:.1f} MB, md5 OK: data/{DATA_PATH.name}")
    return DATA_PATH


if __name__ == "__main__":
    try:
        download_data()
    except (OSError, ValueError) as error:
        sys.exit(f"Download failed: {error}")
