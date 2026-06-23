#!/usr/bin/env python3
"""Prepare the MediaEval Twitter (image-verification-corpus) dataset on the HPC.

- Clones the corpus (full internet assumed).
- Extracts the in-repo TESTSET image zip (complete, leakage-free test images).
- Downloads DEVSET (train) images from set_images.txt URLs (threaded; dead links skipped).
- Leaves images inside the mediaeval2016 tree so `src.data.load_twitter` indexes them by walking.

After this, train with:
    python -m src.train --dataset twitter --root <root>/image-verification-corpus/mediaeval2016 \
           --out results/twitter_results.csv

Usage:
    python scripts/hpc/prepare_twitter.py [--root DATA_DIR]
"""
import argparse
import csv
import os
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests

REPO_URL = "https://github.com/MKLab-ITI/image-verification-corpus"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def download_image(item, out_dir):
    iid, url = item
    dest = os.path.join(out_dir, iid + ".jpg")
    if os.path.exists(dest):
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code == 200 and r.content and "image" in r.headers.get("Content-Type", ""):
            with open(dest, "wb") as fh:
                fh.write(r.content)
            return True
    except Exception:
        pass
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/twitter", help="directory to clone/prepare into")
    ap.add_argument("--workers", type=int, default=16, help="parallel image downloads")
    args = ap.parse_args()

    os.makedirs(args.root, exist_ok=True)
    repo = os.path.join(args.root, "image-verification-corpus")
    if not os.path.isdir(repo):
        print("Cloning corpus (this includes the in-repo test image zip)...")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, repo], check=True)
    else:
        print("Corpus already present:", repo)

    mm16 = os.path.join(repo, "mediaeval2016")

    # 1) extract the in-repo TESTSET images zip
    test_zip = os.path.join(mm16, "testset", "Mediaeval2016_TestSet_Images.zip")
    test_img_dir = os.path.join(mm16, "testset", "images")
    if os.path.exists(test_zip):
        os.makedirs(test_img_dir, exist_ok=True)
        print("Extracting testset images:", test_zip)
        with zipfile.ZipFile(test_zip) as z:
            z.extractall(test_img_dir)
        n = sum(len(f) for _, _, f in os.walk(test_img_dir))
        print("  testset image files:", n)
    else:
        print("WARNING: testset image zip not found at", test_zip)

    # 2) download DEVSET (train) images from set_images.txt
    set_images = os.path.join(repo, "set_images.txt")
    dev_img_dir = os.path.join(mm16, "devset", "images")
    os.makedirs(dev_img_dir, exist_ok=True)
    rows = []
    with open(set_images) as f:
        r = csv.reader(f, delimiter="\t")
        next(r, None)  # header
        for row in r:
            if len(row) >= 2 and row[1].startswith("http"):
                rows.append((row[0], row[1]))
    print(f"Downloading {len(rows)} devset images (dead 2013-era URLs are skipped)...")
    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for got in ex.map(lambda it: download_image(it, dev_img_dir), rows):
            ok += int(got)
    print(f"  devset images downloaded: {ok}/{len(rows)} ({ok/max(len(rows),1)*100:.1f}%)")

    print("\nDONE. Train with:")
    print(f"  python -m src.train --dataset twitter --root {mm16} --out results/twitter_results.csv")


if __name__ == "__main__":
    main()
