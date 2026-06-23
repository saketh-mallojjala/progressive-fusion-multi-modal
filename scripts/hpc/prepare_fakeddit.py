#!/usr/bin/env python3
"""Prepare the Fakeddit metadata TSVs on the HPC (full internet assumed).

Downloads the public Fakeddit metadata folder via gdown. Images are NOT bulk-downloaded here:
`src.data.load_fakeddit` fetches a sampled subset by `image_url` at train time (avoids the
multi-GB image archive). To use the full image archive instead, see the note at the bottom.

After this, train with:
    python -m src.train --dataset fakeddit --root <root> --n-train 20000 --n-test 5000 \
           --out results/fakeddit_results.csv

Usage:
    python scripts/hpc/prepare_fakeddit.py [--root DATA_DIR]
"""
import argparse
import os
import subprocess

# Public Drive folder with the multimodal TSVs (from https://github.com/entitize/Fakeddit README)
TSV_FOLDER_ID = "1jU7qgDqU1je9Y0PMKJ_f31yXRo5uWGFm"
# Optional full image archive (large) — see note at bottom.
IMAGE_ZIP_ID = "1cjY6HsHaSZuLVHywIxD5xQqng33J5S2b"

NEEDED = ["multimodal_train.tsv", "multimodal_test_public.tsv"]


def find_tsvs(root):
    """Locate the needed TSVs anywhere under root and symlink/copy them to root top-level."""
    import shutil
    for dp, _, files in os.walk(root):
        for f in files:
            if f in NEEDED:
                dst = os.path.join(root, f)
                src = os.path.join(dp, f)
                if os.path.abspath(src) != os.path.abspath(dst) and not os.path.exists(dst):
                    shutil.copy(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/fakeddit", help="directory to download into")
    args = ap.parse_args()
    os.makedirs(args.root, exist_ok=True)

    if all(os.path.exists(os.path.join(args.root, f)) for f in NEEDED):
        print("TSVs already present in", args.root)
    else:
        print("Downloading Fakeddit metadata TSV folder via gdown...")
        subprocess.run(["gdown", "--folder", TSV_FOLDER_ID, "-O", args.root], check=True)
        find_tsvs(args.root)

    missing = [f for f in NEEDED if not os.path.exists(os.path.join(args.root, f))]
    if missing:
        print("WARNING: missing TSVs:", missing)
        print("  The gdown folder layout may differ; locate these files and place them in", args.root)
    else:
        print("OK: TSVs ready in", args.root)

    print("\nDONE. Train with:")
    print(f"  python -m src.train --dataset fakeddit --root {args.root} "
          f"--n-train 20000 --n-test 5000 --out results/fakeddit_results.csv")
    print("\nNote: images are downloaded by image_url at train time into "
          f"{os.path.join(args.root, 'images')}.")
    print(f"To use the full image archive instead:  gdown {IMAGE_ZIP_ID} -O {args.root}/images.zip "
          f"&& unzip {args.root}/images.zip -d {args.root}/images")


if __name__ == "__main__":
    main()
