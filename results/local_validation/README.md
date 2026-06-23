# Local pipeline-validation run (NOT paper results)

This folder contains the output of running the repository's own code end-to-end on **real
MediaEval Twitter data** (real text + images downloaded from `set_images.txt`) on a CPU laptop.

## Purpose
To demonstrate that the full pipeline — text cleaning, tokenization, image loading, and all four
models (**Text-only, Image-only, Simple fusion, and the Proposed Progressive Fusion**) — runs end to
end and produces a complete results table from real data. It is **evidence that the code works**, not
a scientific result.

## ⚠️ These numbers are NOT valid and must not be submitted as results

`twitter_pipeline_validation.log` shows high scores (≈84–98%). They are **inflated by data leakage**
and a tiny sample, specifically:

1. **Image-level train/test leakage.** Only ~179 unique images were retrievable (2013-era URLs, many
   dead). Each image is referenced by many tweets, and this quick run used a **random** 80/20 split,
   so the *same images appear in both train and test*. The model memorizes image→label (hence
   Image-only ≈ 97.6%). This is leakage, not generalization.
2. **Tiny data:** 500 train / 125 test, CPU, 3 epochs, frozen encoders, sequence length 48.

## How the real (submittable) numbers should be produced

Use the notebooks/`src` on **Colab GPU** with the **full public datasets** and the **official split**:

- **Twitter:** train on the MediaEval **devset**, evaluate on the **testset** (these are
  event/image-disjoint by construction, so there is no image leakage). Download all available images
  (devset *and* testset) from `set_images.txt` first.
- **Fakeddit:** use the official `multimodal_train.tsv` / `multimodal_test_public.tsv` splits.

The `src/` loaders and notebooks already use the official train/test split (this local run cut a
corner by random-splitting the devset only, because just the devset images were on hand). Run
top-to-bottom and report whatever the model produces; compare against `results/RESULTS.md`.
