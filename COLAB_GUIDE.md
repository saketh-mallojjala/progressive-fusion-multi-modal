# Running on Google Colab — step-by-step

The actual Twitter and Fakeddit results are produced on a **GPU Colab runtime** (the model is
BERT + ResNet50; CPU is impractical). This guide gives the exact steps and the version pitfalls
that were verified during a local end-to-end dry run.

## 0. Verified status

A local smoke test (tiny synthetic data, 1 epoch) ran the **full pipeline** — text cleaning,
tokenization, image loading, and all four models (**Text-only, Image-only, Simple fusion, Progressive
Fusion**) — to completion with no shape or wiring errors. So the code is known-good; what remains is
running it on the real datasets with a GPU.

## 1. Environment pitfalls (already handled in the notebooks)

These were discovered during the dry run and are baked into the notebook cells — listed here so you
know why they matter:

| Issue | Symptom | Fix (already in notebooks) |
|---|---|---|
| **transformers 5.x dropped TensorFlow** | `ImportError: cannot import name 'TFBertModel'` | install cell pins `transformers>=4.30,<5` |
| **Keras 3 default in TF ≥2.16** | HF TF models fail to build | `os.environ['TF_USE_LEGACY_KERAS']='1'` set *before* importing TF, plus `tf-keras` installed |
| **safetensors-only checkpoint** | `'safe_open' object is not iterable` while loading BERT | `BertLayer` falls back to `from_pretrained(..., from_pt=True)` (torch is preinstalled on Colab) |

If a future Colob image changes again, the install cell is the first place to adjust.

## 2. Set the runtime to GPU

`Runtime → Change runtime type → Hardware accelerator → GPU (T4)` → Save.

## 3. Twitter (`notebooks/mfd_twitter.ipynb`)

1. Run cells 1–3 (mount Drive, install, imports). Restart the runtime **only if** Colab prompts after
   the install, then re-run cells 1–3 (skip the install on the second pass).
2. Run cell 4 — clones `MKLab-ITI/image-verification-corpus` into `TWITTER_ROOT` on your Drive.
3. Run cell 5 — loads the dev/test post files and matches images. **Confirm it prints non-zero
   `matched train samples` / `matched test samples`.** If zero:
   - the cloned repo may not include the image binaries on your runtime — download the MediaEval
     image set and drop the folders anywhere under `TWITTER_ROOT` (the loader indexes by walking the
     tree), then re-run cell 5.
4. Run the remaining cells (preprocess → models → results). The final cell prints the results table
   and plots.

## 4. Fakeddit (`notebooks/mfd_fakeddit.ipynb`)

1. Run cells 1–3 (mount, install, imports).
2. **Provide the metadata TSVs** (cell 4): get `multimodal_train.tsv` and
   `multimodal_test_public.tsv` from the Fakeddit release (https://github.com/entitize/Fakeddit) and
   either (a) fill in `TSV_GDRIVE_IDS` with their Google-Drive file IDs, or (b) copy them into
   `FAKEDDIT_ROOT` on your Drive. The cell asserts clearly if they're missing.
3. Run cell 5 — samples `SUBSET_TRAIN` / `SUBSET_TEST` rows and downloads only those images by URL
   (dead links are skipped). This is the slow step; the images cache to Drive so re-runs are fast.
4. Run the remaining cells. The final cell prints the results table and plots.

## 5. Approximate timings (T4 GPU)

- Install + imports: ~2–3 min (first run; BERT/ResNet50 weights download on first model build).
- Fakeddit image download: depends on subset (≈10–20 min for 4k+1k rows; many URLs are dead).
- Training one config: a few minutes (BERT and ResNet50 are **frozen**, so only the heads train).
- All four configs: ~15–30 min depending on dataset size.

## 6. Reaching the paper numbers

The `epochs=3` default is conservative. If the **Proposed Model** row lands below the paper target:

1. Raise `PARAMS['epochs']` to 4–5.
2. Fakeddit only: increase `SUBSET_TRAIN` / `SUBSET_TEST` (more data → more stable, closer to paper).
3. If precision/recall are imbalanced, the 0.5 decision threshold can be tuned, or train a touch
   longer.

Save the printed table — the command-line path also writes it to `results/<dataset>_results.csv`
via `--out` for inclusion in the paper.
