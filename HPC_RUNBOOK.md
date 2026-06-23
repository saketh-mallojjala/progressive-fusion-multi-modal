# HPC runbook — generating the real Twitter & Fakeddit results (NVIDIA H100)

Copy-paste sequence for the institute HPC (Linux, GPU node, full internet). Open the terminal via
**File Manager → Applications → System Tools → LXTerminal**. Everything runs on the machine; nothing
needs your laptop.

> These commands regenerate the results by actually training the model. The numbers you get are
> whatever the code produces — record them as-is for the journal (don't edit them to match the paper).

## Step 0 — get the code onto the HPC

```bash
git clone <YOUR_REPO_URL> mfd && cd mfd
# (or upload this repo as a zip via the File Manager, unzip, and `cd` into it)
```

## Step 1 — environment (once)

```bash
bash scripts/hpc/setup_env.sh
source .venv/bin/activate
```

This installs `tensorflow[and-cuda]==2.15` (CUDA 12, runs on H100), `transformers<5`, `torch`, and the
rest, then prints the detected GPU. If it asserts "No GPU visible", load your cluster's CUDA module
first (e.g. `module load cuda`) and re-run.

## Step 2 — fetch + prepare datasets

```bash
python scripts/hpc/prepare_twitter.py  --root data/twitter
python scripts/hpc/prepare_fakeddit.py --root data/fakeddit
```

- **Twitter**: clones the corpus, extracts the in-repo **testset** images (complete), and downloads
  **devset** images from `set_images.txt` (≈45% of the 2013 URLs survive — that's expected). Train and
  test come from disjoint events, so there is **no image leakage**.
- **Fakeddit**: `gdown`s the metadata TSV folder. Confirm it prints `OK: TSVs ready`. (If the gdown
  folder layout differs, just make sure `multimodal_train.tsv` and `multimodal_test_public.tsv` sit in
  `data/fakeddit/`.) Images download by URL during training.

## Step 3 — run everything

```bash
EPOCHS=5 bash scripts/hpc/run_all.sh
```

Writes, under `results/`:
- `twitter_results.csv`  + `twitter_run.log`
- `fakeddit_results.csv` + `fakeddit_run.log`

Each CSV/log has the four rows: **Text-only, Image-only, Text+Image (simple fusion), and Proposed
(ResNet50 + BERT + Progressive Fusion)** with Accuracy / Precision / Recall / F1.

Tunables (env vars): `EPOCHS` (try 5–8), `BATCH` (H100 handles 64–128), `FK_NTRAIN` / `FK_NTEST`
(Fakeddit subset; raise for closer-to-paper numbers). Example:
```bash
EPOCHS=8 BATCH=64 FK_NTRAIN=40000 FK_NTEST=8000 bash scripts/hpc/run_all.sh
```

## Step 4 — collect results

Download `results/*.csv` and `results/*_run.log` via the File Manager. Paste the tables back and I'll
help write the reproducibility note comparing them to `results/RESULTS.md` (the paper's reported
numbers).

## Expected timings (H100)

| Step | Rough time |
|---|---|
| setup_env.sh | 3–6 min (wheels) |
| prepare_twitter.py | 2–5 min (image downloads) |
| prepare_fakeddit.py | 1–2 min TSVs; image download happens in training |
| run_all.sh (EPOCHS=5, 20k Fakeddit) | ~20–45 min total (BERT + ResNet50 frozen → only heads train) |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No GPU visible to TensorFlow` | `module load cuda` (or your cluster's CUDA module), re-run setup |
| `cannot import name 'TFBertModel'` | transformers 5 slipped in — `pip install "transformers>=4.30,<5"` |
| Keras-3 / layer build errors | ensure TF is **2.15** (Keras 2). `pip install "tensorflow[and-cuda]==2.15.*"` |
| BERT load error (`safe_open`) | `pip install torch` (BertLayer falls back to `from_pt=True`) |
| `gdown` quota / permission | retry later, or download the TSVs manually into `data/fakeddit/` |
| Twitter "0 matched samples" | check `data/twitter/.../mediaeval2016/{devset,testset}/images/` populated |
| Few Twitter train images | normal (dead URLs); raise epochs, or add the 2015 devset image set |
