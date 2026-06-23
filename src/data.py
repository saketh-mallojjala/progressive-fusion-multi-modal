"""Data loading & preprocessing.

Contains:
  * English text cleaning + BERT tokenization helpers (shared by all datasets)
  * Image reading/resizing with alignment preservation
  * `prepare_split` — turns (texts, image_paths, labels) into model-ready arrays
  * Dataset-specific loaders: `load_twitter` (MediaEval) and `load_fakeddit`

Label convention everywhere: 0 = fake, 1 = real.
"""
import os
import re
import glob

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from transformers import BertTokenizer

from .config import BERT_CKPT, MAX_SEQ_LENGTH, IMG_H, IMG_W, SEED

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")  # .gif intentionally excluded


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
def clean_text(t):
    """Strip URLs, @mentions, the # symbol and RT markers from English tweets."""
    t = str(t)
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"#", " ", t)
    t = re.sub(r"\bRT\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class PaddingInputExample:
    """Fake example to keep batch size a multiple of the required size."""


class InputExample:
    def __init__(self, guid, text_a, text_b=None, label=None):
        self.guid = guid
        self.text_a = text_a
        self.text_b = text_b
        self.label = label


def create_tokenizer():
    return BertTokenizer.from_pretrained(BERT_CKPT)


def convert_single_example(tokenizer, example, max_seq_length=MAX_SEQ_LENGTH):
    if isinstance(example, PaddingInputExample):
        return [0] * max_seq_length, [0] * max_seq_length, [0] * max_seq_length, 0
    enc = tokenizer(
        example.text_a,
        add_special_tokens=True,
        max_length=max_seq_length,
        truncation=True,
        padding="max_length",
        return_attention_mask=True,
        return_token_type_ids=True,
    )
    return enc["input_ids"], enc["attention_mask"], enc["token_type_ids"], example.label


def convert_examples_to_features(tokenizer, examples, max_seq_length=MAX_SEQ_LENGTH):
    input_ids, input_masks, segment_ids, labels = [], [], [], []
    for ex in tqdm(examples, desc="Tokenizing"):
        a, m, s, l = convert_single_example(tokenizer, ex, max_seq_length)
        input_ids.append(a)
        input_masks.append(m)
        segment_ids.append(s)
        labels.append(l)
    return (
        np.array(input_ids),
        np.array(input_masks),
        np.array(segment_ids),
        np.array(labels).reshape(-1, 1),
    )


def convert_text_to_examples(texts, labels):
    # Unlike the Chinese notebook we do NOT space-join characters — pass raw cleaned text.
    return [
        InputExample(guid=None, text_a=clean_text(t), text_b=None, label=lab)
        for t, lab in zip(texts, labels)
    ]


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def read_images_aligned(paths):
    """Read + resize images; return (tensor, kept_indices).

    Returning the kept indices lets the caller drop unreadable images without
    misaligning the corresponding texts/labels.
    """
    X, keep = [], []
    for i, p in enumerate(tqdm(paths, desc="Reading images")):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        try:
            X.append(cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_CUBIC))
            keep.append(i)
        except Exception:
            continue
    return np.array(X, dtype="float32"), np.array(keep, dtype=int)


def build_image_index(root):
    """Map basename-without-extension -> full path for every (non-gif) image under root."""
    idx = {}
    for dp, _, files in os.walk(root):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in IMG_EXTS:
                idx.setdefault(stem, os.path.join(dp, f))
    return idx


# --------------------------------------------------------------------------- #
# Split assembly
# --------------------------------------------------------------------------- #
def prepare_split(texts, image_paths, labels, tokenizer):
    """(texts, image_paths, labels) -> dict of model-ready arrays, all aligned."""
    texts = np.asarray(texts, dtype=object)
    image_paths = np.asarray(image_paths, dtype=object)
    labels = np.asarray(labels)
    imgs, keep = read_images_aligned(image_paths)
    texts, labels = texts[keep], labels[keep]
    examples = convert_text_to_examples(texts, labels)
    ids, masks, segs, y = convert_examples_to_features(tokenizer, examples, MAX_SEQ_LENGTH)
    return {"ids": ids, "masks": masks, "segs": segs, "images": imgs, "y": y}


def _shuffle(texts, paths, labels, seed=SEED):
    rng = np.random.RandomState(seed)
    order = np.arange(len(texts))
    rng.shuffle(order)
    return (
        list(np.asarray(texts, dtype=object)[order]),
        list(np.asarray(paths, dtype=object)[order]),
        list(np.asarray(labels)[order]),
    )


# --------------------------------------------------------------------------- #
# Twitter (MediaEval image-verification corpus)
# --------------------------------------------------------------------------- #
TWITTER_LABEL_MAP = {
    "real": 1, "true": 1,
    "fake": 0, "false": 0, "humor": 0, "humour": 0,
}


def _pick_col(df, options):
    for o in options:
        if o in df.columns:
            return o
    return None


def _load_twitter_posts(post_files, image_index):
    texts, paths, labels = [], [], []
    for pf in post_files:
        try:
            df = pd.read_csv(pf, sep="\t", engine="python", on_bad_lines="skip", dtype=str)
        except Exception as e:
            print("skip", pf, e)
            continue
        tcol = _pick_col(df, ["post_text", "tweetText", "text"])
        icol = _pick_col(df, ["image_id(s)", "image_id", "imageId(s)", "imageId", "images"])
        lcol = _pick_col(df, ["label"])
        if not (tcol and icol and lcol):
            print("skip (columns not found):", pf, list(df.columns)[:8])
            continue
        for _, row in df.iterrows():
            lab = TWITTER_LABEL_MAP.get(str(row[lcol]).strip().lower())
            if lab is None:
                continue
            first_img = re.split(r"[,;]", str(row[icol]))[0].strip()
            stem = os.path.splitext(first_img)[0]
            path = image_index.get(stem)
            if path is None:
                continue
            texts.append(row[tcol])
            paths.append(path)
            labels.append(lab)
    return texts, paths, labels


def load_twitter(root):
    """Return (train_text, train_paths, trainY, test_text, test_paths, testY)."""
    image_index = build_image_index(root)
    print("indexed images:", len(image_index))

    # Candidate post/tweet files, excluding feature dumps and the auxiliary *_subtask splits
    # so the official devset(train)/testset(test) split stays clean (events are disjoint -> no leakage).
    post_files = sorted({
        f for f in glob.glob(root + "/**/*.txt", recursive=True)
        if any(k in os.path.basename(f).lower() for k in ["post", "tweet"])
        and not any(skip in f.lower() for skip in ["feature", "subtask"])
    })
    # Prefer the labelled *groundtruth* file for the test split; fall back to any 'test' file.
    test_files = [f for f in post_files if "groundtruth" in f.lower()]
    if not test_files:
        test_files = [f for f in post_files if "test" in f.lower()]
    train_files = [f for f in post_files if f not in test_files and "test" not in f.lower()]
    print("train files:", train_files)
    print("test  files:", test_files)

    train_text, train_paths, trainY = _load_twitter_posts(train_files, image_index)
    test_text, test_paths, testY = _load_twitter_posts(test_files, image_index)

    if len(test_text) == 0 and len(train_text) > 0:
        from sklearn.model_selection import train_test_split
        (train_text, test_text, train_paths, test_paths, trainY, testY) = train_test_split(
            train_text, train_paths, trainY, test_size=0.2, random_state=SEED, stratify=trainY
        )

    train_text, train_paths, trainY = _shuffle(train_text, train_paths, trainY)
    print("matched train samples:", len(train_text))
    print("matched test  samples:", len(test_text))
    assert len(train_text) > 0, "No training samples matched — check the corpus path / image folders."
    return train_text, train_paths, trainY, test_text, test_paths, testY


# --------------------------------------------------------------------------- #
# Fakeddit (r/Fakeddit multimodal)
# --------------------------------------------------------------------------- #
def _load_fakeddit_split(tsv_path, img_dir, n_samples, tag):
    import requests
    df = pd.read_csv(tsv_path, sep="\t", dtype=str)
    df = df[(df.get("hasImage") == "True") & df["image_url"].notna() & df["2_way_label"].notna()]
    df = df[df["image_url"].str.startswith("http")]
    n = min(n_samples, len(df))
    df = df.sample(n=n, random_state=SEED)
    texts, paths, labels = [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Fakeddit {tag} images"):
        rid = str(row["id"])
        dest = os.path.join(img_dir, rid + ".jpg")
        if not os.path.exists(dest):
            try:
                r = requests.get(row["image_url"], timeout=10)
                if r.status_code != 200 or not r.content:
                    continue
                with open(dest, "wb") as fh:
                    fh.write(r.content)
            except Exception:
                continue
        texts.append(row.get("clean_title", ""))
        paths.append(dest)
        labels.append(int(row["2_way_label"]))   # 0 = fake, 1 = true (matches our convention)
    return texts, paths, labels


def load_fakeddit(root, n_train=4000, n_test=1000):
    """Sample + download images, return (train_text, train_paths, trainY, test_text, test_paths, testY)."""
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)
    train_tsv = os.path.join(root, "multimodal_train.tsv")
    test_tsv = os.path.join(root, "multimodal_test_public.tsv")
    assert os.path.exists(train_tsv) and os.path.exists(test_tsv), (
        "Place multimodal_train.tsv and multimodal_test_public.tsv in " + root)

    train_text, train_paths, trainY = _load_fakeddit_split(train_tsv, img_dir, n_train, "train")
    test_text, test_paths, testY = _load_fakeddit_split(test_tsv, img_dir, n_test, "test")

    train_text, train_paths, trainY = _shuffle(train_text, train_paths, trainY)
    print("downloaded train samples:", len(train_text))
    print("downloaded test  samples:", len(test_text))
    assert len(train_text) > 0, "No Fakeddit images downloaded — check the TSVs / network."
    return train_text, train_paths, trainY, test_text, test_paths, testY
