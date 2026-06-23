"""Training + evaluation orchestration.

`run_experiment` trains one configuration and reports sklearn metrics;
`run_all` runs the four table rows (Text-only, Image-only, Simple fusion,
Progressive fusion) and returns a results DataFrame.

`main()` provides a command-line entry point:
    python -m src.train --dataset twitter  --root /path/to/twitter_mediaeval
    python -m src.train --dataset fakeddit --root /path/to/fakeddit --n-train 4000 --n-test 1000
"""
import argparse

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .config import BERT_CKPT, MAX_SEQ_LENGTH, PARAMS, SEED
from .model import (create_multimodal_model, build_text_only_model, build_image_only_model)
from .data import create_tokenizer, prepare_split, load_twitter, load_fakeddit


def compute_metrics(y_true, y_prob):
    y_pred = (np.asarray(y_prob).ravel() >= 0.5).astype(int)
    y_true = np.asarray(y_true).ravel().astype(int)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    return acc, p, r, f1, y_pred


def run_experiment(name, mode, train, test, params):
    """train/test are dicts from `prepare_split`. mode in {text,image,concatenation,progressive}."""
    tf.keras.backend.clear_session()
    if mode == "text":
        model = build_text_only_model(BERT_CKPT, MAX_SEQ_LENGTH, params)
        tr = [train["ids"], train["masks"], train["segs"]]
        te = [test["ids"], test["masks"], test["segs"]]
    elif mode == "image":
        model = build_image_only_model("resnet50", params)
        tr = [train["images"]]
        te = [test["images"]]
    else:
        model = create_multimodal_model(BERT_CKPT, "resnet50", mode, MAX_SEQ_LENGTH, params)
        tr = [train["ids"], train["masks"], train["segs"], train["images"]]
        te = [test["ids"], test["masks"], test["segs"], test["images"]]

    print(f"\n===== Training: {name} =====")
    model.fit(
        tr, train["y"], validation_split=0.1,
        batch_size=params["batch_size"], epochs=params["epochs"],
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True)],
        verbose=1,
    )
    y_prob = model.predict(te, batch_size=params["batch_size"])
    acc, p, r, f1, y_pred = compute_metrics(test["y"], y_prob)
    print(f"{name}: acc={acc*100:.1f}  P={p*100:.1f}  R={r*100:.1f}  F1={f1*100:.1f}")
    row = {"Model": name, "Accuracy (%)": round(acc * 100, 1),
           "Precision (%)": round(p * 100, 1), "Recall (%)": round(r * 100, 1),
           "F1-score (%)": round(f1 * 100, 1)}
    return row, y_pred


def run_all(train, test, params=PARAMS):
    configs = [
        ("Text Only (BERT)", "text"),
        ("Image Only (ResNet50)", "image"),
        ("Text+Image (BERT + ResNet50)", "concatenation"),
        ("Proposed Model (ResNet50 + BERT + Progressive Fusion)", "progressive"),
    ]
    rows = []
    for name, mode in configs:
        row, _ = run_experiment(name, mode, train, test, params)
        rows.append(row)
    df = pd.DataFrame(rows)
    print("\n================ RESULTS ================")
    print(df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["twitter", "fakeddit"])
    ap.add_argument("--root", required=True, help="dataset root directory")
    ap.add_argument("--n-train", type=int, default=4000, help="Fakeddit train subset size")
    ap.add_argument("--n-test", type=int, default=1000, help="Fakeddit test subset size")
    ap.add_argument("--out", default=None, help="optional CSV path for the results table")
    ap.add_argument("--epochs", type=int, default=None, help="override PARAMS['epochs']")
    ap.add_argument("--batch-size", type=int, default=None, help="override PARAMS['batch_size']")
    args = ap.parse_args()

    params = dict(PARAMS)
    if args.epochs is not None:
        params["epochs"] = args.epochs
    if args.batch_size is not None:
        params["batch_size"] = args.batch_size
    print("params:", {k: params[k] for k in ("epochs", "batch_size", "learning_rate")})

    if args.dataset == "twitter":
        tr_text, tr_paths, trY, te_text, te_paths, teY = load_twitter(args.root)
    else:
        tr_text, tr_paths, trY, te_text, te_paths, teY = load_fakeddit(
            args.root, n_train=args.n_train, n_test=args.n_test)

    tokenizer = create_tokenizer()
    train = prepare_split(tr_text, tr_paths, trY, tokenizer)
    test = prepare_split(te_text, te_paths, teY, tokenizer)
    print("train:", train["ids"].shape, train["images"].shape,
          "| positives:", int(train["y"].sum()))
    print("test :", test["ids"].shape, test["images"].shape,
          "| positives:", int(test["y"].sum()))

    df = run_all(train, test, params)
    if args.out:
        df.to_csv(args.out, index=False)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
