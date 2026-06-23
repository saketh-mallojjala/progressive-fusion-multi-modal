"""Global configuration shared by every dataset.

These values mirror the original Weibo notebook so that the Twitter and Fakeddit
runs use an identical training/evaluation regime (only the BERT checkpoint differs:
English `bert-base-uncased` instead of `bert-base-chinese`).
"""

SEED = 42

# Text encoder
BERT_CKPT = "bert-base-uncased"   # English BERT (Weibo used bert-base-chinese)
MAX_SEQ_LENGTH = 200

# Image encoder input
IMG_H, IMG_W = 224, 224

# Label convention used across all datasets:  0 = fake,  1 = real
LABEL_FAKE, LABEL_REAL = 0, 1

# Training / architecture hyper-parameters (identical to the Weibo notebook)
PARAMS = {
    "text_layers": 2,
    "image_layers": 2,
    "combined_layers": 2,
    "text_hidden_size": 512,
    "image_hidden_size": 512,
    "combined_hidden_size": 512,
    "dropout_rate": 0.3,
    "learning_rate": 1e-4,
    "batch_size": 32,
    "epochs": 3,            # raise to 4-5 if a run falls short of the paper target
    "progressive_levels": 3,
}
