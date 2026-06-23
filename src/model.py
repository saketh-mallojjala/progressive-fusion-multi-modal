"""Model definitions: BERT text encoder, ResNet50 image encoder, fusion heads.

The `FusionTechniques.progressive_fusion` method is the proposed mechanism and is
identical to the Weibo notebook. `create_multimodal_model` builds the full
4-input model; `build_text_only_model` / `build_image_only_model` give the
single-modality baseline rows.
"""
import tensorflow as tf
from transformers import TFBertModel

from .config import BERT_CKPT


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #
class BertLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        self.output_size = (None, 768)
        super(BertLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        try:
            self.bert = TFBertModel.from_pretrained(BERT_CKPT)
        except Exception:
            # Some transformers/safetensors combos break the native-TF loader;
            # force loading the PyTorch weights and converting (needs torch).
            self.bert = TFBertModel.from_pretrained(BERT_CKPT, from_pt=True)
        self.trainable = False  # frozen BERT, as in the Weibo notebook
        super(BertLayer, self).build(input_shape)

    def call(self, inputs):
        input_ids, attention_mask, token_type_ids = inputs
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids)
        return outputs[1]  # pooled [CLS], shape (batch, 768)

    def compute_output_shape(self, input_shape):
        return self.output_size


class ModelFactory:
    @staticmethod
    def get_text_model(model_name, max_seq_length):
        if model_name in ("bert", "bert-base-uncased"):
            return BertLayer()
        raise ValueError(f"Unknown text model: {model_name}")

    @staticmethod
    def get_image_model(model_name):
        if model_name == "resnet50":
            return tf.keras.applications.ResNet50(include_top=False, weights="imagenet", pooling="max")
        elif model_name == "vgg19":
            return tf.keras.applications.VGG19(include_top=False, weights="imagenet", pooling="max")
        elif model_name == "efficientnet":
            return tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", pooling="max")
        raise ValueError(f"Unknown image model: {model_name}")


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
class FusionTechniques:
    @staticmethod
    def concatenation_fusion(text_features, image_features):
        """Simple concatenation of features."""
        return tf.keras.layers.concatenate([text_features, image_features])

    @staticmethod
    def attention_fusion(text_features, image_features):
        """Cross-attention based fusion."""
        fusion_dim = 512
        text_features = tf.keras.layers.Dense(fusion_dim)(text_features)
        if len(text_features.shape) == 2:
            text_features = tf.keras.layers.Reshape((1, fusion_dim))(text_features)
        image_features = tf.keras.layers.Dense(fusion_dim)(image_features)
        if len(image_features.shape) == 2:
            image_features = tf.keras.layers.Reshape((1, fusion_dim))(image_features)
        attention_weights = tf.keras.layers.Dot(axes=-1)([
            tf.keras.layers.Dense(fusion_dim)(text_features),
            tf.keras.layers.Dense(fusion_dim)(image_features)])
        attention_weights = tf.keras.layers.Activation("softmax")(attention_weights)
        attended_text = tf.keras.layers.Dot(axes=1)([attention_weights, image_features])
        attended_image = tf.keras.layers.Dot(axes=1)([
            tf.keras.layers.Permute((2, 1))(attention_weights), text_features])
        fused_text = text_features + attended_text
        fused_image = image_features + attended_image
        if len(fused_text.shape) > 2:
            fused_text = tf.keras.layers.Flatten()(fused_text)
        if len(fused_image.shape) > 2:
            fused_image = tf.keras.layers.Flatten()(fused_image)
        return tf.keras.layers.concatenate([fused_text, fused_image])

    @staticmethod
    def progressive_fusion(text_features, image_features, num_levels=3):
        """Progressive fusion across multiple levels (the proposed mechanism)."""
        fusion_dim = 512
        if len(text_features.shape) == 2 and text_features.shape[1] == 1:
            text_features = tf.keras.layers.Dense(fusion_dim)(text_features)
            text_features = tf.keras.layers.Reshape((1, fusion_dim))(text_features)
        text_proj = tf.keras.layers.Dense(fusion_dim)(text_features)
        if len(image_features.shape) == 2:
            image_features = tf.keras.layers.Reshape((1, image_features.shape[-1]))(image_features)
        image_proj = tf.keras.layers.Dense(fusion_dim)(image_features)

        current_fusion = None
        for level in range(num_levels):
            level_dim = fusion_dim // (2 ** level)
            if level > 0:
                text_proj = tf.keras.layers.Dense(level_dim)(text_proj)
                image_proj = tf.keras.layers.Dense(level_dim)(image_proj)
            if len(text_proj.shape) == 2:
                text_proj = tf.keras.layers.Reshape((1, text_proj.shape[-1]))(text_proj)
            if len(image_proj.shape) == 2:
                image_proj = tf.keras.layers.Reshape((1, image_proj.shape[-1]))(image_proj)
            attention_weights = tf.keras.layers.Dot(axes=-1)([
                tf.keras.layers.Dense(level_dim)(text_proj),
                tf.keras.layers.Dense(level_dim)(image_proj)])
            attention_weights = tf.keras.layers.Activation("softmax")(attention_weights)
            text_attended = tf.keras.layers.Dot(axes=1)([attention_weights, image_proj])
            image_attended = tf.keras.layers.Dot(axes=1)([
                tf.keras.layers.Permute((2, 1))(attention_weights), text_proj])
            level_fusion = tf.keras.layers.concatenate([
                text_proj + text_attended, image_proj + image_attended])
            level_fusion = tf.keras.layers.Dense(level_dim * 2, activation="relu")(level_fusion)
            if current_fusion is not None:
                if current_fusion.shape[-1] != level_fusion.shape[-1]:
                    current_fusion = tf.keras.layers.Dense(level_fusion.shape[-1])(current_fusion)
                level_fusion = tf.keras.layers.Add()([current_fusion, level_fusion])
            current_fusion = level_fusion
            current_fusion = tf.keras.layers.LayerNormalization()(current_fusion)
            current_fusion = tf.keras.layers.Dropout(0.1)(current_fusion)
        return current_fusion


# --------------------------------------------------------------------------- #
# Full models
# --------------------------------------------------------------------------- #
def create_multimodal_model(text_model_name, image_model_name, fusion_method, max_seq_length, params):
    in_id = tf.keras.layers.Input(shape=(max_seq_length,), name="input_ids", dtype=tf.int32)
    in_mask = tf.keras.layers.Input(shape=(max_seq_length,), name="input_masks", dtype=tf.int32)
    in_segment = tf.keras.layers.Input(shape=(max_seq_length,), name="segment_ids", dtype=tf.int32)

    text_model = ModelFactory.get_text_model(text_model_name, max_seq_length)
    image_model = ModelFactory.get_image_model(image_model_name)
    image_model.trainable = False

    text_output = text_model([in_id, in_mask, in_segment])
    for _ in range(params["text_layers"]):
        text_output = tf.keras.layers.Dense(params["text_hidden_size"], activation="relu")(text_output)
        text_output = tf.keras.layers.Dropout(params["dropout_rate"])(text_output)

    image_input = tf.keras.layers.Input(shape=(224, 224, 3), name="image_input")
    image_output = image_model(image_input)
    for _ in range(params["image_layers"]):
        image_output = tf.keras.layers.Dense(params["image_hidden_size"], activation="relu")(image_output)
        image_output = tf.keras.layers.Dropout(params["dropout_rate"])(image_output)

    ft = FusionTechniques()
    if fusion_method == "concatenation":
        combined = ft.concatenation_fusion(text_output, image_output)
    elif fusion_method == "attention":
        combined = ft.attention_fusion(text_output, image_output)
    elif fusion_method == "progressive":
        combined = ft.progressive_fusion(text_output, image_output,
                                         num_levels=params.get("progressive_levels", 3))
    else:
        raise ValueError(f"Unknown fusion method: {fusion_method}")

    for _ in range(params["combined_layers"]):
        combined = tf.keras.layers.Dense(params["combined_hidden_size"], activation="relu")(combined)
        combined = tf.keras.layers.Dropout(params["dropout_rate"])(combined)

    output = tf.keras.layers.Dense(1, activation="sigmoid")(combined)
    model = tf.keras.Model(inputs=[in_id, in_mask, in_segment, image_input], outputs=output)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=params["learning_rate"]),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_text_only_model(text_model_name, max_seq_length, params):
    in_id = tf.keras.layers.Input(shape=(max_seq_length,), name="input_ids", dtype=tf.int32)
    in_mask = tf.keras.layers.Input(shape=(max_seq_length,), name="input_masks", dtype=tf.int32)
    in_segment = tf.keras.layers.Input(shape=(max_seq_length,), name="segment_ids", dtype=tf.int32)
    x = ModelFactory.get_text_model(text_model_name, max_seq_length)([in_id, in_mask, in_segment])
    for _ in range(params["text_layers"]):
        x = tf.keras.layers.Dense(params["text_hidden_size"], activation="relu")(x)
        x = tf.keras.layers.Dropout(params["dropout_rate"])(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=[in_id, in_mask, in_segment], outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=params["learning_rate"]),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_image_only_model(image_model_name, params):
    image_model = ModelFactory.get_image_model(image_model_name)
    image_model.trainable = False
    image_input = tf.keras.layers.Input(shape=(224, 224, 3), name="image_input")
    x = image_model(image_input)
    for _ in range(params["image_layers"]):
        x = tf.keras.layers.Dense(params["image_hidden_size"], activation="relu")(x)
        x = tf.keras.layers.Dropout(params["dropout_rate"])(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=image_input, outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=params["learning_rate"]),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
