"""Custom Keras attention layers required to deserialize the saved .keras models.

Ported verbatim from the original training notebook (Grain_Classifier_2_1.ipynb)
and the reference Streamlit loader — these implementations are NOT re-executed for
training here; they exist so Keras can reconstruct the attention blocks baked into
the saved checkpoints. Do not alter their maths without re-verifying that all five
checkpoints still deserialize and produce identical predictions.

Attention families present across the five shipped models:
    - CBAM        (best_CBAM_MobileNetV2)
    - LE-CBAM     (best_LE-CBAM_MobileNetV2)
    - MSCA-CBAM   (best_MSCA-CBAM_MobileNetV2, best_MSCA-CBAM_Xception)
    - baseline    (best_MobileNetV2 — no attention block)

I-CBAM is included for completeness (it appears in the notebook's experiment
matrix) even though none of the five shipped checkpoints use it.
"""

import sys

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras import layers


# ── CBAM / I-CBAM ─────────────────────────────────────────────────────────────
class ChannelPool(layers.Layer):
    """Concatenates channel-wise average- and max-pooled feature maps."""

    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        return tf.concat([avg_pool, max_pool], axis=-1)

    def get_config(self):
        return super().get_config()


def channel_attention_mask(input_feature, ratio: int = 8):
    channel = tf.keras.backend.int_shape(input_feature)[-1]
    shared_layer_one = layers.Dense(channel // ratio, activation="relu", use_bias=True)
    shared_layer_two = layers.Dense(channel, use_bias=True)

    avg_pool = layers.GlobalAveragePooling2D()(input_feature)
    avg_pool = shared_layer_two(shared_layer_one(avg_pool))

    max_pool = layers.GlobalMaxPooling2D()(input_feature)
    max_pool = shared_layer_two(shared_layer_one(max_pool))

    cbam_feature = layers.Add()([avg_pool, max_pool])
    cbam_feature = layers.Activation("sigmoid")(cbam_feature)
    return layers.Reshape((1, 1, channel))(cbam_feature)


def spatial_attention_mask(input_feature):
    concat = ChannelPool()(input_feature)
    return layers.Conv2D(1, kernel_size=7, padding="same", activation="sigmoid", name="spatial_conv")(concat)


def cbam_block(x):
    ch_mask = channel_attention_mask(x)
    ch_out = layers.Multiply()([x, ch_mask])
    sp_mask = spatial_attention_mask(ch_out)
    sp_out = layers.Multiply()([ch_out, sp_mask])
    return layers.Add()([x, sp_out])


def icbam_block(x):
    ch_mask = channel_attention_mask(x)
    ch_out = layers.Multiply()([x, ch_mask])
    sp_mask = spatial_attention_mask(x)
    sp_out = layers.Multiply()([x, sp_mask])
    fusion = layers.Add()([ch_out, sp_out])
    return layers.Add()([x, fusion])


# ── LE-CBAM ───────────────────────────────────────────────────────────────────
def efficient_channel_attention(x):
    channel = x.shape[-1]
    avg_pool = layers.GlobalAveragePooling2D()(x)
    avg_pool = layers.Reshape((1, 1, channel))(avg_pool)
    scale = layers.Conv2D(filters=channel, kernel_size=1, activation="sigmoid", padding="same")(avg_pool)
    return layers.Multiply()([x, scale])


def efficient_spatial_attention(x):
    avg_pool = layers.Lambda(lambda t: K.mean(t, axis=-1, keepdims=True))(x)
    max_pool = layers.Lambda(lambda t: K.max(t, axis=-1, keepdims=True))(x)
    concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    scale = layers.Conv2D(1, kernel_size=3, padding="same", activation="sigmoid")(concat)
    return layers.Multiply()([x, scale])


def le_cbam_block(x):
    x = efficient_channel_attention(x)
    x = efficient_spatial_attention(x)
    return x


# ── MSCA-CBAM ─────────────────────────────────────────────────────────────────
def context_channel_attention(x, ratio: int = 8):
    channel = x.shape[-1]
    context = layers.GlobalAveragePooling2D()(x)
    context = layers.Dense(128, activation="relu")(context)
    context = layers.Dense(channel, activation="sigmoid")(context)
    context = layers.Reshape((1, 1, channel))(context)
    return layers.Multiply()([x, context])


def multi_scale_spatial_attention(x):
    avg_pool = layers.Lambda(lambda t: K.mean(t, axis=-1, keepdims=True))(x)
    max_pool = layers.Lambda(lambda t: K.max(t, axis=-1, keepdims=True))(x)
    concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    conv3 = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(concat)
    conv5 = layers.Conv2D(1, 5, padding="same", activation="sigmoid")(concat)
    conv7 = layers.Conv2D(1, 7, padding="same", activation="sigmoid")(concat)
    scale = layers.Add()([conv3, conv5, conv7])
    return layers.Multiply()([x, scale])


def msca_cbam_block(x):
    x = context_channel_attention(x)
    x = multi_scale_spatial_attention(x)
    return x


# ── Centralized custom-objects map for tf.keras.models.load_model ─────────────
CUSTOM_OBJECTS = {
    "ChannelPool": ChannelPool,
    "channel_attention_mask": channel_attention_mask,
    "spatial_attention_mask": spatial_attention_mask,
    "cbam_block": cbam_block,
    "icbam_block": icbam_block,
    "efficient_channel_attention": efficient_channel_attention,
    "efficient_spatial_attention": efficient_spatial_attention,
    "le_cbam_block": le_cbam_block,
    "context_channel_attention": context_channel_attention,
    "multi_scale_spatial_attention": multi_scale_spatial_attention,
    "msca_cbam_block": msca_cbam_block,
    "K": K,
}

# The LE-CBAM / MSCA-CBAM spatial-attention Lambda layers were authored in the
# notebook against a bare `K` name that Keras reconstructs against the __main__
# module's namespace at load time. In a fresh process __main__ has no `K`, so we
# re-inject it — otherwise those checkpoints fail to deserialize. This is why
# load_model must also be called with safe_mode=False (Lambda deserialization).
sys.modules["__main__"].__dict__.setdefault("K", K)
