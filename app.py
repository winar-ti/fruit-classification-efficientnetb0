import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Fruit Classifier", page_icon="🍎", layout="centered")

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
IMG_SIZE     = (224, 224)
WEIGHTS_PATH = "efficientnetb0_10class.weights.h5"

CLASS_NAMES = [
    "Apple Red", "Avocado", "Banana", "Carrot", "Kiwi",
    "Papaya", "Pear", "Raspberry", "Strawberry", "Tomato"
]
CLASS_EMOJI = {
    "Apple Red":"🍎", "Avocado":"🥑", "Banana":"🍌",
    "Carrot":"🥕",   "Kiwi":"🥝",    "Papaya":"🍈",
    "Pear":"🍐",     "Raspberry":"🫐","Strawberry":"🍓",
    "Tomato":"🍅"
}

# ─────────────────────────────────────────────
# LOAD MODEL
# Architecture must EXACTLY match training
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        return None

    from tensorflow.keras import Model
    from tensorflow.keras.applications import EfficientNetB0
    from tensorflow.keras.applications.efficientnet import preprocess_input
    from tensorflow.keras.layers import (
        Input, GlobalAveragePooling2D, Dense, Dropout,
        RandomFlip, RandomRotation, RandomZoom,
        RandomContrast, RandomBrightness
    )

    data_aug = tf.keras.Sequential([
        RandomFlip("horizontal"),
        RandomRotation(0.15),
        RandomZoom(0.15),
        RandomContrast(0.15),
        RandomBrightness(0.10),
    ], name="data_augmentation")

    base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    base.trainable = False

    inputs = Input(shape=(224, 224, 3))
    x = data_aug(inputs)
    x = preprocess_input(x)
    x = base(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(len(CLASS_NAMES), activation="softmax", dtype="float32")(x)

    model = Model(inputs, outputs)
    model.load_weights(WEIGHTS_PATH)
    return model

# ─────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────
def predict(model, pil_image):
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    return model.predict(arr, verbose=0)[0]

# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.title("🍎 Fruit & Vegetable Classifier")
st.caption("EfficientNetB0 · Transfer Learning + Fine-Tuning · 10 classes")
st.divider()

# Load model
model = load_model()
if model is None:
    st.error(f"❌ File not found: `{WEIGHTS_PATH}`")
    st.info("Download `efficientnetb0_10class.weights.h5` from Colab and place it in the same folder as this file.")
    st.stop()

# Upload
uploaded = st.file_uploader("Upload a fruit or vegetable image", type=["jpg","jpeg","png"])

if uploaded:
    pil_img = Image.open(uploaded)

    col_img, col_pred = st.columns([1, 1], gap="large")

    # ── Left: image ──────────────────────────
    with col_img:
        st.image(pil_img, use_container_width=True)

    # ── Right: top 3 predictions ─────────────
    with col_pred:
        with st.spinner("Predicting..."):
            probs = predict(model, pil_img)

        sorted_idx = np.argsort(probs)[::-1]
        top1_name  = CLASS_NAMES[sorted_idx[0]]
        top1_conf  = float(probs[sorted_idx[0]])
        top1_emoji = CLASS_EMOJI[top1_name]

        # Top 1 result card
        st.markdown(
            f"""
            <div style="background:#f0fdf4;border:2px solid #16a34a;
                        border-radius:14px;padding:1.2rem;text-align:center;margin-bottom:1rem;">
                <div style="font-size:2.8rem;">{top1_emoji}</div>
                <div style="font-family:sans-serif;font-size:1.6rem;
                            font-weight:700;color:#15803d;">{top1_name}</div>
                <div style="color:#4b5563;font-size:1rem;margin-top:4px;">
                    Confidence: <strong>{top1_conf*100:.1f}%</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Top 3
        st.markdown("**Top 3 Predictions**")
        medals = ["🥇", "🥈", "🥉"]
        for rank, idx in enumerate(sorted_idx[:3]):
            name  = CLASS_NAMES[idx]
            conf  = float(probs[idx])
            emoji = CLASS_EMOJI[name]
            col_a, col_b = st.columns([2, 3])
            with col_a:
                st.markdown(f"{medals[rank]} {emoji} **{name}**")
            with col_b:
                st.progress(conf, text=f"{conf*100:.1f}%")

    # ── Bar chart: all 10 classes ─────────────
    st.divider()
    st.markdown("#### Confidence for All 10 Classes")

    import plotly.graph_objects as go

    labels  = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]
    values  = [float(probs[i]) * 100 for i in range(len(CLASS_NAMES))]
    top_idx = int(sorted_idx[0])
    colors  = ["#16a34a" if i == top_idx else "#bbf7d0" for i in range(len(CLASS_NAMES))]

    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        yaxis_title="Confidence (%)",
        yaxis_range=[0, max(values) * 1.25],
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=10, b=10, l=10, r=10),
        font=dict(family="sans-serif", size=13),
        height=380,
        showlegend=False,
    )
    fig.update_xaxes(tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("⬆️ Upload an image to start.")

# Sidebar
st.sidebar.markdown("### Supported Classes")
for name in CLASS_NAMES:
    st.sidebar.markdown(f"{CLASS_EMOJI[name]} {name}")
