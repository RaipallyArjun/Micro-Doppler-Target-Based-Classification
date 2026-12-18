import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import tensorflow as tf
from pathlib import Path

MODEL_PATH = Path("models/real_radar_cnn.keras")
SAMPLES_PATH = Path("data/samples/real_radar_samples.npz")
LABELS = {0: "Bird", 1: "Drone"}

st.set_page_config(page_title="Micro-Doppler Target Classification", layout="wide")
st.title("24 GHz Micro-Doppler Radar Target Classification")
st.caption("Real-world Bird vs. Drone classification using the MathWorks 24 GHz FMCW radar dataset (recording-level test accuracy: 75.20%).")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_samples():
    data = np.load(SAMPLES_PATH, allow_pickle=True)
    return data["X"], data["y"], data["recording_ids"]

model = load_model()
X, y, recording_ids = load_samples()

if st.button("Pick Random Real Radar Samples"):
    st.session_state["seed"] = np.random.randint(0, 10000)

rng = np.random.default_rng(st.session_state.get("seed", 42))
bird_idx = rng.choice(np.where(y == 0)[0], size=2, replace=False)
drone_idx = rng.choice(np.where(y == 1)[0], size=2, replace=False)
selected = np.concatenate([bird_idx, drone_idx])

cols = st.columns(2)
for i, idx in enumerate(selected):
    spec = X[idx]
    true_label = LABELS[int(y[idx])]
    rec_name = str(recording_ids[idx])

    probs = model.predict(spec[np.newaxis, ...], verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = LABELS[pred_idx]
    conf = float(probs[pred_idx]) * 100.0

    with cols[i % 2]:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(spec.squeeze(), aspect="auto", origin="lower", cmap="viridis")
        ax.set_title(f"{rec_name} | True: {true_label}")
        ax.set_xlabel("Time Bins")
        ax.set_ylabel("Doppler Frequency Bins")
        st.pyplot(fig)
        plt.close(fig)

        status = "Correct" if pred_label == true_label else "Mismatch"
        st.markdown(f"**Prediction:** {pred_label} (`{conf:.1f}%`) — *{status}*")
