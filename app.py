# import streamlit as st
# import numpy as np
# import tensorflow as tf
# import librosa
# import pickle

# st.set_page_config(page_title="Emotion Recognition", layout="centered")

# # ---------------------------
# # Load model + artifacts
# # ---------------------------
# @st.cache_resource
# def load_model_and_artifacts():
#     model = tf.keras.models.load_model("mymodel.h5", compile=False)

#     with open("label_encoder.pkl", "rb") as f:
#         label_encoder = pickle.load(f)

#     with open("scaler.pkl", "rb") as f:
#         scaler = pickle.load(f)

#     return model, label_encoder, scaler


# model, label_encoder, scaler = load_model_and_artifacts()


# # ---------------------------
# # Feature extraction
# # ---------------------------
# def extract_features(file):
#     y, sr = librosa.load(file, sr=22050, mono=True)
#     y, _ = librosa.effects.trim(y)

#     mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
#     feat = np.mean(mfcc.T, axis=0).reshape(1, -1)

#     # Scale using saved scaler from training
#     feat_scaled = scaler.transform(feat)

#     return feat_scaled


# # ---------------------------
# # Prediction
# # ---------------------------
# def predict(file):
#     features = extract_features(file)
#     preds = model.predict(features)[0]
#     idx = np.argmax(preds)
#     label = label_encoder.inverse_transform([idx])[0]
#     return label, preds


# # ---------------------------
# # Streamlit UI
# # ---------------------------
# def main():
#     st.title("🎤 Speech Emotion Recognition (Your Personal Model)")
#     st.write("Upload a WAV file to detect its emotion.")

#     file = st.file_uploader("Upload WAV file", type=["wav"])

#     if file:
#         st.audio(file, format="audio/wav")

#         with open("temp.wav", "wb") as f:
#             f.write(file.read())

#         label, probs = predict("temp.wav")

#         st.success(f"🎭 Predicted Emotion: **{label.upper()}**")


# if __name__ == "__main__":
#     main()
# app.py (CRNN inference)
# app.py (load saved model once, predict uploaded wav)
# app.py
# app.py - Updated: matplotlib graphs (stacked vertically)
import os
import tempfile
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import streamlit as st
import soundfile as sf  # used for saving recorded data (optional)
# sounddevice import is optional (for recording) — we'll import lazily

import tensorflow as tf

# ---------- CONFIG ----------
MODEL_FILE = "mymodel_final.h5"        # fallback to mymodel.h5 if not present
SCALER_FILE = "scaler.pkl"
LABEL_ENCODER_FILE = "label_encoder.pkl"
CFG_FILE = "config.pkl"
PREDICTION_LOG = "prediction_history.csv"
TRAIN_ACC_IMG = "acc_curve.png"
TRAIN_LOSS_IMG = "loss_curve.png"

st.set_page_config(page_title="Speech Emotion Detection", layout="wide")
# minimal stylesheet
st.markdown(
    """
    <style>
      .block-container { padding-top: 1rem; }
      .center { display:flex; justify-content:center; align-items:center; }
      .big-emo { font-size: 48px; font-weight:700; color:#e6f2ff; }
      .big-label { font-size: 34px; font-weight:800; color:#bff0c5; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Load artifacts ----------
@st.cache_resource
def load_artifacts():
    # model
    model_path = None
    if os.path.exists(MODEL_FILE):
        model_path = MODEL_FILE
    elif os.path.exists("mymodel.h5"):
        model_path = "mymodel.h5"
    else:
        raise FileNotFoundError("Model file not found (mymodel_final.h5 / mymodel.h5).")

    # load model with compile=False. If this raises unusual errors, bubble out.
    model = tf.keras.models.load_model(model_path, compile=False)

    # scaler
    if not os.path.exists(SCALER_FILE):
        raise FileNotFoundError("Missing scaler.pkl.")
    scaler = pickle.load(open(SCALER_FILE, "rb"))

    # label encoder
    if not os.path.exists(LABEL_ENCODER_FILE):
        raise FileNotFoundError("Missing label_encoder.pkl.")
    label_encoder = pickle.load(open(LABEL_ENCODER_FILE, "rb"))

    # config
    if os.path.exists(CFG_FILE):
        cfg = pickle.load(open(CFG_FILE, "rb"))
    else:
        cfg = {"sr": 22050, "n_mfcc": 40, "hop_length": 512, "max_pad_len": 430, "channels": 1}

    return model, scaler, label_encoder, cfg


# ---------- Feature extraction ----------
def extract_features(path, cfg):
    y, sr = librosa.load(path, sr=cfg.get("sr", 22050), mono=True)
    y, _ = librosa.effects.trim(y)

    n_mfcc = cfg.get("n_mfcc", 40)
    hop = cfg.get("hop_length", 512)

    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop)
    # extra features (optional)
    d1 = librosa.feature.delta(mf)
    d2 = librosa.feature.delta(mf, order=2)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
    spec = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop)
    try:
        ton = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    except Exception:
        ton = np.zeros((6, mf.shape[1]))

    feats = np.concatenate([mf, d1, d2, chroma, spec, ton], axis=0)
    max_len = cfg.get("max_pad_len", feats.shape[1])
    if feats.shape[1] < max_len:
        feats = np.pad(feats, ((0, 0), (0, max_len - feats.shape[1])), mode="constant")
    else:
        feats = feats[:, :max_len]
    return feats, y, sr


def adapt_input_for_model(model, x_scaled, cfg):
    """
    Try to reshape x_scaled to match model.input_shape. We attempt some common layouts:
      - (1, channels, time, 1)
      - (1, time, channels, 1)
      - (1, time, 1)
      - (1, features)
    """
    inp_shape = model.input_shape  # may be tuple or list (for functional)
    if isinstance(inp_shape, list):
        inp_shape = inp_shape[0]
    # remove batch dimension if present: inp_shape like (None, 145, 430, 1)
    target_dims = list(inp_shape[1:])  # e.g. [145,430,1]
    # flatten x_scaled and try to create a shaped array
    flat = x_scaled.reshape(1, -1)
    N = flat.shape[1]

    # helper tries
    def try_shape(shape_tuple):
        try:
            arr = flat.copy().reshape(shape_tuple)
            return arr
        except Exception:
            return None

    # Common: model expected (None, channels, time, 1) or (None, time, channels, 1)
    # We'll attempt permutations that multiply to N
    from itertools import permutations

    dims = target_dims.copy()
    if 0 in dims:
        # unexpected 0, fallback to (1, N)
        return flat
    # try direct reshape to (1, *target_dims)
    attempt = try_shape((1, *target_dims))
    if attempt is not None:
        return attempt

    # try permutations of target dims
    for perm in set(permutations(dims)):
        attempt = try_shape((1, *perm))
        if attempt is not None:
            return attempt

    # if none worked, still return flattened (1, N) and hope model adapts
    return flat


def prepare_input(feats, scaler, cfg):
    x = feats.reshape(1, -1)
    x_scaled = scaler.transform(x)
    return x_scaled


# ---------- Prediction ----------
def predict_file(file_path, model, scaler, le, cfg):
    feats, y, sr = extract_features(file_path, cfg)
    x_scaled = prepare_input(feats, scaler, cfg)
    x_in = adapt_input_for_model(model, x_scaled, cfg)
    preds = model.predict(x_in, verbose=0)[0]
    idx = int(np.argmax(preds))
    label = le.inverse_transform([idx])[0]
    probs = {lab: float(p) for lab, p in zip(le.classes_, preds)}
    topk = sorted(probs.items(), key=lambda z: z[1], reverse=True)
    return label, probs, topk, y, sr


# ---------- Plots (small stacked) ----------
def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(8, 1.8))
    t = np.linspace(0, len(y) / sr, num=len(y))
    ax.plot(t, y, linewidth=0.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")
    fig.tight_layout()
    return fig


def plot_mel(y, sr):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    S_db = librosa.power_to_db(S, ref=np.max)
    fig, ax = plt.subplots(figsize=(8, 2.6))
    img = ax.imshow(S_db, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mel bin")
    ax.set_title("Mel-spectrogram (dB)")
    fig.colorbar(img, ax=ax, format="%+2.f dB", fraction=0.03, pad=0.02)
    fig.tight_layout()
    return fig


def plot_probs_bar(probs):
    emotions = list(probs.keys())
    values = [probs[e] for e in emotions]
    fig, ax = plt.subplots(figsize=(8, 2.2))
    bars = ax.bar(emotions, values, color="#69b3ff")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title("Class probabilities")
    ax.set_xticklabels(emotions, rotation=45, ha="right", fontsize=9)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    return fig


# ---------- Prediction logging ----------
def log_prediction(file_name, source, label, top_prob):
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "file_name": file_name,
        "source": source,
        "predicted_emotion": label,
        "top_prob": round(float(top_prob), 4),
    }
    df_row = pd.DataFrame([row])
    if os.path.exists(PREDICTION_LOG):
        df_row.to_csv(PREDICTION_LOG, mode="a", header=False, index=False)
    else:
        df_row.to_csv(PREDICTION_LOG, mode="w", header=True, index=False)


@st.cache_data
def load_history():
    if not os.path.exists(PREDICTION_LOG):
        return pd.DataFrame(columns=["timestamp", "file_name", "source", "predicted_emotion", "top_prob"])
    return pd.read_csv(PREDICTION_LOG)


# ---------- Emoji map ----------
EMOJI = {
    "angry": "😠",
    "calm": "😌",
    "disgust": "🤢",
    "fearful": "😨",
    "happy": "😄",
    "neutral": "😐",
    "sad": "😢",
    "surprised": "😲",
}


# ---------- UI ----------
def main():
    st.title("Speech Emotion Detection")
    st.write("Upload audio or record from microphone and get quick emotion prediction with clear graphs below.")

    # load artifacts (guard errors)
    try:
        model, scaler, le, cfg = load_artifacts()
    except Exception as e:
        st.error(f"Error loading model/artifacts: {e}")
        st.stop()

    tabs = st.tabs(["Home", "Compare Audios", "History", "Graphs"])
    tab_home, tab_compare, tab_history, tab_graphs = tabs

    # HOME
    with tab_home:
        st.header("Upload a WAV file or record from microphone")

        uploaded = st.file_uploader("Choose a WAV file", type=["wav"])
        st.markdown("---")
        # recording controls
        rcol1, rcol2, rcol3 = st.columns([1, 1, 1])
        with rcol1:
            duration = st.number_input("Duration (s)", min_value=1, max_value=10, value=3)
        with rcol2:
            sample_rate = st.selectbox("Sample rate", options=[16000, 22050, 44100], index=1)
        with rcol3:
            record_btn = st.button("Record & Analyze")

        # Check if sounddevice available
        try:
            import sounddevice as sd

            sd_available = True
        except Exception:
            sd_available = False

        if uploaded is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tmp.write(uploaded.read())
            tmp.close()
            path = tmp.name

            st.audio(uploaded, format="audio/wav")

            with st.spinner("Analyzing..."):
                try:
                    label, probs, topk, y, sr = predict_file(path, model, scaler, le, cfg)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    return

            log_prediction(uploaded.name, "upload", label, topk[0][1])
            load_history.clear()

            # big centered display with emoji
            emo_emoji = EMOJI.get(label, "")
            st.markdown("<div class='center'>", unsafe_allow_html=True)
            st.markdown(f"<div class='big-emo'>{emo_emoji}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='center'><span class='big-label'>{label.upper()}</span></div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("### Waveform")
            st.pyplot(plot_waveform(y, sr), use_container_width=True)

            st.markdown("### Mel-spectrogram")
            st.pyplot(plot_mel(y, sr), use_container_width=True)

            st.markdown("### Class probabilities")
            st.pyplot(plot_probs_bar(probs), use_container_width=True)

            try:
                os.remove(path)
            except Exception:
                pass

        # handle recording
        if record_btn:
            if not sd_available:
                st.error("Recording libraries not installed. Install `sounddevice` and `soundfile` to enable recording.")
            else:
                st.info("Recording...")
                try:
                    rec = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
                    sd.wait()
                    tmpf = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                    sf.write(tmpf.name, rec, samplerate=sample_rate)
                    tmpf.close()
                    st.audio(open(tmpf.name, "rb").read(), format="audio/wav")
                    with st.spinner("Analyzing..."):
                        label, probs, topk, y, sr = predict_file(tmpf.name, model, scaler, le, cfg)

                    log_prediction("microphone.wav", "mic", label, topk[0][1])
                    load_history.clear()

                    emo_emoji = EMOJI.get(label, "")
                    st.markdown("<div class='center'>", unsafe_allow_html=True)
                    st.markdown(f"<div class='big-emo'>{emo_emoji}</div>", unsafe_allow_html=True)
                    st.markdown(f"<div class='center'><span class='big-label'>{label.upper()}</span></div>", unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                    st.markdown("### Waveform")
                    st.pyplot(plot_waveform(y, sr), use_container_width=True)

                    st.markdown("### Mel-spectrogram")
                    st.pyplot(plot_mel(y, sr), use_container_width=True)

                    st.markdown("### Class probabilities")
                    st.pyplot(plot_probs_bar(probs), use_container_width=True)

                    try:
                        os.remove(tmpf.name)
                    except Exception:
                        pass
                except Exception as e:
                    st.error(f"Recording/analysis failed: {e}")

    # COMPARE
    with tab_compare:
        st.header("Compare two audios")
        c1, c2 = st.columns(2)

        with c1:
            up_a = st.file_uploader("Upload Audio A (WAV)", type=["wav"], key="a")
            if up_a:
                t = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                t.write(up_a.read()); t.close()
                st.audio(up_a, format="audio/wav")
                la, pa, topa, ya, sra = predict_file(t.name, model, scaler, le, cfg)
                st.markdown(f"**A predicted:** {EMOJI.get(la,'')}  **{la.upper()}** {topa[0][1]:.3f}")
                st.pyplot(plot_waveform(ya, sra), use_container_width=True)
                st.pyplot(plot_mel(ya, sra), use_container_width=True)
                st.pyplot(plot_probs_bar(pa), use_container_width=True)
                log_prediction(up_a.name, "compare-A", la, topa[0][1])
                load_history.clear()
                try: os.remove(t.name)
                except: pass

        with c2:
            up_b = st.file_uploader("Upload Audio B (WAV)", type=["wav"], key="b")
            if up_b:
                t = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                t.write(up_b.read()); t.close()
                st.audio(up_b, format="audio/wav")
                lb, pb, topb, yb, srb = predict_file(t.name, model, scaler, le, cfg)
                st.markdown(f"**B predicted:** {EMOJI.get(lb,'')}  **{lb.upper()}** {topb[0][1]:.3f}")
                st.pyplot(plot_waveform(yb, srb), use_container_width=True)
                st.pyplot(plot_mel(yb, srb), use_container_width=True)
                st.pyplot(plot_probs_bar(pb), use_container_width=True)
                log_prediction(up_b.name, "compare-B", lb, topb[0][1])
                load_history.clear()
                try: os.remove(t.name)
                except: pass

    # HISTORY
    with tab_history:
        st.header("Prediction history")
        df = load_history()
        if df.empty:
            st.info("No history yet (use Home/Compare to make predictions).")
        else:
            st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True, height=350)
            st.markdown("### Predicted emotion counts")
            counts = df["predicted_emotion"].value_counts().reset_index()
            counts.columns = ["emotion", "count"]
            fig, ax = plt.subplots(figsize=(6, 3.0))
            ax.bar(counts["emotion"], counts["count"], color="#8ecae6")
            ax.set_ylabel("Count")
            ax.set_title("Predicted emotion counts")
            ax.set_xticklabels(counts["emotion"], rotation=45, ha="right")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            if st.button("Clear history"):
                try:
                    os.remove(PREDICTION_LOG)
                    load_history.clear()
                    st.experimental_rerun()
                except Exception:
                    st.error("Failed to clear history")

    # GRAPHS
    with tab_graphs:
        st.header("Training & Model Graphs")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Accuracy curve")
            if os.path.exists(TRAIN_ACC_IMG):
                st.image(TRAIN_ACC_IMG, use_column_width=True)
            else:
                st.info("acc_curve.png not found")
        with col2:
            st.subheader("Loss curve")
            if os.path.exists(TRAIN_LOSS_IMG):
                st.image(TRAIN_LOSS_IMG, use_column_width=True)
            else:
                st.info("loss_curve.png not found")


if __name__ == "__main__":
    main()
