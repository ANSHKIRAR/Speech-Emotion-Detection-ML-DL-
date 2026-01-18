# evaluate.py  (corrected)
import os
import numpy as np
import librosa
import pickle
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

DATASET_DIR = "dataset"
SR = 22050
N_MFCC = 40
HOP = 512

# --- load model + artifacts saved by train.py ---
model = tf.keras.models.load_model("mymodel.h5", compile=False)
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# load config saved in train.py (contains channels and max_pad_len)
cfg = pickle.load(open("config.pkl", "rb"))
CHANNELS = cfg.get("channels")
MAX_PAD_LEN = cfg.get("max_pad_len")

print("Loaded config:", cfg)
print("Model input expects:", model.input_shape)  # for debugging

def extract_full_features(path):
    y, sr = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=HOP)
    specc = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=HOP)
    try:
        ton = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    except Exception:
        ton = np.zeros((6, mfcc.shape[1]))

    # pad/truncate to MAX_PAD_LEN (same as training)
    def pad(x):
        if x.shape[1] < MAX_PAD_LEN:
            return np.pad(x, ((0,0),(0, MAX_PAD_LEN - x.shape[1])), mode="constant")
        else:
            return x[:, :MAX_PAD_LEN]

    mfcc = pad(mfcc)
    delta = pad(delta)
    delta2 = pad(delta2)
    chroma = pad(chroma)
    specc = pad(specc)
    ton = pad(ton)

    stacked = np.concatenate([mfcc, delta, delta2, chroma, specc, ton], axis=0)
    return stacked.flatten()

# gather dataset file list and labels
file_paths = []
labels = []
for label in sorted(os.listdir(DATASET_DIR)):
    folder = os.path.join(DATASET_DIR, label)
    if not os.path.isdir(folder):
        continue
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith(".wav"):
            continue
        file_paths.append(os.path.join(folder, f))
        labels.append(label)

print("Evaluating files:", len(file_paths), "classes:", sorted(set(labels)))

# extract features
X = []
y_true = []
for p, lab in tqdm(zip(file_paths, labels), total=len(file_paths), desc="Extracting"):
    try:
        feat = extract_full_features(p)
        X.append(feat)
        y_true.append(lab)
    except Exception as e:
        print("skipping", p, e)

X = np.array(X)
y_true = np.array(y_true)
y_true_enc = label_encoder.transform(y_true)

# scale then reshape to model input
X_scaled = scaler.transform(X)   # shape (n_samples, channels*frames)

# reshape back to (n, channels, frames, 1)
n = X_scaled.shape[0]
expected_flat = CHANNELS * MAX_PAD_LEN
if X_scaled.shape[1] != expected_flat:
    raise ValueError(f"Feature length mismatch: got {X_scaled.shape[1]} expected {expected_flat} "
                     f"(channels*frames). Check config.pkl and MAX_PAD_LEN.")

X_reshaped = X_scaled.reshape(n, CHANNELS, MAX_PAD_LEN, 1)

print("Final input shape for model.predict():", X_reshaped.shape)

# predict
pred_probs = model.predict(X_reshaped, verbose=0)
y_pred = np.argmax(pred_probs, axis=1)

# results
print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_true_enc, y_pred))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_true_enc, y_pred, target_names=label_encoder.classes_, zero_division=0))

# print some sample misclassifications
mis = np.where(y_pred != y_true_enc)[0]
print(f"\nFound {len(mis)} misclassifications, showing up to 10:")
for i in mis[:10]:
    probs = np.round(pred_probs[i], 4).tolist()
    print(os.path.basename(file_paths[i]), " true=", label_encoder.inverse_transform([y_true_enc[i]])[0],
          " pred=", label_encoder.inverse_transform([y_pred[i]])[0], " probs=", probs)
