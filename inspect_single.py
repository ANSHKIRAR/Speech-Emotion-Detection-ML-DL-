# inspect_single.py  (updated to match CRNN training preprocessing)
import sys, os, pickle, numpy as np, librosa
import tensorflow as tf
import matplotlib.pyplot as plt

# optional librosa.display
try:
    import librosa.display
    HAS_LIBROSA_DISPLAY = True
except Exception:
    HAS_LIBROSA_DISPLAY = False

if len(sys.argv) < 2:
    print("Usage: python inspect_single.py <path-to-wav>")
    sys.exit(1)

wav = sys.argv[1]
print("File:", wav, "exists?", os.path.exists(wav))

# load artifacts
model = tf.keras.models.load_model("mymodel.h5", compile=False)
with open("label_encoder.pkl","rb") as f: le = pickle.load(f)
with open("scaler.pkl","rb") as f: scaler = pickle.load(f)
with open("config.pkl","rb") as f: cfg = pickle.load(f)

SR = cfg.get("sr", 22050)
N_MFCC = cfg.get("n_mfcc", 40)
HOP = cfg.get("hop_length", 512)
MAX_PAD = cfg.get("max_pad_len", 430)

# audio load + trim
y, sr = librosa.load(wav, sr=SR, mono=True)
y_trim, _ = librosa.effects.trim(y)
print("orig len (s):", len(y)/sr, "trimmed len (s):", len(y_trim)/sr)

# save waveform
plt.figure(figsize=(8,3))
plt.title("Waveform (trimmed)")
plt.plot(np.linspace(0, len(y_trim)/sr, num=len(y_trim)), y_trim)
plt.xlabel("time (s)")
plt.ylabel("amplitude")
plt.tight_layout()
plt.savefig("waveform_inspect.png")
plt.close()

# mel spectrogram (visual)
S = librosa.feature.melspectrogram(y=y_trim, sr=sr, n_mels=128)
S_db = librosa.power_to_db(S, ref=np.max)
plt.figure(figsize=(10,4))
if HAS_LIBROSA_DISPLAY:
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
else:
    plt.imshow(S_db, aspect='auto', origin='lower')
    plt.colorbar()
plt.title("Mel spectrogram (dB)")
plt.tight_layout()
plt.savefig("mel_inspect.png")
plt.close()

# --- compute the SAME rich features used in training ---
# MFCC + delta + delta2 + chroma + spectral_contrast + tonnetz
mf = librosa.feature.mfcc(y=y_trim, sr=sr, n_mfcc=N_MFCC, hop_length=HOP)
d1 = librosa.feature.delta(mf)
d2 = librosa.feature.delta(mf, order=2)
chroma = librosa.feature.chroma_stft(y=y_trim, sr=sr, hop_length=HOP)
specc = librosa.feature.spectral_contrast(y=y_trim, sr=sr, hop_length=HOP)
try:
    ton = librosa.feature.tonnetz(y=librosa.effects.harmonic(y_trim), sr=sr)
except Exception:
    ton = np.zeros((6, mf.shape[1]))

feats = np.concatenate([mf, d1, d2, chroma, specc, ton], axis=0)  # shape (channels, frames)

# pad / truncate to MAX_PAD (exact same as training)
if feats.shape[1] < MAX_PAD:
    feats = np.pad(feats, ((0,0),(0, MAX_PAD - feats.shape[1])), mode='constant')
else:
    feats = feats[:, :MAX_PAD]

# flatten => scaler expects exact same flattened length as during training
x = feats.reshape(1, -1)
print("feature vector shape (flattened):", x.shape)

# transform then reshape for model input
x_s = scaler.transform(x)                # should not error now
x_final = x_s.reshape(1, feats.shape[0], MAX_PAD, 1)

# predict
preds = model.predict(x_final)[0]
for i,p in enumerate(preds):
    print(f"{i:02d} {le.classes_[i]:10s} : {p:.4f}")

idx = int(preds.argmax())
print("Predicted label:", le.classes_[idx], "index:", idx)
print("Top3:")
top3 = sorted(enumerate(preds), key=lambda x: -x[1])[:3]
for i,p in top3:
    print(f"  {le.classes_[i]:10s} : {p:.4f}")

print("Saved 'waveform_inspect.png' and 'mel_inspect.png' in current folder.")
