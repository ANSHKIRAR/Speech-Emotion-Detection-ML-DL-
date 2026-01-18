# import os
# import numpy as np
# import librosa
# import pickle
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.utils.class_weight import compute_class_weight
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Dropout
# from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# DATASET_DIR = "dataset"

# # -----------------------------
# # Load dataset
# # -----------------------------
# paths = []
# labels = []

# for emotion in os.listdir(DATASET_DIR):
#     emotion_dir = os.path.join(DATASET_DIR, emotion)
#     if not os.path.isdir(emotion_dir):
#         continue

#     for file in os.listdir(emotion_dir):
#         if file.endswith(".wav"):
#             paths.append(os.path.join(emotion_dir, file))
#             labels.append(emotion)

# print("Total samples:", len(paths))

# # -----------------------------
# # Extract MFCC features
# # -----------------------------
# X = []
# for p in paths:
#     y, sr = librosa.load(p, sr=22050, mono=True)
#     y, _ = librosa.effects.trim(y)
#     mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
#     X.append(np.mean(mfcc.T, axis=0))

# X = np.array(X)

# # -----------------------------
# # Encode labels & compute class weights
# # -----------------------------
# le = LabelEncoder()
# y = le.fit_transform(labels)

# class_weights = compute_class_weight(class_weight="balanced",
#                                      classes=np.unique(y),
#                                      y=y)
# class_weights = dict(enumerate(class_weights))

# # -----------------------------
# # Scale features
# # -----------------------------
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # Save scaler
# with open("scaler.pkl", "wb") as f:
#     pickle.dump(scaler, f)

# # Save label encoder
# with open("label_encoder.pkl", "wb") as f:
#     pickle.dump(le, f)

# # -----------------------------
# # Build model
# # -----------------------------
# model = Sequential([
#     Dense(256, activation="relu", input_shape=(40,)),
#     Dropout(0.3),
#     Dense(128, activation="relu"),
#     Dropout(0.3),
#     Dense(len(le.classes_), activation="softmax")
# ])

# model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# # -----------------------------
# # Training with callbacks
# # -----------------------------
# es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
# mc = ModelCheckpoint("mymodel.h5", monitor="val_accuracy", save_best_only=True)

# history = model.fit(
#     X_scaled,
#     y,
#     validation_split=0.2,
#     epochs=80,
#     batch_size=32,
#     callbacks=[es, mc],
#     class_weight=class_weights,
#     verbose=1
# )

# print("Training completed. Model saved as mymodel.h5")
# train.py  -- CRNN + richer features + augmentation + speaker-aware split
# train.py
# train.py
"""
Robust CRNN training pipeline for emotion recognition from RAVDESS-style dataset.
Expect: dataset/<emotion>/*.wav

Outputs:
 - mymodel.h5
 - scaler.pkl
 - label_encoder.pkl
 - config.pkl
 - training_log.csv
 - acc_curve.png, loss_curve.png

Features: MFCC(40) + delta + delta2 + chroma + spectral_contrast + tonnetz
Augmentations: per-emotion pitch/time/noise + SpecAugment
Model: Conv2D blocks -> BiLSTM -> Dense head
"""

import os
import sys
import time
import random
import pickle
import math
from pathlib import Path
from collections import Counter

import numpy as np
import librosa
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, MaxPooling2D, Dropout,
                                     Reshape, Bidirectional, LSTM, Dense, GlobalAveragePooling2D)
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger, ReduceLROnPlateau
import matplotlib.pyplot as plt

# ------------------ USER TUNABLE CONFIG ------------------
DATASET_DIR = "dataset"         # must contain subfolders per emotion
CACHE_FEAT = True               # cache extracted features to disk (faster retrain)
CACHE_FILE = "features_cache.npz"
DEBUG_QUICK = False             # set True to run a quick short debugging/train (faster)
SR = 22050
N_MFCC = 40
HOP = 512
MAX_PAD_LEN = 430               # frames to pad/truncate to (match evaluate.py)
BATCH_SIZE = 32
EPOCHS = 60
AUG_PER_SAMPLE = 1              # baseline augmentations (emotion-specific extras added)
RANDOM_SEED = 42
USE_FOCAL_LOSS = False          # optional; toggle if class weights not enough
FINE_TUNE_CLASSWEIGHT = {"sad": 1.4, "surprised": 1.2}  # optional multipliers
TEST_SIZE = 0.2
VAL_STRATIFY = True             # stratify split by labels
VERBOSE = 1

if DEBUG_QUICK:
    MAX_PAD_LEN = 216
    EPOCHS = 10
    AUG_PER_SAMPLE = 0
    BATCH_SIZE = 16

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ------------------ UTIL: audio & features ------------------
def load_audio(path, sr=SR):
    y, _sr = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y)
    return y

def extract_features_matrix(y, sr=SR, n_mfcc=N_MFCC, hop_length=HOP):
    """Return concatenated feature matrix (channels, frames)."""
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    d1 = librosa.feature.delta(mf)
    d2 = librosa.feature.delta(mf, order=2)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop_length)
    specc = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop_length)
    try:
        ton = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    except Exception:
        ton = np.zeros((6, mf.shape[1]))
    feats = np.concatenate([mf, d1, d2, chroma, specc, ton], axis=0)
    return feats

def pad_truncate(feat, max_len=MAX_PAD_LEN):
    t = feat.shape[1]
    if t < max_len:
        pad = max_len - t
        feat = np.pad(feat, ((0,0),(0,pad)), mode='constant')
    else:
        feat = feat[:, :max_len]
    return feat

# ------------------ AUGMENTATIONS ------------------
def add_noise(y, noise_factor=0.005):
    return y + noise_factor * np.random.randn(len(y))

def time_stretch_safe(y, rate):
    try:
        return librosa.effects.time_stretch(y, rate)
    except Exception:
        return y

def pitch_shift_safe(y, sr, steps):
    try:
        return librosa.effects.pitch_shift(y, sr, steps)
    except Exception:
        return y

def spec_augment(feat, num_mask_time=2, max_mask_time=30, num_mask_freq=2, max_mask_freq=8):
    f, t = feat.shape
    feat_aug = feat.copy()
    for _ in range(num_mask_time):
        if t<=1: break
        t0 = np.random.randint(0, max(1, t-1))
        w = np.random.randint(1, max(1, max_mask_time))
        feat_aug[:, t0:t0+w] = 0
    for _ in range(num_mask_freq):
        if f<=1: break
        f0 = np.random.randint(0, max(1, f-1))
        w = np.random.randint(1, max(1, max_mask_freq))
        feat_aug[f0:f0+w, :] = 0
    return feat_aug

def augment_for_emotion(y, sr, emotion):
    r = np.random.rand()
    if emotion == "sad":
        y1 = pitch_shift_safe(y, sr, steps=-np.random.uniform(1.0, 3.0))
        y2 = time_stretch_safe(y1, np.random.uniform(0.85, 0.96))
        return add_noise(y2, noise_factor=np.random.uniform(0.001, 0.003))
    if emotion == "happy":
        y1 = pitch_shift_safe(y, sr, steps=np.random.uniform(0.5, 2.0))
        y2 = time_stretch_safe(y1, np.random.uniform(1.02, 1.12))
        return add_noise(y2, noise_factor=np.random.uniform(0.001, 0.006))
    if emotion == "angry":
        y1 = pitch_shift_safe(y, sr, steps=np.random.uniform(0.5, 2.5))
        y2 = time_stretch_safe(y1, np.random.uniform(0.98, 1.1))
        return add_noise(y2, noise_factor=np.random.uniform(0.003, 0.01))
    if emotion == "fearful":
        y1 = pitch_shift_safe(y, sr, steps=np.random.uniform(0.5, 1.5))
        y2 = time_stretch_safe(y1, np.random.choice([0.95, 1.05]))
        return add_noise(y2, noise_factor=np.random.uniform(0.002, 0.006))
    if emotion == "disgust":
        y1 = pitch_shift_safe(y, sr, steps=np.random.uniform(-0.5, 1.0))
        y2 = add_noise(y1, noise_factor=np.random.uniform(0.003, 0.01))
        return time_stretch_safe(y2, np.random.uniform(0.98, 1.02))
    if emotion == "calm":
        if r < 0.5:
            return time_stretch_safe(y, np.random.uniform(0.96, 1.05))
        else:
            return add_noise(y, noise_factor=np.random.uniform(0.0005, 0.002))
    if emotion == "neutral":
        return add_noise(y, noise_factor=np.random.uniform(0.0005, 0.003))
    if emotion == "surprised":
        y1 = pitch_shift_safe(y, sr, steps=np.random.uniform(0.5, 2.5))
        return time_stretch_safe(y1, np.random.uniform(1.02, 1.2))
    return y

# ------------------ FOCAL LOSS (optional) ------------------
def focal_loss(gamma=2., alpha=0.25):
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_true_oh = tf.one_hot(y_true, depth=tf.shape(y_pred)[-1])
        p_t = tf.reduce_sum(y_true_oh * y_pred, axis=-1)
        alpha_factor = alpha
        loss = - alpha_factor * tf.pow(1. - p_t, gamma) * tf.math.log(tf.clip_by_value(p_t, 1e-8, 1.0))
        return loss
    return loss_fn

# ------------------ Dataset validation & file listing ------------------
def validate_dataset_structure(root):
    if not os.path.exists(root):
        raise FileNotFoundError(f"Dataset folder '{root}' not found.")
    classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    if len(classes) < 2:
        raise ValueError("Expect at least two emotion subfolders in dataset/. Found: " + ", ".join(classes))
    counts = {}
    for c in classes:
        files = [f for f in os.listdir(os.path.join(root,c)) if f.lower().endswith(".wav")]
        counts[c] = len(files)
    print("Detected classes and counts:", counts)
    return classes, counts

# ------------------ Feature extraction + optional cache ------------------
def build_or_load_features(dataset_dir, classes):
    # If cache exists and CACHE_FEAT True, load; otherwise extract & optionally save
    if CACHE_FEAT and os.path.exists(CACHE_FILE):
        print("Loading cached features from", CACHE_FILE)
        d = np.load(CACHE_FILE, allow_pickle=True)
        X = d["X"]
        y = d["y"]
        files = d["files"].tolist()
        return X, y, files
    X_list = []
    y_list = []
    files = []
    print("Extracting features for all files (this can take time)...")
    for cls in classes:
        folder = os.path.join(dataset_dir, cls)
        wavs = sorted([f for f in os.listdir(folder) if f.lower().endswith(".wav")])
        for w in tqdm(wavs, desc=f"Feat {cls}", leave=False):
            p = os.path.join(folder, w)
            try:
                ywave = load_audio(p)
                feat = extract_features_matrix(ywave)
                feat = pad_truncate(feat)
                X_list.append(feat)
                y_list.append(cls)
                files.append(p)
                # baseline augmentations
                for _ in range(AUG_PER_SAMPLE):
                    y_aug = augment_for_emotion(ywave, SR, cls)
                    feat_aug = extract_features_matrix(y_aug)
                    feat_aug = pad_truncate(feat_aug)
                    # sometimes apply spec augment
                    if np.random.rand() < 0.4:
                        feat_aug = spec_augment(feat_aug, num_mask_time=2, max_mask_time=40, num_mask_freq=2, max_mask_freq=10)
                    X_list.append(feat_aug)
                    y_list.append(cls)
                    files.append(p + "|aug")
                # emotion-specific extras: upsample some classes
                extras = 0
                if cls == "sad":
                    extras = 2
                if cls == "surprised":
                    extras = 1
                for _ in range(extras):
                    y_aug = augment_for_emotion(ywave, SR, cls)
                    feat_aug = pad_truncate(extract_features_matrix(y_aug))
                    if np.random.rand() < 0.5:
                        feat_aug = spec_augment(feat_aug)
                    X_list.append(feat_aug)
                    y_list.append(cls)
                    files.append(p + "|aug2")
            except Exception as e:
                print("skip", p, e)
    X = np.array(X_list)   # shape (N, channels, frames)
    y = np.array(y_list)
    if CACHE_FEAT:
        print("Caching features to", CACHE_FILE)
        np.savez_compressed(CACHE_FILE, X=X, y=y, files=np.array(files, dtype=object))
    return X, y, files

# ------------------ Prepare data: encode, scale, reshape ------------------
def prepare_data(X, y):
    ns, ch, fr = X.shape
    # flatten for scaler
    X_flat = X.reshape(ns, -1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)
    # reshape
    X_final = X_scaled.reshape(ns, ch, fr, 1)
    # encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    # save scaler + encoder + config
    with open("scaler.pkl","wb") as f:
        pickle.dump(scaler, f)
    with open("label_encoder.pkl","wb") as f:
        pickle.dump(le, f)
    cfg = {"sr": SR, "n_mfcc": N_MFCC, "hop_length": HOP, "max_pad_len": MAX_PAD_LEN, "channels": ch}
    with open("config.pkl","wb") as f:
        pickle.dump(cfg, f)
    print("Saved scaler.pkl, label_encoder.pkl, config.pkl")
    return X_final, y_enc, le, scaler, cfg

# ------------------ Build CRNN model ------------------
def build_crnn(input_shape, n_classes):
    inp = Input(shape=input_shape)
    x = Conv2D(32, (3,3), activation='relu', padding='same')(inp)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.2)(x)

    x = Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.25)(x)

    x = Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.3)(x)

    # reshape to (time_steps, features) for LSTM
    shape = K.int_shape(x)
    # shape = (batch, freq_bins, time_steps, filters)
    freq_bins = shape[1]
    time_steps = shape[2]
    filters = shape[3]
    x = Reshape((time_steps, freq_bins * filters))(x)

    x = Bidirectional(LSTM(128, return_sequences=False))(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.45)(x)
    out = Dense(n_classes, activation='softmax')(x)

    model = Model(inputs=inp, outputs=out)
    return model

# ------------------ Main pipeline ------------------
def main():
    classes, counts = validate_dataset_structure(DATASET_DIR)
    total_files = sum(counts.values())
    print("Total raw files:", total_files)
    # quick sanity: ensure there are files
    if total_files == 0:
        print("No wav files found. Exiting.")
        sys.exit(1)

    X, y, files = build_or_load_features(DATASET_DIR, classes)

    print("Feature array shape (N, ch, frames):", X.shape)
    # show label distribution
    dist = Counter(y)
    print("Label distribution after augmentation:", dist)

    # Prepare data (encode + scale)
    X_final, y_enc, le, scaler, cfg = prepare_data(X, y)

    # compute class weights (on un-augmented label set? we use these encoded labels)
    cw = compute_class_weight(class_weight='balanced', classes=np.unique(y_enc), y=y_enc)
    class_weights = dict(enumerate(cw))
    # tweak some classes
    for lab, mult in FINE_TUNE_CLASSWEIGHT.items():
        if lab in le.classes_:
            idx = int(np.where(le.classes_ == lab)[0][0])
            class_weights[idx] = class_weights.get(idx, 1.0) * mult
    print("Class weights:", class_weights)

    # train / validation split
    if VAL_STRATIFY:
        X_train, X_val, y_train, y_val = train_test_split(X_final, y_enc, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_enc)
    else:
        X_train, X_val, y_train, y_val = train_test_split(X_final, y_enc, test_size=TEST_SIZE, random_state=RANDOM_SEED)

    print("Train shape:", X_train.shape, "Val shape:", X_val.shape)
    n_classes = len(le.classes_)
    model = build_crnn(X_train.shape[1:], n_classes)

    # compile
    if USE_FOCAL_LOSS:
        model.compile(optimizer='adam', loss=focal_loss(gamma=2.0, alpha=0.25), metrics=['accuracy'])
    else:
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    model.summary()

    # callbacks
    ckpt = ModelCheckpoint("mymodel.h5", monitor="val_accuracy", save_best_only=True, verbose=1)
    es = EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True, verbose=1)
    csvlog = CSVLogger("training_log.csv")
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, verbose=1, min_lr=1e-6)

    # train
    history = model.fit(X_train, y_train,
                        validation_data=(X_val, y_val),
                        epochs=EPOCHS,
                        batch_size=BATCH_SIZE,
                        callbacks=[ckpt, es, csvlog, reduce_lr],
                        class_weight=class_weights,
                        verbose=VERBOSE)

    # save final artifacts & plots
    # (mymodel.h5 will already be saved by checkpoint if improved)
    model.save("mymodel_final.h5")
    print("Saved mymodel_final.h5 (final). Best checkpoint saved to mymodel.h5")

    # plots
    try:
        plt.figure(figsize=(8,4))
        plt.plot(history.history['loss'], label='train_loss')
        plt.plot(history.history['val_loss'], label='val_loss')
        plt.legend(); plt.title('Loss'); plt.savefig('loss_curve.png'); plt.close()

        plt.figure(figsize=(8,4))
        plt.plot(history.history['accuracy'], label='train_acc')
        plt.plot(history.history['val_accuracy'], label='val_acc')
        plt.legend(); plt.title('Accuracy'); plt.savefig('acc_curve.png'); plt.close()
        print("Saved loss_curve.png and acc_curve.png")
    except Exception as e:
        print("Plot saving error:", e)

    print("Training finished. Artifacts: mymodel.h5, mymodel_final.h5, scaler.pkl, label_encoder.pkl, config.pkl")

if __name__ == "__main__":
    main()
