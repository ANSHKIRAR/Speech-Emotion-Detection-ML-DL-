import os
import shutil

# Define emotion code → folder name
emotion_map = {
   "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# Path to the dataset folder containing Actor_01, Actor_02, etc.
DATASET_PATH = "raw_ravdess"

# Create the target dataset directory
TARGET_PATH = "dataset"

if not os.path.exists(TARGET_PATH):
    os.makedirs(TARGET_PATH)

# Create emotion folders inside dataset/
for emotion in emotion_map.values():
    os.makedirs(os.path.join(TARGET_PATH, emotion), exist_ok=True)

# Loop through all actor folders
for actor in os.listdir(DATASET_PATH):
    actor_path = os.path.join(DATASET_PATH, actor)
    if not os.path.isdir(actor_path):
        continue

    # Loop through audio files
    for file in os.listdir(actor_path):
        if file.endswith(".wav"):
            parts = file.split("-")
            emotion_code = parts[2]   # The 3rd part is emotion
            target_folder = emotion_map[emotion_code]

            src = os.path.join(actor_path, file)
            dst = os.path.join(TARGET_PATH, target_folder, file)

            shutil.copy(src, dst)

print("Dataset reorganized successfully!")
