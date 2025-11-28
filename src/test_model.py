import os
import numpy as np
import pickle
from features import extract_features

# =======================
# Config
# =======================
DATASET_PATH = r"C:\Users\dhaarna goyal\OneDrive\Desktop\Hand_Gesture\dataset\augmented"
GESTURES = ["open_hand", "closed_hand", "thumbs_up"]
IMAGES_PER_GESTURE = 10   # Number of images to test per gesture

# Load trained model and label encoder
with open("gesture_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# =======================
# Testing
# =======================
true_labels = []
pred_labels = []

print("➡ Testing on sample images...")

for gesture in GESTURES:
    folder = os.path.join(DATASET_PATH, gesture)
    files = sorted(os.listdir(folder))[:IMAGES_PER_GESTURE]

    for file in files:
        img_path = os.path.join(folder, file)
        features = extract_features(img_path)
        if features is None:
            continue

        features = features.reshape(1, -1)
        pred_idx = model.predict(features)[0]
        pred_label = le.inverse_transform([pred_idx])[0]

        true_labels.append(gesture)
        pred_labels.append(pred_label)

        print(f"Image: {file} | True: {gesture} | Predicted: {pred_label}")

# =======================
# Summary
# =======================
from sklearn.metrics import classification_report

print("\n📊 Classification Report (on sample images):")
print(classification_report(true_labels, pred_labels, target_names=GESTURES))
