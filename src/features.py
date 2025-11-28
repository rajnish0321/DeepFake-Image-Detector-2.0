import cv2
import os
import numpy as np
from skimage.feature import hog

# ---------- CONFIG ----------
PROJECT_DIR = r"C:\Users\dhaarna goyal\OneDrive\Desktop\Hand_Gesture"
AUGMENT_DIR = os.path.join(PROJECT_DIR, "dataset", "augment")
GESTURES = ["closed_hand", "open_hand", "thumbs_up"]

IMAGE_SIZE = (64, 64)  # resize to small size for HOG

# ------------------ Feature Extraction ------------------
def extract_hog_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMAGE_SIZE)
    features, _ = hog(gray, orientations=9, pixels_per_cell=(8,8),
                      cells_per_block=(2,2), block_norm='L2-Hys', visualize=True)
    return features

def load_dataset():
    X = []
    y = []
    for label, gesture in enumerate(GESTURES):
        folder = os.path.join(AUGMENT_DIR, gesture)
        files = sorted([f for f in os.listdir(folder) if f.lower().endswith("_orig.jpg")])
        for f in files:
            img = cv2.imread(os.path.join(folder, f))
            feat = extract_hog_features(img)
            X.append(feat)
            y.append(label)
    X = np.array(X)
    y = np.array(y)
    return X, y

if __name__ == "__main__":
    X, y = load_dataset()
    print("Feature extraction completed!")
    print("Feature matrix shape:", X.shape)
    print("Labels shape:", y.shape)
