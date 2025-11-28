import cv2
import numpy as np
from skimage.feature import hog

# -------------------------
# 1) HOG FEATURE EXTRACTION
# -------------------------
def extract_hog_features(gray_image):
    features = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False,
        transform_sqrt=True
    )
    return features


# -------------------------
# 2) SIMPLE GLCM-LIKE TEXTURE FEATURES
# (safe version – no broken skimage functions)
# -------------------------
def extract_texture_features(gray_image):
    # Extract simple texture stats
    mean = np.mean(gray_image)
    std = np.std(gray_image)
    var = np.var(gray_image)
    min_val = np.min(gray_image)
    max_val = np.max(gray_image)

    return np.array([mean, std, var, min_val, max_val], dtype=np.float32)


# -------------------------
# 3) SIMPLE COLOR FEATURES
# -------------------------
def extract_color_features(image):
    # Convert to HSV and compute histogram
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256])

    hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])
    hist = hist / np.sum(hist)  # normalize

    return hist.astype(np.float32)


# -------------------------
# 4) MAIN FUNCTION
# -------------------------
def extract_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None

    # 🔥 FIX: Resize to avoid memory issues (very important!)
    image = cv2.resize(image, (128, 128))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Extract all features
    hog_features = extract_hog_features(gray)
    texture_features = extract_texture_features(gray)
    color_features = extract_color_features(image)

    # Combine all into a single vector
    return np.concatenate([hog_features, texture_features, color_features])


if __name__ == "__main__":
    print("Run data_prep.py instead.")
