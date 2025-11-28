import cv2
import os
import numpy as np
import random
import shutil

# ---------- CONFIG ----------
PROJECT_DIR = r"C:\Users\dhaarna goyal\OneDrive\Desktop\Hand_Gesture"
SEGMENTED_DIR = os.path.join(PROJECT_DIR, "dataset", "segmented")
MASKS_DIR = os.path.join(PROJECT_DIR, "dataset", "masks")
AUGMENT_DIR = os.path.join(PROJECT_DIR, "dataset", "augment")
GESTURES = ["closed_hand", "open_hand", "thumbs_up"]
TARGET_COUNT = 400  # number of images per folder after augmentation

# ------------------ Setup folders ------------------
for base in [AUGMENT_DIR]:
    os.makedirs(base, exist_ok=True)
    for g in GESTURES:
        os.makedirs(os.path.join(base, g), exist_ok=True)

# ------------------ Augmentation ------------------
def horizontal_flip(img):
    return cv2.flip(img, 1)

def augment_folder(gesture):
    seg_folder = os.path.join(SEGMENTED_DIR, gesture)
    mask_folder = os.path.join(MASKS_DIR, gesture)
    out_folder = os.path.join(AUGMENT_DIR, gesture)

    seg_files = sorted([f for f in os.listdir(seg_folder) if f.lower().endswith((".jpg",".png",".jpeg"))])
    mask_files = sorted([f for f in os.listdir(mask_folder) if f.lower().endswith((".jpg",".png",".jpeg"))])

    # Make sure same number of segmented and mask images
    assert len(seg_files) == len(mask_files), f"Mismatch in {gesture} folder!"

    current_count = len(seg_files)
    all_indices = list(range(current_count))

    # Copy original images first
    for i, fname in enumerate(seg_files):
        img = cv2.imread(os.path.join(seg_folder, fname))
        mask = cv2.imread(os.path.join(mask_folder, mask_files[i]), 0)

        cv2.imwrite(os.path.join(out_folder, f"{i:03d}_orig.jpg"), img)
        cv2.imwrite(os.path.join(out_folder, f"{i:03d}_mask.jpg"), mask)

    # Now generate horizontal flip images until we reach TARGET_COUNT
    while len(os.listdir(out_folder)) // 2 < TARGET_COUNT:
        idx = random.choice(all_indices)
        img = cv2.imread(os.path.join(seg_folder, seg_files[idx]))
        mask = cv2.imread(os.path.join(mask_folder, mask_files[idx]), 0)

        img_flip = horizontal_flip(img)
        mask_flip = horizontal_flip(mask)

        # Name for flipped images
        new_idx = len(os.listdir(out_folder)) // 2
        cv2.imwrite(os.path.join(out_folder, f"{new_idx:03d}_orig.jpg"), img_flip)
        cv2.imwrite(os.path.join(out_folder, f"{new_idx:03d}_mask.jpg"), mask_flip)

    print(f"✔ {gesture}: Augmented folder ready with {TARGET_COUNT} images")

# ------------------ Main ------------------
def main():
    for g in GESTURES:
        augment_folder(g)
    print("\n🎯 Augmentation completed for all gestures.")

if __name__ == "__main__":
    main()
