import cv2
import os
import numpy as np

# ---------- CONFIG ----------
PROJECT_DIR = r"C:\Users\dhaarna goyal\OneDrive\Desktop\Hand_Gesture"
FRAMES_DIR = os.path.join(PROJECT_DIR, "dataset", "frames")
SEGMENTED_DIR = os.path.join(PROJECT_DIR, "dataset", "segmented")
MASKS_DIR = os.path.join(PROJECT_DIR, "dataset", "masks")
GESTURES = ["closed_hand", "open_hand", "thumbs_up"]

# Create directories if they don't exist
for base in (SEGMENTED_DIR, MASKS_DIR):
    os.makedirs(base, exist_ok=True)
    for g in GESTURES:
        os.makedirs(os.path.join(base, g), exist_ok=True)

# ------------------ Functions ------------------

def simple_segmentation(img):
    """Simple segmentation using color thresholding in YCrCb"""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0,135,85]), np.array([255,180,135]))
    
    # Clean small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
    return mask

def save_outputs(img, mask, out_rgb_path, out_mask_path):
    mask_u8 = (mask > 0).astype('uint8') * 255
    segmented_rgb = cv2.bitwise_and(img, img, mask=mask_u8)
    cv2.imwrite(out_rgb_path, segmented_rgb)
    cv2.imwrite(out_mask_path, mask_u8)

def process_gesture(gesture):
    in_folder = os.path.join(FRAMES_DIR, gesture)
    out_seg_folder = os.path.join(SEGMENTED_DIR, gesture)
    out_mask_folder = os.path.join(MASKS_DIR, gesture)

    files = sorted([f for f in os.listdir(in_folder) if f.lower().endswith((".jpg",".png",".jpeg"))])
    total = len(files)
    print(f"\n▶ Processing {gesture}: {total} files")

    for i, fname in enumerate(files, 1):
        img = cv2.imread(os.path.join(in_folder, fname))
        if img is None: continue

        mask = simple_segmentation(img)
        save_outputs(img, mask, os.path.join(out_seg_folder, fname), os.path.join(out_mask_folder, fname))

        if i % 20 == 0 or i == total:
            print(f"  [{i}/{total}] saved")

    print(f"✔ Finished {gesture}")

def main():
    for g in GESTURES:
        process_gesture(g)
    print("\n🎯 Segmentation completed for all gestures.")

if __name__ == "__main__":
    main()
