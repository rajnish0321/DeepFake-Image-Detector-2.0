import cv2
import numpy as np
from skimage.feature import hog
import joblib
import pyautogui
from features import IMAGE_SIZE, extract_hog_features
import time

# ---------- CONFIG ----------
MODEL_PATH = "hand_gesture_svm_model.pkl"
GESTURES = ["closed_hand", "open_hand", "thumbs_up"]

# Gesture → Action mapping
GESTURE_ACTIONS = {
    "closed_hand": "Volume Down",
    "open_hand": "Play/Pause",
    "thumbs_up": "Volume Up"
}

# Load trained SVM model
clf = joblib.load(MODEL_PATH)
print("Model loaded successfully!")

# ------------------ Segmentation ------------------
def simple_segmentation(img):
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0,135,85]), np.array([255,180,135]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
    return mask

# ------------------ Perform Media Action ------------------
def perform_action(gesture_name):
    action = GESTURE_ACTIONS.get(gesture_name, None)
    if action:
        if gesture_name == "closed_hand":
            pyautogui.press("volumedown")
        elif gesture_name == "open_hand":
            pyautogui.press("playpause")
        elif gesture_name == "thumbs_up":
            pyautogui.press("volumeup")
        print(f"Performed action: {gesture_name} → {action}")

# ------------------ Main Loop ------------------
cap = cv2.VideoCapture(0)

prev_gesture = None
gesture_counter = 0
STABLE_THRESHOLD = 5  # gesture must appear in consecutive frames
DELAY = 0.5            # minimum delay (seconds) between same actions
last_action_time = time.time() - DELAY

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (320, 240))
    mask = simple_segmentation(frame)
    hand = cv2.bitwise_and(frame, frame, mask=mask)
    features = extract_hog_features(hand).reshape(1, -1)
    pred = clf.predict(features)[0]
    gesture_name = GESTURES[pred]

    # Check if gesture is stable
    if gesture_name == prev_gesture:
        gesture_counter += 1
    else:
        gesture_counter = 1
        prev_gesture = gesture_name

    # Perform action if stable and delay passed
    if gesture_counter >= STABLE_THRESHOLD and (time.time() - last_action_time) >= DELAY:
        perform_action(gesture_name)
        last_action_time = time.time()
        gesture_counter = 0

    # ------------------ On-screen Indicator ------------------
    cv2.rectangle(frame, (5,5), (310, 60), (0,0,0), -1)  # semi-black overlay
    cv2.putText(frame, f"Gesture: {gesture_name}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(frame, f"Action: {GESTURE_ACTIONS[gesture_name]}", (10,55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    # Display frames
    cv2.imshow("Hand Gesture Media Control", frame)
    cv2.imshow("Hand Segmented", hand)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
