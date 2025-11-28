import cv2
import os

# FIXED PROJECT DIRECTORY
PROJECT_DIR = r"C:\Users\dhaarna goyal\OneDrive\Desktop\Hand_Gesture"

RAW_VIDEO_PATH = os.path.join(PROJECT_DIR, "dataset", "raw_videos")
FRAME_SAVE_PATH = os.path.join(PROJECT_DIR, "dataset", "frames")

# Extract approx 8–10 frames per second
TARGET_FPS = 8  


def extract_frames_from_video(video_path, class_name):
    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return

    original_fps = video.get(cv2.CAP_PROP_FPS)
    frame_interval = max(int(original_fps / TARGET_FPS), 1)

    output_folder = os.path.join(FRAME_SAVE_PATH, class_name)
    os.makedirs(output_folder, exist_ok=True)

    frame_count = 0
    save_count = 0

    while True:
        ret, frame = video.read()
        if not ret:
            break

        # Save frames at interval → consistent number per video
        if frame_count % frame_interval == 0:
            frame_name = f"{class_name}_{save_count}.jpg"
            frame_path = os.path.join(output_folder, frame_name)
            cv2.imwrite(frame_path, frame)
            save_count += 1

        frame_count += 1

    video.release()
    print(f"✔ Extracted {save_count} frames from: {video_path}")


def extract_all_videos():
    os.makedirs(FRAME_SAVE_PATH, exist_ok=True)

    # Loop through each gesture folder (each class)
    for class_name in os.listdir(RAW_VIDEO_PATH):
        class_folder = os.path.join(RAW_VIDEO_PATH, class_name)

        if not os.path.isdir(class_folder):
            continue

        print(f"\n▶ Processing class: {class_name}")

        # Loop through all videos in each folder
        for video_file in os.listdir(class_folder):
            if video_file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                video_path = os.path.join(class_folder, video_file)
                extract_frames_from_video(video_path, class_name)

    print("\n🎯 Frames Extraction Completed Successfully!")


if __name__ == "__main__":
    extract_all_videos()
