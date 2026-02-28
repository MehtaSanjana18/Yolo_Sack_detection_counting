import os
import cv2

video_folder = "videos"

videos = [os.path.join(video_folder, f)
          for f in os.listdir(video_folder)
          if f.lower().endswith(".mp4")]

print("Videos detected:", videos)

output_folder = "dataset_images"
os.makedirs(output_folder, exist_ok=True)

saved_id = 0

for video_path in videos:
    print("Opening:", video_path)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Could not open video")
        continue

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % 20 == 0:
            cv2.imwrite(f"{output_folder}/frame_{saved_id}.jpg", frame)
            saved_id += 1

        frame_id += 1

    cap.release()

print("Frame extraction complete.")
print("Total images saved:", saved_id)