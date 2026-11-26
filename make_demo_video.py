import os
import glob
import cv2

test_dir = "data/raw/Test"
out_dir = "outputs/demo_videos"
num_frames = 300  # Increase this (e.g., 500 or 1000) for longer videos
fps = 15

os.makedirs(out_dir, exist_ok=True)

# Automatically loop through every class folder in data/raw/Test
for class_name in sorted(os.listdir(test_dir)):
    folder = os.path.join(test_dir, class_name)
    if not os.path.isdir(folder):
        continue

    frames = sorted(glob.glob(os.path.join(folder, "*.png")))[:num_frames]
    if not frames:
        continue

    first = cv2.imread(frames[0])
    h, w, _ = first.shape

    output_video = os.path.join(out_dir, f"demo_{class_name}.mp4")
    writer = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    for f in frames:
        writer.write(cv2.imread(f))

    writer.release()
    print(f"Saved: {output_video} ({len(frames)} frames)")