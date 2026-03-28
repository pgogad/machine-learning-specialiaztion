
import os
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

# Settings
video_dir = "videos"  # Directory containing fall_*.mp4 and normal_*.mp4
sequence_length = 30  # Number of frames per sample
model_path = "yolov8n-pose.pt"  # or yolov8s-pose.pt for better accuracy

model = YOLO(model_path)

pose_sequences = []
labels = []

def process_video(file_path, sequence_length=30):
    cap = cv2.VideoCapture(file_path)
    frames = []

    while len(frames) < sequence_length:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        kpts = results[0].keypoints

        if len(kpts) == 0:
            keypoints_xy = np.zeros((17, 2))
        else:
            keypoints_xy = kpts.xy[0].cpu().numpy()  # (17, 2)

        frames.append(keypoints_xy)

    cap.release()

    if len(frames) == sequence_length:
        return np.stack(frames)  # (T, 17, 2)
    else:
        return None

for fname in tqdm(os.listdir(video_dir)):
    if not fname.endswith(".mp4"):
        continue
    path = os.path.join(video_dir, fname)
    label = 1 if "fall" in fname.lower() else 0

    pose_seq = process_video(path, sequence_length)
    if pose_seq is not None:
        pose_sequences.append(pose_seq)
        labels.append(label)

# Final conversion to numpy arrays
pose_array = np.array(pose_sequences)  # shape: (N, T, 17, 2)
X = pose_array.reshape(len(pose_array), sequence_length, 34)  # (N, T, 34)
Y = np.array(labels).astype(np.float32)  # (N,)

# Normalize
min_vals = X.min(axis=(1, 2), keepdims=True)
max_vals = X.max(axis=(1, 2), keepdims=True)
X_norm = (X - min_vals) / (max_vals - min_vals + 1e-6)

# Save
np.save("X_pose.npy", X_norm)
np.save("Y_labels.npy", Y)

print(f"Saved: X_pose.npy with shape {X_norm.shape}, Y_labels.npy with shape {Y.shape}")
