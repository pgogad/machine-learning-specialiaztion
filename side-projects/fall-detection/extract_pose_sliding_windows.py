import os
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

# Settings
video_dir = "falldata/falls/"  # Directory containing fall_*.mp4 and normal_*.mp4
sequence_length = 30  # Length of sliding window
stride = 5  # Step size for sliding window
model_path = "models/yolo11n-pose.pt"  # or yolov8s-pose.pt

model = YOLO(model_path)

X_windows = []
Y_windows = []


def extract_keypoints_from_video(file_path):
    cap = cv2.VideoCapture(file_path)
    frames = []

    while True:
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
    return np.stack(frames) if len(frames) >= sequence_length else None


for fname in tqdm(os.listdir(video_dir)):
    if not fname.endswith(".mp4"):
        continue
    path = os.path.join(video_dir, fname)
    label = 1 if "fall" in fname.lower() else 0

    full_sequence = extract_keypoints_from_video(path)
    if full_sequence is None:
        continue

    T = full_sequence.shape[0]
    for start in range(0, T - sequence_length + 1, stride):
        window = full_sequence[start:start + sequence_length]  # (sequence_length, 17, 2)
        X_windows.append(window)
        Y_windows.append(label)

# Convert to numpy arrays
X = np.array(X_windows)  # shape: (num_windows, sequence_length, 17, 2)
Y = np.array(Y_windows).astype(np.float32)  # shape: (num_windows,)

# Reshape to (N, T, 34)
X = X.reshape(len(X), sequence_length, 34)

# Normalize per sequence
min_vals = X.min(axis=(1, 2), keepdims=True)
max_vals = X.max(axis=(1, 2), keepdims=True)
X_norm = (X - min_vals) / (max_vals - min_vals + 1e-6)

# Save
np.save("X_sliding_pose.npy", X_norm)
np.save("Y_sliding_labels.npy", Y)

print(f"Saved: X_sliding_pose.npy with shape {X_norm.shape}, Y_sliding_labels.npy with shape {Y.shape}")
