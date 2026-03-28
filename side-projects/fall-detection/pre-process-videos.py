import os

import cv2
import numpy as np
from ultralytics import YOLO
import math

BASE_DIR = "falldata/falls/banana-peel-fall.mp4"


def extract_features():
    model = YOLO('models/yolo11n-pose.pt')
    num_keypoints = 17 * 2

    if not os.path.exists(BASE_DIR):
        raise FileNotFoundError(f'File : {BASE_DIR} no exist')

    cap = cv2.VideoCapture(BASE_DIR)
    keypoints_buffer = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        if results.keypoints is not None and len(results.keypoints.xy) > 0:
            keypoints_xy = results.keypoints.xy.cpu().numpy().flatten()
            if len(keypoints_xy) != num_keypoints:
                if len(keypoints_xy) > num_keypoints:
                    keypoints_xy = keypoints_xy[:num_keypoints]
                else:
                    keypoints_xy = np.pad(keypoints_xy, (num_keypoints - len(keypoints_xy), 0))
        else:
            keypoints_xy = np.zeros(num_keypoints, dtype=np.float32)
        keypoints_buffer.append(keypoints_xy)


    cap.release()
    print(keypoints_buffer)


def is_fall(keypoints, threshold_angle=30, y_threshold=0.1):
    """
    keypoints: list of 17 (x, y) or (x, y, conf) tuples
    Returns: True if fallen, False otherwise
    """

    # Extract points
    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    left_hip = keypoints[11]
    right_hip = keypoints[12]
    nose = keypoints[0]
    left_ankle = keypoints[15]
    right_ankle = keypoints[16]

    # Midpoints
    mid_shoulder = (
        (left_shoulder[0] + right_shoulder[0]) / 2,
        (left_shoulder[1] + right_shoulder[1]) / 2
    )
    mid_hip = (
        (left_hip[0] + right_hip[0]) / 2,
        (left_hip[1] + right_hip[1]) / 2
    )

    # Vertical alignment: difference in Y between shoulder and hip
    dy = abs(mid_shoulder[1] - mid_hip[1])
    dx = abs(mid_shoulder[0] - mid_hip[0])

    # Orientation angle of torso (in degrees)

    angle = math.degrees(math.atan2(dy, dx))  # 90 = vertical, 0 = horizontal

    # Head height vs ankle height
    head_y = nose[1]
    ankle_y = (left_ankle[1] + right_ankle[1]) / 2

    # If torso is more horizontal and head is low
    if angle < threshold_angle and (ankle_y - head_y) < y_threshold:
        return True  # fall detected

    return False


if __name__ == "__main__":
    extract_features()
