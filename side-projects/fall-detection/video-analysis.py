import cv2
from keras.models import load_model
from ultralytics import YOLO
import numpy as np
from collections import defaultdict


def extract_video_keypoints(video_path, pose_model, num_keypoints=34):
    """
    Extracts pose keypoints for all frames in a video using YOLO tracking
    to maintain consistent person identity across frames.
    Returns dict mapping frame_id -> list of {keypoints, box, track_id}.
    """
    cap = cv2.VideoCapture(video_path)
    frames_keypoints = defaultdict(list)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = pose_model.track(frame, persist=True, verbose=False)
        frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        for result in results:
            if result.boxes.id is None:
                continue

            track_ids = result.boxes.id.int().cpu().tolist()
            keypoints_tensor = result.keypoints.xy.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().tolist()

            for track_id, person_kps, box in zip(track_ids, keypoints_tensor, boxes):
                keypoints = person_kps.flatten()

                if len(keypoints) < num_keypoints:
                    keypoints = np.pad(keypoints, (0, num_keypoints - len(keypoints)))
                elif len(keypoints) > num_keypoints:
                    keypoints = keypoints[:num_keypoints]

                x1, y1, x2, y2 = map(int, box)
                frames_keypoints[frame_id].append({
                    "keypoints": keypoints,
                    "box": [x1, y1, x2, y2],
                    "track_id": int(track_id),
                })

    cap.release()
    return frames_keypoints


def overlay_keypoints_on_frame(video_path, frames_keypoints, frame_buffer=30, gru_model=None, thresh_hold=0.5):
    cap = cv2.VideoCapture(video_path)
    persons = defaultdict(list)
    labels = {}
    frame_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        for person in frames_keypoints[frame_id]:
            track_id = person["track_id"]
            kps = persons[track_id]
            x1, y1, x2, y2 = person["box"]

            label, color = labels.get(track_id, (f"No Fall - ID {track_id} (0.00)", (0, 255, 0)))

            if frame_id % frame_buffer == 0:
                kps.append(person["keypoints"])

                if gru_model is not None:
                    x = np.array(kps)
                    x = np.expand_dims(x, axis=0)
                    p = gru_model.predict(x, verbose=False)[0][0][0]
                    if p >= thresh_hold:
                        label, color = f"Fall - ID {track_id} ({p:.2f})", (0, 0, 255)
                    elif label.startswith("Fall"):
                        label, color = f"No Fall - ID {track_id} ({p:.2f})", (0, 255, 0)
                    labels[track_id] = (label, color)
                kps = []
            else:
                kps.append(person["keypoints"])

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            persons[track_id] = kps

        cv2.putText(frame, f"Frame #: {frame_id}", (10, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.imshow("Fall Timeline", frame)
        if cv2.waitKey(60) & 0xFF == ord('q'):
            break

    print(f"Total frames processed: {frame_id}")
    cap.release()
    cv2.destroyAllWindows()


def predict_fall_timeline(video_path, pose_model, gru_model, threshold=0.5, buffer_size=20):
    x_video = extract_video_keypoints(video_path, pose_model)
    overlay_keypoints_on_frame(video_path, x_video, frame_buffer=buffer_size, gru_model=gru_model,
                               thresh_hold=threshold)
    return x_video  # shape (frames, 1)


# def overlay_fall_timeline(video_path, probs, threshold=0.5):
#     cap = cv2.VideoCapture(video_path)
#     frame_id = 0
#
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#
#         if frame_id < len(probs):
#             p = probs[frame_id][0]
#             if p >= threshold:
#                 text, color = f"⚠ FALL ({p:.2f})", (0, 0, 255)
#             else:
#                 text, color = f"No Fall ({p:.2f})", (0, 255, 0)
#
#             cv2.putText(frame, text, (50, 50),
#                         cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
#
#         cv2.imshow("Fall Timeline", frame)
#         if cv2.waitKey(30) & 0xFF == ord('q'):
#             break
#
#         frame_id += 1
#
#     cap.release()
#     cv2.destroyAllWindows()


# def analyze_video_with_boxes(video_path, pose_model, gru_model, num_keypoints=34, threshold=0.5):
#     """
#     Analyze video frame by frame using YOLO pose + GRU fall detection.
#     Draw bounding boxes around each detected person with fall probabilities.
#     """
#
#     cap = cv2.VideoCapture(video_path)
#
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#
#         # Run pose model (YOLOv8 pose)
#         results = pose_model(frame, verbose=True)
#         predictions = {}
#
#         for result in results:
#             keypoints_tensor = result.keypoints.xy.cpu().numpy()
#             for i, person in enumerate(keypoints_tensor):
#                 keypoints = person.flatten()
#
#                 p = gru_model.predict(keypoints.reshape(1, -1))[0][0]
#                 predictions[i] = int(p)
#
#         for result in results:
#             for i, box in enumerate(result.boxes.xyxy):
#                 x1, y1, x2, y2 = map(int, box.tolist())
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#                 label = f"Person ({'Ok' if predictions.get(i, 0) == 0 else 'Fall'})"
#                 cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
#
#         cv2.imshow("Fall Detection", frame)
#         if cv2.waitKey(30) & 0xFF == ord('q'):
#             break
#
#     cap.release()
#     cv2.destroyAllWindows()


if __name__ == '__main__':
    yolo_model = YOLO('models/yolo11n-pose.pt')
    model = load_model("fall_detection_model.keras")
    probs = predict_fall_timeline("falldata/falls/basketball-fake-out-fall.mp4", yolo_model, model)
    exit(0)
