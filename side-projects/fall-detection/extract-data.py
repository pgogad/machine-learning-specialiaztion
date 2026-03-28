import os
import cv2
import numpy as np
from ultralytics import YOLO
from keras.models import load_model

yolo_model = YOLO('models/yolo11n-pose.pt')
model = load_model("fall_model.keras")


def build_keypoints_from_video(video_path: str, sequence_length: int = 10, save: bool = False,
                               output_path: str = 'keypoints.npy'):
    """Extracts keypoints from a video using a YOLO model.

    Args:
        video_path (str): Path to the input video file.
        model: The YOLO model instance to use for keypoint detection.
        sequence_length (int, optional): The desired length of the keypoint sequence.
                                         Defaults to 10.
        save (bool, optional): Whether to save the extracted keypoints to a .npy file.
                               Defaults to False.
        output_path (str, optional): Path to save the keypoints if save is True.
                                     Defaults to 'keypoints.npy'.

    Raises:
        FileNotFoundError: If the video_path does not exist.

    Returns:
        numpy.ndarray: An array of keypoint sequences.
    """
    num_keypoints = 17 * 2  # Number of keypoints (17 points * 2 coordinates x, y)

    # Check if the video file exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(f'Video file {video_path} not found')  # Translated error message

    # Initialize video capture
    cap = cv2.VideoCapture(video_path)
    # Buffer to store keypoints from frames
    keypoints_buffer = []
    prediction_buffer = []

    all_keypoints = []
    all_predictions = []
    frame_id = 0

    # Process video frame by frame
    while True:
        ret, frame = cap.read()  # Read a frame
        if not ret:
            break

        frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        results = yolo_model(frame, verbose=False)

        if frame_id == 110:
            print("Reached 110 frames, stopping for testing purposes.")

        if len(results) == 0:
            print(f"No detection results in frame {frame_id}, skipping...")
            prediction_buffer.append(0)
            keypoints_buffer.append(np.zeros(num_keypoints, dtype=np.float32))
            continue  # Skip frames with no detections

        for result in results:
            keypoints_tensor = result.keypoints.xy.cpu().numpy()

            if len(keypoints_tensor) == 0:
                print(f"No person detected in frame {frame_id}, skipping...")
                prediction_buffer.append(0)
                keypoints_buffer.append(np.zeros(num_keypoints, dtype=np.float32))
                continue  # Skip frames with no detections

            for i, person in enumerate(keypoints_tensor):
                kp = person.flatten()
                if len(kp) == num_keypoints:
                    p = model.predict(kp.reshape(1, -1))[0][0]
                    prediction_buffer.append(int(p))
                    keypoints_buffer.append(kp)
                else:
                    if len(kp) > num_keypoints:
                        kp = kp[:num_keypoints]
                    else:
                        kp = np.pad(kp, (0, num_keypoints - len(kp)))
                    p = model.predict(kp.reshape(1, -1))[0][0]
                    prediction_buffer.append(int(p))
                    keypoints_buffer.append(kp)
                break

        print(f"Frames id: {frame_id}")
        if frame_id % sequence_length == 0:
            all_keypoints.append(keypoints_buffer)
            all_predictions.append(prediction_buffer)
            keypoints_buffer = []
            prediction_buffer = []
            print(f"Reset buffer....")
    cap.release()

    if frame_id % sequence_length != 0 and 0 < len(keypoints_buffer) < sequence_length:
        last_keypoints = keypoints_buffer[-1]
        last_prediction = prediction_buffer[-1]
        while len(keypoints_buffer) < sequence_length:
            keypoints_buffer.append(last_keypoints)
            prediction_buffer.append(last_prediction)
        all_keypoints.append(keypoints_buffer)
        all_predictions.append(prediction_buffer)
    elif frame_id % sequence_length != 0 and len(keypoints_buffer) > sequence_length:
        temp_keypoints = [keypoints_buffer[i:i + sequence_length] for i in
                          range(0, len(keypoints_buffer), sequence_length)]
        temp_prediction = [prediction_buffer[i:i + sequence_length] for i in
                           range(0, len(prediction_buffer), sequence_length)]

        for i in range(len(temp_keypoints) - 1):
            all_keypoints.append(temp_keypoints[i])
            all_predictions.append(temp_prediction[i])

        last_keypoints = temp_keypoints[-1]
        last_prediction = temp_prediction[-1]

        print(f"Last keypoints length: {len(last_keypoints)} x {len(last_keypoints[0])}")
        print(f"Last prediction length: {len(last_prediction)}")

        pred = last_prediction[-1]
        kp = last_keypoints[-1]

        while len(last_keypoints) < sequence_length:
            last_keypoints.append(kp)
            last_prediction.append(pred)

        print(f"Last keypoints length: {len(last_keypoints)} x {len(last_keypoints[0])}")
        print(f"Last prediction length: {len(last_prediction)}")

        all_keypoints.append(last_keypoints)
        all_predictions.append(last_prediction)

    print(all_keypoints.shape)
    # Convert the buffer to a NumPy array
    all_keypoints = np.array(all_keypoints, dtype=np.float32)
    all_predictions = np.array(all_predictions, dtype=np.int32)

    # Save the keypoints to a file if specified
    if save:
        np.save(output_path, keypoints_buffer)
        print(f'Keypoints saved to {output_path}')  # Translated print message

    return all_keypoints, all_predictions


video_folders = {
    'falldata/falls': 1,  # Videos de caídas -> etiqueta 1
    'falldata/normal': 0,  # Videos sin caídas -> etiqueta 0
    'falldata/no_fall_static': 0
}

# if __name__ == '__main__':
#     video_path = "falldata/no_fall_static/old-timey-fighter.mp4"
#     keypoints, predictions = build_keypoints_from_video(video_path, sequence_length=10)
#     exit(0)

if __name__ == '__main__':
    keypoints_sequences = []
    labels = []

    for folder, label in video_folders.items():
        for filename in os.listdir(folder):
            if not filename.endswith('mp4'):
                continue

            video_path = os.path.join(folder, filename)
            print(video_path)
            keypoints, predictions = build_keypoints_from_video(video_path, sequence_length=10)

            keypoints_sequences.append(keypoints)
            labels.append(predictions)

    keypoints_sequences = np.array(keypoints_sequences)
    labels = np.array(labels)
    np.save("keypoints_test.npy", keypoints_sequences)
    np.save("labels_test.npy", labels)
    print(keypoints_sequences.shape, labels.shape)
    exit(0)
