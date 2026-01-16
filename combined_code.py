import cv2
import mediapipe as mp
import numpy as np
import time
import psutil

# Initialize MediaPipe
mp_holistic = mp.solutions.holistic
mp_selfie_segmentation = mp.solutions.selfie_segmentation
mp_draw = mp.solutions.drawing_utils

holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
segment = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)

# Open webcam
cap = cv2.VideoCapture(0)

# Logging variables
frame_count = 0
inference_times = []
start_time = time.time()

print("Press ESC to exit...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1
    t0 = time.time()

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)

    # Convert to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Selfie Segmentation
    segmentation_result = segment.process(frame_rgb)
    condition = np.stack((segmentation_result.segmentation_mask,) * 3, axis=-1) > 0.5
    blurred = cv2.GaussianBlur(frame, (55, 55), 0)
    frame = np.where(condition, frame, blurred)

    # Run holistic model
    result = holistic.process(frame_rgb)

    # Draw landmarks
    if result.face_landmarks:
        mp_draw.draw_landmarks(
            frame, result.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_draw.DrawingSpec(color=(255, 255, 0), thickness=1, circle_radius=1)
        )

    if result.left_hand_landmarks:
        mp_draw.draw_landmarks(frame, result.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

    if result.right_hand_landmarks:
        mp_draw.draw_landmarks(frame, result.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

    if result.pose_landmarks:
        mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

    # Show the frame
    cv2.imshow("AI Mirror - MediaPipe", frame)

    # Record processing time
    t1 = time.time()
    inference_times.append(t1 - t0)

    # Exit on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()

# Performance logs
end_time = time.time()
total_time = end_time - start_time
avg_fps = frame_count / total_time
avg_inference = np.mean(inference_times)
ram_usage = psutil.virtual_memory().percent

print("\n===== Performance Logs =====")
print(f"Total Frames: {frame_count}")
print(f"Total Time: {total_time:.2f} seconds")
print(f"Average FPS: {avg_fps:.2f}")
print(f"Average Frame Processing Time: {avg_inference:.3f} seconds")
print(f"RAM Usage: {ram_usage}%")
