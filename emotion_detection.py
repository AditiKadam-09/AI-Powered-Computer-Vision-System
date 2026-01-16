import cv2
from fer import FER
import time
import numpy as np
import psutil

# Initialize video capture
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Initialize FER detector
detector = FER(mtcnn=True)  # or mtcnn=False for faster but less accurate results

print("Press 'q' to quit.")

# Performance tracking
frame_count = 0
inference_times = []
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    t0 = time.time()

    # Detect emotions
    results = detector.detect_emotions(frame)

    t1 = time.time()
    inference_times.append(t1 - t0)

    # Draw results
    for result in results:
        (x, y, w, h) = result["box"]
        emotions = result["emotions"]
        dominant_emotion = max(emotions, key=emotions.get)

        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Show dominant emotion
        cv2.putText(frame, dominant_emotion, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Show frame
    cv2.imshow("FER Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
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
print(f"Average Emotion Detection Time: {avg_inference:.3f} seconds")
print(f"RAM Usage: {ram_usage}%")
