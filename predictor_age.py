import cv2
import numpy as np
from deepface import DeepFace
import os
import time
import psutil

# Disable TensorFlow logging for faster startup
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
cv2.setNumThreads(1)

# DNN age model files
AGE_PROTO = "models/deploy_age.prototxt"
AGE_MODEL = "models/age_net.caffemodel"
AGE_AVG = [1, 5, 10, 17, 28, 40, 50, 70]

# Load OpenCV DNN model
age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)

# Start webcam
cap = cv2.VideoCapture(0)
print("[INFO] Starting webcam... Press ESC to exit.")

# Performance tracking
frame_count = 0
analyze_interval = 7
inference_times = []
start_time = time.time()
results = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Couldn't capture frame")
        break

    frame = cv2.flip(frame, 1)
    frame_small = cv2.resize(frame, (640, 480))
    frame_count += 1

    t0 = time.time()  # Start inference timer

    if frame_count % analyze_interval == 0:
        try:
            results = DeepFace.analyze(frame_small, actions=["age"], enforce_detection=True, detector_backend='opencv')
        except Exception:
            results = None

    if results is not None:
        try:
            region = results[0]["region"]
            # Scale coordinates back to original frame
            scale_x = frame.shape[1] / frame_small.shape[1]
            scale_y = frame.shape[0] / frame_small.shape[0]
            x = int(region["x"] * scale_x)
            y = int(region["y"] * scale_y)
            w = int(region["w"] * scale_x)
            h = int(region["h"] * scale_y)

            x, y = max(0, x), max(0, y)
            age_deepface = results[0]["age"]

            face_img = frame[y:y+h, x:x+w].copy()
            if face_img.size == 0:
                continue

            # Preprocess for DNN
            blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227),
                                         (78.426, 87.768, 114.895), swapRB=False)
            age_net.setInput(blob)
            age_preds = age_net.forward()
            age_opencv = AGE_AVG[age_preds[0].argmax()]

            final_age = int((0.5 * age_deepface) + (0.5 * age_opencv) - 3)

            # Draw result
            label = f"Age: {final_age}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        except Exception:
            pass

    # Inference time
    t1 = time.time()
    inference_times.append(t1 - t0)

    # FPS display (camera FPS)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Age Predictor", frame)
    if cv2.waitKey(1) == 27:  # ESC to exit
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
print(f"Average Inference Time: {avg_inference:.3f} seconds")
print(f"RAM Usage: {ram_usage}%")
