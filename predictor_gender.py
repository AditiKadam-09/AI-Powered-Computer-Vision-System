import cv2
import numpy as np
import time
import psutil

# Paths to model files
gender_model = 'models/gender_net.caffemodel'
gender_proto = 'models/deploy_gender.prototxt'
GENDER_LIST = ['Male', 'Female']

# Load gender detection model
gender_net = cv2.dnn.readNet(gender_model, gender_proto)

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Start webcam
cap = cv2.VideoCapture(0)
padding = 20

# Performance tracking
frame_count = 0
inference_times = []
start_time = time.time()

print("[INFO] Starting Gender Prediction... Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    t0 = time.time()  # Start timing

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Add padding
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(x + w + padding, frame.shape[1] - 1)
        y2 = min(y + h + padding, frame.shape[0] - 1)

        face = frame[y1:y2, x1:x2]

        # Skip small face regions
        if face.shape[0] < 10 or face.shape[1] < 10:
            continue

        # Prepare blob
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227),
                                     (78.4263377603, 87.7689143744, 114.895847746),
                                     swapRB=False)

        # Predict gender
        gender_net.setInput(blob)
        gender_preds = gender_net.forward()
        gender = GENDER_LIST[gender_preds[0].argmax()]
        confidence = gender_preds[0].max()

        # Display
        label = f"{gender} ({confidence:.2f})"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2, cv2.LINE_AA)

    # Inference timing
    t1 = time.time()
    inference_times.append(t1 - t0)

    # Resize and display
    frame = cv2.resize(frame, (800, 600))
    cv2.imshow("Gender Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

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
