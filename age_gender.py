import cv2
import numpy as np
from deepface import DeepFace
import os

# Setup
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
cv2.setNumThreads(1)

# Load models
AGE_PROTO = "models/deploy_age.prototxt"
AGE_MODEL = "models/age_net.caffemodel"
GENDER_PROTO = "models/deploy_gender.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"

AGE_AVG = [1, 5, 10, 17, 28, 40, 50, 70]
GENDER_LIST = ['Male', 'Female']

# Load OpenCV DNN models
age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)
gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)

# Haarcascade face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Start webcam
cap = cv2.VideoCapture(0)
print("[INFO] Starting webcam... Press ESC to exit.")
analyze_interval = 7
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    frame_count += 1

    for (x, y, w, h) in faces:
        padding = 20
        x1, y1 = max(0, x - padding), max(0, y - padding)
        x2, y2 = min(x + w + padding, frame.shape[1]-1), min(y + h + padding, frame.shape[0]-1)
        face_img = frame[y1:y2, x1:x2]

        # OpenCV DNN preprocessing
        blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227),
                                     (78.426, 87.768, 114.895), swapRB=False)

        # Predict gender
        gender_net.setInput(blob)
        gender_preds = gender_net.forward()
        gender = GENDER_LIST[gender_preds[0].argmax()]

        # Predict age (OpenCV)
        age_net.setInput(blob)
        age_preds = age_net.forward()
        age_opencv = AGE_AVG[age_preds[0].argmax()]

        # Predict age (DeepFace) every N frames (optimization)
        if frame_count % analyze_interval == 0:
            try:
                result_df = DeepFace.analyze(face_img, actions=["age"], enforce_detection=False, detector_backend='opencv')
                age_deepface = result_df[0]["age"]
            except:
                age_deepface = age_opencv
        else:
            age_deepface = age_opencv

        final_age = int((0.5 * age_deepface) + (0.5 * age_opencv) - 3)

        label = f"{gender}, Age: {final_age}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Age & Gender Predictor", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
