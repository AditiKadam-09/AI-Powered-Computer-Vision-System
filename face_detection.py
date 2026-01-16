import cv2
import mediapipe as mp

# Initialize mediapipe face detection and drawing
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

# Face detection setup
with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6) as face_detection:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty frame.")
            continue

        # Convert frame to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame for face detection
        results = face_detection.process(frame_rgb)

        # Draw results
        if results.detections:
            for detection in results.detections:
                # Draw bounding box and keypoints
                mp_drawing.draw_detection(frame, detection)

        # Show the frame
        cv2.imshow("Face Detection", frame)

        # Exit on ESC key
        if cv2.waitKey(5) & 0xFF == 27:
            break

# Release resources
cap.release()
cv2.destroyAllWindows()
