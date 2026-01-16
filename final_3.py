import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import torch
import face_recognition
from fer import FER
from deepface import DeepFace
import threading
import time
import psutil
import warnings
warnings.filterwarnings("ignore")

# ------------------ Word to Number --------------------
def word_to_number(word):
    mapping = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
    }
    return mapping.get(word.lower(), None)

# ------------------ Load YOLOv5 -----------------------
print("✨ Loading models...")
yolo_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', trust_repo=True)
yolo_model.conf = 0.5

# ------------------ Load Known Faces ------------------
known_face_encodings = []
known_face_names = []
known_faces_dir = 'known_faces'
if not os.path.exists(known_faces_dir):
    os.makedirs(known_faces_dir)

for filename in os.listdir(known_faces_dir):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        path = os.path.join(known_faces_dir, filename)
        image = face_recognition.load_image_file(path)
        encodings = face_recognition.face_encodings(image)
        if encodings:
            known_face_encodings.append(encodings[0])
            known_face_names.append(os.path.splitext(filename)[0])

# ------------------ Load Age-Gender -------------------
AGE_PROTO = "models/deploy_age.prototxt"
AGE_MODEL = "models/age_net.caffemodel"
GENDER_PROTO = "models/deploy_gender.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"
AGE_AVG = [1, 5, 10, 17, 28, 40, 50, 70]
GENDER_LIST = ['Male', 'Female']
age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)
gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)

fer_detector = FER(mtcnn=True)

# ------------------ Camera Setup ----------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open camera.")
    exit()

high_res_size = (1280, 720)
low_res_size = (320, 180)

# ------------------ Global Variables ------------------
focus_label = None
focus_number = None
focus_face_info = None
last_analysis_time = 0
analysis_interval = 5

yolo_results = None
capture_request = False  # 🔥 New flag for 'c' key press
pause_input = threading.Event()

# ------------------ Run YOLO --------------------------
def run_yolo(frame):
    global yolo_results
    results = yolo_model(frame)
    yolo_results = results.pandas().xyxy[0]

# ------------------ Command Listener ------------------
def command_listener():
    global focus_label, focus_number, focus_face_info, saving_in_progress
    while True:
        
        if pause_input.is_set():
            time.sleep(0.5)  # Wait while input is paused
            continue

        try:
            command = input("\n📝 Enter focus command (e.g., 'person 1', 'bottle two', 'reset'):\n>>> ").lower().strip()
            if "reset" in command:
                focus_label = focus_number = focus_face_info = None
                print("🔄 Focus reset.")
                continue
            parts = command.split()
            if len(parts) < 2:
                print("❌ Invalid command.")
                continue
            num = parts[-1]
            focus_number = int(num) if num.isdigit() else word_to_number(num)
            if focus_number is None:
                print("❌ Unknown number.")
                continue
            focus_label = ' '.join(parts[:-1])
            focus_face_info = None
            print(f"🎯 Focusing on: {focus_label} {focus_number}")
        except Exception as e:
            print(f"❌ Error in command listener: {e}")

threading.Thread(target=command_listener, daemon=True).start()

# ------------------ Save Unknown Face -----------------
face_saving_thread = None

def save_unknown_face_thread(frame, top, right, bottom, left):
    global face_saving_thread, capture_request

    pause_input.set() 

    print("\n❓ Unknown person detected.")
    save_prompt = input("Do you want to save this person? (y/n): ").lower()

    if save_prompt == 'y':
        name = input("Enter name for this person: ").strip()
        if name:
            print("📸 Waiting... Press 'c' in main window to capture or 'q' to cancel.")

            while True:
                if capture_request:
                    padding = 20
                    h, w = frame.shape[:2]
                    top_pad = max(0, top - padding)
                    right_pad = min(w, right + padding)
                    bottom_pad = min(h, bottom + padding)
                    left_pad = max(0, left - padding)

                    face_image = frame[top_pad:bottom_pad, left_pad:right_pad]
                    filename = os.path.join(known_faces_dir, f"{name}.jpg")
                    cv2.imwrite(filename, face_image)
                    print(f"✅ Saved as: {filename}")

                    image = face_recognition.load_image_file(filename)
                    encodings = face_recognition.face_encodings(image)
                    if encodings:
                        known_face_encodings.append(encodings[0])
                        known_face_names.append(name)
                        print(f"✅ {name} added to known face database.")
                    else:
                        print("⚠️ No face encoding found in the saved image.")

                    capture_request = False
                    break

                time.sleep(0.1)

    else:
        print("⚠️ Face not saved.")

    face_saving_thread = None
    pause_input.clear()

# ------------------ Main Loop -------------------------
print("\n🟢 Camera started. Press 'q' to quit.")
frame_count = 0

while True:
    start_time = time.time()
    ret, frame_high = cap.read()
    if not ret:
        break

    frame_high = cv2.resize(frame_high, high_res_size)
    frame_low = cv2.resize(frame_high, low_res_size, interpolation=cv2.INTER_LINEAR)
    frame_low = cv2.resize(frame_low, high_res_size, interpolation=cv2.INTER_NEAREST)
    output_frame = frame_low.copy()

    if frame_count % 5 == 0:
        threading.Thread(target=run_yolo, args=(frame_high.copy(),)).start()

    is_focused_object_visible = False

    if yolo_results is not None:
        label_counter = {}
        label_positions = {}

        for _, row in yolo_results.iterrows():
            xmin, ymin, xmax, ymax = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
            label = row['name'].lower()
            x_center = (xmin + xmax) // 2
            label_positions.setdefault(label, []).append({
                'bbox': (xmin, ymin, xmax, ymax),
                'x_center': x_center
            })

        for label, items in label_positions.items():
            items.sort(key=lambda x: x['x_center'])
            label_counter[label] = 0

            for item in items:
                label_counter[label] += 1
                label_instance = f"{label} {label_counter[label]}"
                xmin, ymin, xmax, ymax = item['bbox']
                cv2.rectangle(output_frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                cv2.putText(output_frame, label_instance, (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                if label == focus_label and label_counter[label] == focus_number:
                    is_focused_object_visible = True

                    patch = frame_high[ymin:ymax, xmin:xmax]
                    output_frame[ymin:ymax, xmin:xmax] = patch

                    if label == 'person':
                        current_time = time.time()
                        if focus_face_info is None or current_time - last_analysis_time > analysis_interval:
                            last_analysis_time = current_time
                            face_img = patch.copy()
                            rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                            locations = face_recognition.face_locations(rgb_face, model='hog')
                            encodings = face_recognition.face_encodings(rgb_face, locations)

                            name = "Unknown"
                            if encodings and known_face_encodings:
                                distances = face_recognition.face_distance(known_face_encodings, encodings[0])
                                best = np.argmin(distances)
                                if distances[best] < 0.45:
                                    name = known_face_names[best]

                            try:
                                emotions = fer_detector.detect_emotions(face_img)
                                emotion = max(emotions[0]['emotions'], key=emotions[0]['emotions'].get) if emotions else "Neutral"
                            except:
                                emotion = "Neutral"

                            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

                            blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227), (78.4263377603, 87.7689143744, 114.895847746), swapRB=False)
                            gender_net.setInput(blob)
                            gender_preds = gender_net.forward()
                            gender = GENDER_LIST[gender_preds[0].argmax()]
                            age_net.setInput(blob)
                            age_opencv = AGE_AVG[age_net.forward()[0].argmax()]

                            try:
                                deep_result = DeepFace.analyze(face_img, actions=['age'], enforce_detection=False, detector_backend='opencv')
                                age_deep = deep_result[0]['age']
                            except:
                                age_deep = age_opencv

                            final_age = int((0.5 * age_opencv + 0.5 * age_deep) - 3)
                            focus_face_info = {
                                'name': name,
                                'emotion': emotion,
                                'gender': gender,
                                'age': final_age
                            }

                            if name == "Unknown" and encodings and face_saving_thread is None:
                                top, right, bottom, left = locations[0]
                                top, right, bottom, left = (
                                    max(0, ymin + top),
                                    min(high_res_size[0], xmin + right),
                                    min(high_res_size[1], ymin + bottom),
                                    max(0, xmin + left),
                                )
                                face_saving_thread = threading.Thread(
                                    target=save_unknown_face_thread,
                                    args=(frame_high.copy(), top, right, bottom, left),
                                    daemon=True
                                )
                                face_saving_thread.start()

    if not is_focused_object_visible:
        focus_face_info = None

    if focus_face_info:
        info = f"{focus_face_info['name']} | {focus_face_info['emotion']} | {focus_face_info['gender']}, {focus_face_info['age']}"
        cv2.putText(output_frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    fps = 1 / (time.time() - start_time + 1e-5)
    mem = psutil.virtual_memory().percent
    cv2.putText(output_frame, f"FPS: {fps:.2f} | RAM: {mem}%", (10, high_res_size[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Smart Focus System", output_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('c'):
        capture_request = True

    frame_count += 1

cap.release()
cv2.destroyAllWindows()