import cv2
import torch
import numpy as np
import threading
import time
import psutil

###########################
# Word-to-Number Function
###########################
def word_to_number(word):
    mapping = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
    }
    return mapping.get(word.lower(), None)


###########################
# Load YOLOv5
###########################
print("🚀 Loading YOLOv5 model...")
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', trust_repo=True)
model.conf = 0.5
print("✅ YOLOv5 model loaded.")


###########################
# Camera Setup
###########################
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Cannot open camera.")
    exit()
else:
    print("🎥 Camera is ON.")

high_res_size = (1280, 720)
low_res_size = (320, 180)


###########################
# Focus Variables
###########################
focus_label = None
focus_number = None


###########################
# Performance Tracking
###########################
inference_times = []
frame_count = 0
start_time = time.time()


###########################
# Command Thread Function
###########################
def command_listener():
    global focus_label, focus_number
    while True:
        command = input("\n📝 Enter focus command (e.g., 'person 1' or 'cell phone 2' or 'reset'):\n>>> ").lower().strip()

        if "reset" in command:
            focus_label = None
            focus_number = None
            print("🔄 Focus reset.")
            continue

        words = command.split()

        if len(words) < 2:
            print("❌ Invalid command format. Try again.")
            continue

        number_word = words[-1]
        if number_word.isdigit():
            focus_number = int(number_word)
        else:
            focus_number = word_to_number(number_word)

        if focus_number is None:
            print("❌ Number not recognized. Try again.")
            continue

        focus_label = ' '.join(words[:-1])
        print(f"🎯 Focus set to: {focus_label} {focus_number}")


###########################
# Start Command Thread
###########################
threading.Thread(target=command_listener, daemon=True).start()


###########################
# Main Loop
###########################
print("\n🟢 You can type anytime to change focus (e.g., 'person 1' or 'cell phone 2').")
print("🔴 Press 'Q' to quit.\n")

while True:
    ret, frame_high = cap.read()
    if not ret:
        print("❌ Frame capture failed.")
        break

    frame_high = cv2.resize(frame_high, high_res_size)
    frame_low = cv2.resize(frame_high, low_res_size, interpolation=cv2.INTER_LINEAR)
    frame_low = cv2.resize(frame_low, high_res_size, interpolation=cv2.INTER_NEAREST)
    output_frame = frame_low.copy()

    # Inference start
    t0 = time.time()
    results = model(frame_high)
    t1 = time.time()

    inference_times.append(t1 - t0)
    frame_count += 1

    detections = results.pandas().xyxy[0]
    label_counter = {}
    label_positions = {}

    # Organize detections
    for _, row in detections.iterrows():
        xmin, ymin, xmax, ymax = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
        label = row['name'].lower()
        confidence = row['confidence']
        x_center = (xmin + xmax) // 2

        if label not in label_positions:
            label_positions[label] = []

        label_positions[label].append({
            'bbox': (xmin, ymin, xmax, ymax),
            'x_center': x_center,
            'confidence': confidence
        })

    # Sort and label detections
    for label, items in label_positions.items():
        items.sort(key=lambda d: d['x_center'])
        label_counter[label] = 0

        for idx, item in enumerate(items):
            label_counter[label] += 1
            label_instance = f"{label} {label_counter[label]}"
            xmin, ymin, xmax, ymax = item['bbox']

            # Draw box and label
            cv2.rectangle(output_frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(output_frame, f'{label_instance}', (xmin, ymin - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # If focus matches, replace low-res patch with high-res
            if label == focus_label and label_counter[label] == focus_number:
                patch = frame_high[ymin:ymax, xmin:xmax]
                output_frame[ymin:ymax, xmin:xmax] = patch

    cv2.imshow('Live Focus with Command', output_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Exiting program.")
        break

cap.release()
cv2.destroyAllWindows()

###########################
# Performance Summary
###########################
end_time = time.time()
total_time = end_time - start_time
avg_fps = frame_count / total_time
avg_inference_time = np.mean(inference_times)
ram_usage = psutil.virtual_memory().percent

print("\n===== Performance Logs =====")
print(f"Total Frames: {frame_count}")
print(f"Total Time: {total_time:.2f} seconds")
print(f"Average FPS: {avg_fps:.2f}")
print(f"Average YOLOv5 Inference Time: {avg_inference_time:.3f} seconds")
print(f"RAM Usage: {ram_usage}%")
