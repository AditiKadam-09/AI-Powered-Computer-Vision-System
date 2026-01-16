import cv2
import torch
import numpy as np
import time
import psutil  # For memory usage
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image

# Load model
processor = AutoImageProcessor.from_pretrained("LiheYoung/depth-anything-small-hf")
model = AutoModelForDepthEstimation.from_pretrained("LiheYoung/depth-anything-small-hf")
model.eval()

# Start webcam
cap = cv2.VideoCapture(0)
frame_count = 0
depth_colored = None

# Performance logs
start_time = time.time()
inference_times = []

print("Press ESC to exit...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    resized_frame = cv2.resize(frame, (320, 240))

    # Only run depth estimation every 5th frame
    if frame_count % 5 == 0:
        t0 = time.time()  # Start timer

        # Convert to PIL
        image = Image.fromarray(cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB))
        inputs = processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = model(**inputs)
            depth = outputs.predicted_depth.squeeze().cpu().numpy()

        # Time taken for inference
        t1 = time.time()
        inference_time = t1 - t0
        inference_times.append(inference_time)

        # Normalize and colorize
        depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
        depth_colored = cv2.applyColorMap(depth_normalized.astype(np.uint8), cv2.COLORMAP_INFERNO)

    # Show original and depth map
    cv2.imshow("Webcam Feed", frame)
    if depth_colored is not None:
        cv2.imshow("Depth Map", cv2.resize(depth_colored, (frame.shape[1], frame.shape[0])))

    # Exit condition
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# After loop: show performance logs
end_time = time.time()
total_time = end_time - start_time
avg_fps = frame_count / total_time
avg_inference = np.mean(inference_times)
ram_usage = psutil.virtual_memory().percent

print("\n===== Performance Logs =====")
print(f"Total Frames: {frame_count}")
print(f"Total Time: {total_time:.2f} seconds")
print(f"Average FPS: {avg_fps:.2f}")
print(f"Average Depth Inference Time: {avg_inference:.3f} seconds")
print(f"RAM Usage: {ram_usage}%")
