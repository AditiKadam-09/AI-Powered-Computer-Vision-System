# 👁️ AI-Powered Computer Vision System

A real-time webcam pipeline that detects objects, recognises faces, reads emotions, estimates age and gender, and can estimate scene depth, with live FPS and memory stats on screen.


## Features
- **Object detection** with YOLOv5s (confidence threshold 0.5)
- **Face recognition** against photos you place in `known_faces/`, with a prompt to save unknown people
- **Emotion detection** with FER (MTCNN) and DeepFace
- **Age and gender estimation** with Caffe models
- **Focus commands** to track one object, e.g. `person 1`, `bottle two`, or `reset`
- **Depth estimation** with Depth Anything (small) via Hugging Face Transformers
- **MediaPipe demos** for face mesh, holistic, pose and palm detection
- **Performance logging**: FPS and RAM usage on the video overlay

## Main script and demos
| File | What it does |
|---|---|
| `final_3.py` | Full pipeline: YOLOv5, face recognition, emotion, age/gender, focus commands |
| `combined_code.py` | MediaPipe holistic landmarks with background blur and performance logging |
| `depth_estimator.py` | Webcam depth map with Depth Anything (small) |
| `resolution_optimization.py` | YOLOv5 pipeline experiments for real-time performance |
| `face_detection.py`, `face_mesh.py`, `holistic_model.py`, `palm_detection.py`, `pose_estimation.py` | Single-feature MediaPipe demos |
| `emotion_detection.py`, `age_gender.py`, `predictor_age.py`, `predictor_gender.py` | Emotion, age and gender experiments |

## Tech stack
Python · OpenCV · PyTorch (YOLOv5) · MediaPipe · DeepFace · FER · face_recognition · Hugging Face Transformers

## Setup
1. Clone the repo:
   ```bash
   git clone https://github.com/AditiKadam-09/AI-Powered-Computer-Vision-System.git
   cd AI-Powered-Computer-Vision-System
   ```
2. Create and activate a virtual environment, then install:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Create a `models/` folder and add the age and gender Caffe files that `final_3.py` loads:
   `deploy_age.prototxt`, `age_net.caffemodel`, `deploy_gender.prototxt`, `gender_net.caffemodel`.
   TODO: add the download links you used.
4. Run it:
   ```bash
   python final_3.py
   ```

`requirements.txt` (create this file; versions are open, so pin the ones that work on your machine):
```
opencv-python
numpy
psutil
torch
mediapipe
deepface
fer
face_recognition
transformers
pillow
```
`face_recognition` needs `dlib`, which can be hard to install on Windows. 

## Controls
| Key / input | Action |
|---|---|
| `q` | Quit |
| `c` | Capture a face to save |
| Type in the terminal | `person 1`, `bottle two` to focus, `reset` to clear |

The first run downloads YOLOv5 through `torch.hub`, so it needs internet.

## Privacy
Face photos saved in `known_faces/` stay on your machine. Do not commit them: add `known_faces/` to `.gitignore`.

## Report
See `FINAL REPORT.docx` for the full write-up.
