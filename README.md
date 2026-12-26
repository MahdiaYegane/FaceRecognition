# Face Detection Demo

Despite the repository name, the current script performs face detection in a video; it does not identify or recognize people. It uses cvzone's face detector and displays detected face boxes.

## Requirements

- Python 3
- OpenCV, cvzone, and MediaPipe
- A video file (the script currently reads a local file)

```bash
python -m pip install opencv-python cvzone mediapipe
```

## Run

Update the video path in `faceDetector.py`, then run:

```bash
python faceDetector.py
```

Press **Q** to stop playback.
