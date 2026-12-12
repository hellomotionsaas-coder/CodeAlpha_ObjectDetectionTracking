# CodeAlpha – Object Detection and Tracking

Task 4 of the CodeAlpha Artificial Intelligence internship.

Real-time object detection and multi-object tracking on a webcam or video file. **YOLOv8** detects objects in each frame, and **SORT** (written from scratch in `sort.py`) gives each object a stable ID that it keeps from frame to frame.

## How it works
1. **Video input**: OpenCV reads frames from a webcam or a video file.
2. **Detection**: a YOLOv8n model pre-trained on COCO (80 classes, e.g. person, car, dog) returns a box, a confidence score and a class for every object in the frame.
3. **Tracking (SORT)**:
   - each tracked object has a **Kalman filter** that predicts where its box will be in the next frame, assuming constant velocity
   - new detections are matched to the predicted boxes with the **Hungarian algorithm**, using IoU (box overlap) as the score; boxes only match objects of the same class
   - a detection that matches nothing starts a new track; a track that goes 30 frames without a match is deleted; a track is shown only after 3 matches, which filters out flickering false detections
4. **Display**: each object gets a box, a label like `#ID class confidence` and a coloured trail showing its recent path. The top bar shows FPS, the number of objects in the frame and the number of unique IDs so far.

## Run it
```bash
pip install -r requirements.txt
python detect_track.py                                   # webcam
python detect_track.py --source traffic.mp4              # video file
python detect_track.py --source traffic.mp4 --save out.mp4
python detect_track.py --classes person car --conf 0.4   # only some classes
```
Press **Q** or **Esc** to quit. The YOLOv8n weights (6 MB) download automatically the first time you run it.

## Tech
Python · OpenCV · Ultralytics YOLOv8 · NumPy · SciPy (Hungarian algorithm) · Kalman filter / SORT
