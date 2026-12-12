"""CodeAlpha Task 4 - Real-time Object Detection and Tracking.

YOLOv8 (pre-trained on COCO, 80 classes) detects objects in every frame,
and SORT (sort.py) links detections across frames to give each object a
stable tracking ID. Each object's recent path is drawn as a trail.

Usage:
  python detect_track.py                      # webcam 0
  python detect_track.py --source video.mp4   # video file
  python detect_track.py --source video.mp4 --save out.mp4
  python detect_track.py --classes person car --conf 0.4
Press Q or Esc to quit.
"""
import argparse
import time
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

from sort import Sort


def color_for(track_id: int):
    rng = np.random.default_rng(track_id * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam index or path to a video file")
    ap.add_argument("--model", default="yolov8n.pt", help="YOLO weights (downloaded automatically)")
    ap.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
    ap.add_argument("--classes", nargs="*", help="only track these class names, e.g. person car")
    ap.add_argument("--save", help="optional path to save the annotated video (.mp4)")
    ap.add_argument("--no-show", action="store_true", help="don't open a window (for saving only)")
    args = ap.parse_args()

    model = YOLO(args.model)
    names = model.names
    class_filter = None
    if args.classes:
        lookup = {v.lower(): k for k, v in names.items()}
        class_filter = [lookup[c.lower()] for c in args.classes if c.lower() in lookup]

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    writer = None
    if args.save:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
    trails = defaultdict(lambda: deque(maxlen=40))
    seen_ids = set()
    prev = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 1. Detect
        result = model(frame, conf=args.conf, classes=class_filter, verbose=False)[0]
        boxes = result.boxes
        dets = np.hstack([
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy()[:, None],
            boxes.cls.cpu().numpy()[:, None],
        ]) if len(boxes) else np.empty((0, 6))

        # 2. Track
        tracks = tracker.update(dets)

        # 3. Draw
        for x1, y1, x2, y2, tid, cls_id, score in tracks:
            seen_ids.add(tid)
            color = color_for(tid)
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, color, 2)
            label = f"#{tid} {names[cls_id]} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (p1[0], p1[1] - th - 8), (p1[0] + tw + 6, p1[1]), color, -1)
            cv2.putText(frame, label, (p1[0] + 3, p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

            trails[tid].append((int((x1 + x2) / 2), int(y2)))
            pts = list(trails[tid])
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], color, max(1, i // 10 + 1))

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
        prev = now
        hud = f"FPS {fps:4.1f} | objects now: {len(tracks)} | unique IDs: {len(seen_ids)}"
        cv2.rectangle(frame, (0, 0), (len(hud) * 10 + 10, 30), (0, 0, 0), -1)
        cv2.putText(frame, hud, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("CodeAlpha - YOLOv8 + SORT tracking (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Done. Tracked {len(seen_ids)} unique objects.")


if __name__ == "__main__":
    main()
