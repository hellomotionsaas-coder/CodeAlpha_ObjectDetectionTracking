"""SORT: Simple Online and Realtime Tracking (Bewley et al., 2016).

A from-scratch implementation using only NumPy and SciPy:
  * each track has a constant-velocity Kalman filter over the box state
    [cx, cy, area, aspect_ratio, vx, vy, v_area]
  * every frame, predicted track boxes are matched to new detections with the
    Hungarian algorithm on IoU
  * unmatched detections start new tracks; tracks unseen for `max_age`
    frames are deleted; a track is shown only after `min_hits` matches.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and b (M,4); boxes are x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = a[:, None, :], b[None, :, :]
    w = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    h = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = w * h
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def box_to_z(box):
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2, y1 + h / 2, w * h, w / max(h, 1e-6)], dtype=float)


def x_to_box(x):
    cx, cy, s, r = x[:4]
    w = np.sqrt(max(s * r, 0))
    h = s / max(w, 1e-6)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanBoxTracker:
    count = 0

    def __init__(self, box, cls_id, score):
        # State transition: position += velocity each frame.
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1
        self.H = np.eye(4, 7)                       # we only measure [cx, cy, s, r]
        self.R = np.diag([1, 1, 10, 10]).astype(float)
        self.P = np.diag([10, 10, 10, 10, 1e4, 1e4, 1e4]).astype(float)
        self.Q = np.diag([1, 1, 1, 1, 0.01, 0.01, 1e-4]).astype(float)
        self.x = np.zeros(7)
        self.x[:4] = box_to_z(box)

        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.cls_id, self.score = cls_id, score
        self.time_since_update = 0
        self.hits = self.hit_streak = 1
        self.age = 0

    def predict(self):
        if self.x[2] + self.x[6] <= 0:              # keep area positive
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return x_to_box(self.x)

    def update(self, box, cls_id, score):
        y = box_to_z(box) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.cls_id, self.score = cls_id, score

    @property
    def box(self):
        return x_to_box(self.x)


class Sort:
    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age, self.min_hits, self.iou_threshold = max_age, min_hits, iou_threshold
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0

    def update(self, detections: np.ndarray):
        """detections: (N, 6) array of x1, y1, x2, y2, score, class_id.

        Returns a list of (x1, y1, x2, y2, track_id, class_id, score).
        """
        self.frame_count += 1
        detections = np.asarray(detections, dtype=float).reshape(-1, 6)

        predicted = np.array([t.predict() for t in self.trackers]).reshape(-1, 4)
        valid = np.all(np.isfinite(predicted), axis=1)
        self.trackers = [t for t, ok in zip(self.trackers, valid) if ok]
        predicted = predicted[valid]

        iou = iou_matrix(detections[:, :4], predicted)
        # Only let boxes of the same class match each other.
        if len(detections) and len(self.trackers):
            same_cls = detections[:, 5][:, None] == np.array([t.cls_id for t in self.trackers])[None, :]
            iou = iou * same_cls

        matched, unmatched_dets = [], set(range(len(detections)))
        if iou.size:
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.iou_threshold:
                    matched.append((r, c))
                    unmatched_dets.discard(r)

        for d, t in matched:
            self.trackers[t].update(detections[d, :4], int(detections[d, 5]), detections[d, 4])
        for d in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[d, :4], int(detections[d, 5]), detections[d, 4]))

        results = []
        for t in self.trackers:
            if t.time_since_update == 0 and (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                results.append((*t.box, t.id, t.cls_id, t.score))
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return results
