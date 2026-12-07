import numpy as np
from scipy.spatial.distance import cdist

class CentroidTracker:
    """
    Simple but effective centroid-based tracker.
    Similar spirit to SORT / ByteTrack (association by distance).
    """

    def __init__(self, max_disappeared=30, max_distance=80):
        self.next_object_id = 0
        self.objects = {}          # object_id -> centroid
        self.disappeared = {}      # object_id -> frames disappeared
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.history = {}          # object_id -> list of centroids (for behaviour)

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.history[self.next_object_id] = [centroid]
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]
        if object_id in self.history:
            del self.history[object_id]

    def update(self, rects):
        """
        rects: list of [x1, y1, x2, y2]
        Returns: dict {object_id: (centroid, bbox)}
        """
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return {}

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x1, y1, x2, y2) in enumerate(rects):
            cx = int((x1 + x2) / 2.0)
            cy = int((y1 + y2) / 2.0)
            input_centroids[i] = (cx, cy)

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            D = cdist(np.array(object_centroids), input_centroids)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                self.history[object_id].append(input_centroids[col])
                # Keep history manageable
                if len(self.history[object_id]) > 90:
                    self.history[object_id] = self.history[object_id][-90:]

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(D.shape[0])).difference(used_rows)
            unused_cols = set(range(D.shape[1])).difference(used_cols)

            if D.shape[0] >= D.shape[1]:
                for row in unused_rows:
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)
            else:
                for col in unused_cols:
                    self.register(input_centroids[col])

        # Return current tracked objects with their latest bbox
        result = {}
        for object_id, centroid in self.objects.items():
            # Find closest current rect for bbox
            best_idx = None
            best_dist = float("inf")
            for i, (x1, y1, x2, y2) in enumerate(rects):
                cx = int((x1 + x2) / 2.0)
                cy = int((y1 + y2) / 2.0)
                dist = np.linalg.norm(np.array(centroid) - np.array([cx, cy]))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
            if best_idx is not None and best_dist < self.max_distance * 1.5:
                result[object_id] = {
                    "centroid": centroid.tolist(),
                    "bbox": rects[best_idx],
                    "history_len": len(self.history.get(object_id, []))
                }
        return result
