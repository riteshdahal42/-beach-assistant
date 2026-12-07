import numpy as np

class RiskEngine:
    """
    Simple behaviour-based risk scoring for Beach Assistant.
    
    Signals considered:
    - Time spent in the same area (lingering)
    - Low movement / almost stationary for long time
    - Sudden change in movement pattern
    - Position near "danger zones" (can be configured)
    """

    def __init__(self):
        self.object_stats = {}  # object_id -> stats

    def update(self, tracked_objects, frame_shape):
        """
        tracked_objects: dict from CentroidTracker
        Returns: list of alerts + updated risk scores
        """
        height, width = frame_shape[:2]
        alerts = []
        results = []

        for object_id, data in tracked_objects.items():
            centroid = data["centroid"]
            history_len = data["history_len"]
            bbox = data["bbox"]

            if object_id not in self.object_stats:
                self.object_stats[object_id] = {
                    "frames_seen": 0,
                    "low_movement_frames": 0,
                    "last_centroid": centroid,
                    "max_risk": 0.0
                }

            stats = self.object_stats[object_id]
            stats["frames_seen"] += 1

            # Movement calculation
            prev = stats["last_centroid"]
            dist = np.linalg.norm(np.array(centroid) - np.array(prev))
            stats["last_centroid"] = centroid

            if dist < 8:  # almost stationary
                stats["low_movement_frames"] += 1
            else:
                stats["low_movement_frames"] = max(0, stats["low_movement_frames"] - 2)

            # === Risk scoring ===
            risk = 0.0
            reasons = []

            # 1. Lingering / low movement for long time
            if stats["low_movement_frames"] > 45:          # ~1.5 sec at 30fps
                risk += 0.35
                reasons.append("Low movement for extended time")
            if stats["low_movement_frames"] > 90:
                risk += 0.25
                reasons.append("Possibly struggling or floating")

            # 2. Time in frame (long presence can be normal, but combined with low movement is bad)
            if history_len > 120 and stats["low_movement_frames"] > 30:
                risk += 0.20
                reasons.append("Long presence with low activity")

            # 3. Position-based (example danger zones - bottom of frame = deeper water)
            cy = centroid[1]
            if cy > height * 0.75:
                risk += 0.15
                reasons.append("Located in deeper zone")

            # Cap risk
            risk = min(risk, 1.0)
            stats["max_risk"] = max(stats["max_risk"], risk)

            level = "low"
            if risk >= 0.7:
                level = "high"
            elif risk >= 0.4:
                level = "medium"

            result = {
                "id": int(object_id),
                "bbox": [int(x) for x in bbox],
                "centroid": [int(c) for c in centroid],
                "risk_score": round(risk, 2),
                "risk_level": level,
                "reasons": reasons,
                "frames_tracked": history_len
            }
            results.append(result)

            if level in ["medium", "high"]:
                alerts.append({
                    "id": int(object_id),
                    "level": level,
                    "score": round(risk, 2),
                    "message": f"Swimmer #{object_id} - {level.upper()} risk: {', '.join(reasons)}"
                })

        # Clean up old objects
        current_ids = set(tracked_objects.keys())
        for oid in list(self.object_stats.keys()):
            if oid not in current_ids:
                del self.object_stats[oid]

        return results, alerts
