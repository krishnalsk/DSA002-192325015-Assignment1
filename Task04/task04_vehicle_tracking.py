"""
Task 04: Intelligent Vehicle Recognition and Real-Time Tracking System
Course: DSA02 - Computer Vision with OpenCV (CO1)
Student: MADDIRALA BALAMURALI KRISHNA (192325015)
"""

import csv
import math
import os
from collections import OrderedDict
import cv2
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "inputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Calibration constant: 1 pixel = 0.08 meters on road plane, video at 30 FPS
METERS_PER_PIXEL = 0.08
FPS = 30.0


def generate_traffic_video(video_path: str, num_frames: int = 180) -> None:
    """Create a synthetic 800x450 multi-lane traffic junction video with occlusion & shadow zones."""
    width, height = 800, 450
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, FPS, (width, height))

    rng = np.random.default_rng(42)
    road_noise = rng.integers(-8, 9, (height, width, 3), dtype=np.int16)

    # Vehicle definitions: (name, w, h, color_bgr, y_lane, x0, vx_px_per_frame)
    vehicles = [
        ("Car_A", 64, 34, (40, 120, 220), 145, -80.0, 4.8),
        ("Bus_B", 118, 46, (30, 190, 230), 210, -160.0, 3.4),
        ("Moto_C", 34, 18, (220, 180, 40), 185, 840.0, -5.6),
        ("Car_D", 68, 36, (180, 70, 90), 290, 860.0, -4.4),
        ("Car_E", 62, 32, (70, 200, 110), 145, -340.0, 5.0),
        ("Bus_F", 122, 48, (200, 100, 40), 290, 1120.0, -3.6),
    ]

    for f_idx in range(num_frames):
        # Base asphalt background
        frame = np.full((height, width, 3), (62, 62, 66), dtype=np.int16)
        frame = np.clip(frame + road_noise, 0, 255).astype(np.uint8)

        # Grass shoulders
        frame[0:95, :] = (45, 95, 45)
        frame[365:height, :] = (45, 95, 45)

        # Road borders & dashed lane dividers
        cv2.line(frame, (0, 95), (width, 95), (220, 220, 220), 3)
        cv2.line(frame, (0, 365), (width, 365), (220, 220, 220), 3)
        cv2.line(frame, (0, 235), (width, 235), (0, 200, 240), 2)
        for dx in range(0, width, 50):
            cv2.line(frame, (dx, 165), (dx + 26, 165), (235, 235, 235), 2)
            cv2.line(frame, (dx, 300), (dx + 26, 300), (235, 235, 235), 2)

        # Varying illumination: shadow band across x in [220, 340]
        shadow_roi = frame[95:365, 220:340].astype(np.float32) * 0.62
        frame[95:365, 220:340] = np.clip(shadow_roi, 0, 255).astype(np.uint8)

        # Draw moving vehicles
        for _, vw, vh, color, vy, x0, vx in vehicles:
            cx = int(x0 + vx * f_idx)
            if -vw <= cx <= width + vw:
                x1, y1 = cx - vw // 2, vy - vh // 2
                x2, y2 = cx + vw // 2, vy + vh // 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), 1)
                # Windshield detail
                ws_x1 = x1 + int(0.62 * vw) if vx > 0 else x1 + int(0.15 * vw)
                ws_x2 = ws_x1 + int(0.22 * vw)
                cv2.rectangle(frame, (ws_x1, y1 + 4), (ws_x2, y2 - 4), (190, 220, 240), -1)

        # Overhead gantry occlusion bar at x in [500, 545]
        cv2.rectangle(frame, (500, 75), (545, 385), (40, 40, 45), -1)
        cv2.putText(frame, "GANTRY", (496, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)

        writer.write(frame)
    writer.release()


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Apply Gaussian denoising and CLAHE contrast enhancement in LAB space."""
    denoised = cv2.GaussianBlur(frame, (5, 5), 0)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def classify_vehicle(w: int, h: int) -> str:
    """Classify detected vehicle bounding box by area and width."""
    area = w * h
    if area < 950 or w < 48:
        return "Motorcycle"
    if area > 4200 or w > 95:
        return "Bus/Truck"
    return "Car"


class CentroidTracker:
    """Nearest-centroid tracker with occlusion tolerance."""

    def __init__(self, max_disappeared: int = 18, max_distance: float = 65.0):
        self.next_id = 1
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.classes = OrderedDict()
        self.trajectories = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid: tuple[int, int], cls_name: str, frame_idx: int) -> int:
        obj_id = self.next_id
        self.next_id += 1
        self.objects[obj_id] = centroid
        self.disappeared[obj_id] = 0
        self.classes[obj_id] = cls_name
        self.trajectories[obj_id] = [(frame_idx, centroid[0], centroid[1])]
        return obj_id

    def deregister(self, obj_id: int) -> None:
        del self.objects[obj_id]
        del self.disappeared[obj_id]

    def update(self, detections: list[tuple[int, int, int, int, str]], frame_idx: int):
        if len(detections) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        input_centroids = np.array(
            [(x + w // 2, y + h // 2) for (x, y, w, h, _) in detections], dtype=np.float32
        )

        if len(self.objects) == 0:
            for i, (_, _, _, _, cls_name) in enumerate(detections):
                self.register(tuple(map(int, input_centroids[i])), cls_name, frame_idx)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()), dtype=np.float32)

        # Pairwise Euclidean distance matrix
        dists = np.linalg.norm(object_centroids[:, None, :] - input_centroids[None, :, :], axis=2)
        rows = dists.min(axis=1).argsort()
        cols = dists.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols or dists[r, c] > self.max_distance:
                continue
            obj_id = object_ids[r]
            centroid = tuple(map(int, input_centroids[c]))
            self.objects[obj_id] = centroid
            self.disappeared[obj_id] = 0
            self.classes[obj_id] = detections[c][4]
            self.trajectories[obj_id].append((frame_idx, centroid[0], centroid[1]))
            used_rows.add(r)
            used_cols.add(c)

        for r in set(range(len(object_ids))) - used_rows:
            obj_id = object_ids[r]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self.deregister(obj_id)

        for c in set(range(len(detections))) - used_cols:
            self.register(tuple(map(int, input_centroids[c])), detections[c][4], frame_idx)

        return self.objects


def run_task04() -> None:
    real_video_path = os.path.join(INPUT_DIR, "real_traffic.mp4")
    if os.path.exists(real_video_path):
        video_path = real_video_path
    else:
        video_path = os.path.join(INPUT_DIR, "traffic_junction.mp4")
        generate_traffic_video(video_path)

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=36, detectShadows=True)
    tracker = CentroidTracker(max_disappeared=12, max_distance=75.0)

    out_video_path = os.path.join(OUTPUT_DIR, "tracked_traffic.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 11))

    frame_idx = 0
    saved_preproc = False
    saved_track_fig = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        enhanced = preprocess_frame(frame)

        if frame_idx == 60 and not saved_preproc:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
            axes[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            axes[0].set_title("Original Real Traffic Frame")
            axes[0].axis("off")
            axes[1].imshow(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
            axes[1].set_title("Preprocessed Frame (Gaussian + CLAHE)")
            axes[1].axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "frame_01_preprocessed.png"), dpi=160)
            plt.close(fig)
            saved_preproc = True

        fg_mask = bg_sub.apply(enhanced)
        # Remove MOG2 shadow gray pixels (value 127), keep only definite foreground (255)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if y < int(0.12 * height) or w * h < 650:
                continue
            cls_name = classify_vehicle(w, h)
            detections.append((x, y, w, h, cls_name))

        active_objects = tracker.update(detections, frame_idx)
        annotated = frame.copy()

        palette = [
            (0, 255, 140), (255, 180, 0), (0, 200, 255),
            (255, 90, 180), (140, 255, 60), (80, 140, 255),
        ]

        # Match detections to nearest active track for consistent per-ID color & box
        det_boxes = {}
        for obj_id, (cx, cy) in active_objects.items():
            best_box = None
            best_d = 1e9
            for (x, y, w, h, cls_name) in detections:
                d = math.hypot((x + w / 2) - cx, (y + h / 2) - cy)
                if d < best_d:
                    best_d = d
                    best_box = (x, y, w, h, cls_name)
            if best_box and best_d < 45:
                det_boxes[obj_id] = best_box

        for obj_id, (cx, cy) in active_objects.items():
            color = palette[obj_id % len(palette)]
            pts = tracker.trajectories[obj_id]
            cls_name = tracker.classes[obj_id]
            speed_kmh = 0.0
            if len(pts) >= 4:
                f0, x0, y0 = pts[max(0, len(pts) - 8)]
                f1, x1, y1 = pts[-1]
                dt = max((f1 - f0) / fps, 1e-4)
                dist_m = math.hypot(x1 - x0, y1 - y0) * METERS_PER_PIXEL
                speed_kmh = (dist_m / dt) * 3.6

            # Draw trajectory polyline
            poly = np.array([(p[1], p[2]) for p in pts[-25:]], dtype=np.int32)
            if len(poly) > 1:
                cv2.polylines(annotated, [poly], False, color, 2, cv2.LINE_AA)

            if obj_id in det_boxes:
                x, y, w, h, _ = det_boxes[obj_id]
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
                lx, ly = max(4, x), max(54, y - 6)
            else:
                lx, ly = max(4, cx - 50), max(54, cy - 14)

            cv2.circle(annotated, (cx, cy), 4, color, -1)
            label = f"ID {obj_id} | {cls_name} | {speed_kmh:.1f} km/h"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(annotated, (lx, ly - th - 6), (lx + tw + 8, ly + 2), color, -1)
            cv2.putText(annotated, label, (lx + 4, ly - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 1, cv2.LINE_AA)

        # Clean header bar
        cv2.rectangle(annotated, (0, 0), (width, 36), (20, 24, 32), -1)
        cv2.putText(annotated, f"Frame: {frame_idx}   |   Active Vehicles: {len(active_objects)}   |   Source: real_traffic.mp4",
                    (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        out_writer.write(annotated)

        if frame_idx == 220 and not saved_track_fig:
            fig, ax = plt.subplots(figsize=(10, 5.6))
            ax.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            ax.set_title("Task 04 (Real Video): Multi-Vehicle Detection, ID Tracking & Trajectories")
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "frame_02_tracking_trajectories.png"), dpi=160)
            plt.close(fig)
            saved_track_fig = True

        frame_idx += 1

    cap.release()
    out_writer.release()

    # Export tracking metrics CSV (filter out short noise tracks < 10 frames)
    csv_path = os.path.join(OUTPUT_DIR, "tracking_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Track_ID", "Vehicle_Class", "Frames_Tracked", "Direction", "Avg_Speed_kmh"])
        for obj_id, pts in tracker.trajectories.items():
            if len(pts) < 10:
                continue
            f0, x0, y0 = pts[0]
            f1, x1, y1 = pts[-1]
            dt = max((f1 - f0) / fps, 1e-4)
            dist_m = math.hypot(x1 - x0, y1 - y0) * METERS_PER_PIXEL
            avg_speed = (dist_m / dt) * 3.6
            direction = "Rightbound" if (x1 - x0) >= 0 else "Leftbound"
            writer.writerow([obj_id, tracker.classes[obj_id], len(pts), direction, f"{avg_speed:.2f}"])

    print(f"[Task 04] Processed {frame_idx} frames from {os.path.basename(video_path)}. Total tracks: {len(tracker.trajectories)}")
    print(f"[Task 04] Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_task04()
