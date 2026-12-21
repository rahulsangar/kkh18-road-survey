"""Step 1 of the GPS pipeline: run the model on a video and save every detection with its video time.

Usage:
    python src/detect_video.py road_small.mp4 --model models/best.pt --conf 0.25 --stride 3
Output: detections.csv  (time_s, class, conf, x1, y1, x2, y2)

--stride 3 means "look at every 3rd frame" (faster, and enough for a moving bike).
"""
import argparse
import csv
import cv2
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--model", default="models/best.pt")
p.add_argument("--conf", type=float, default=0.25)
p.add_argument("--stride", type=int, default=3)
p.add_argument("--out", default="detections.csv")
a = p.parse_args()

cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
cap.release()
print(f"Video fps: {fps:.2f}, looking at every {a.stride} frame(s)")

model = YOLO(a.model)
rows = 0
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "class", "conf", "x1", "y1", "x2", "y2"])
    for i, r in enumerate(model.predict(source=a.video, conf=a.conf, vid_stride=a.stride, stream=True, verbose=False)):
        t = i * a.stride / fps
        for box in r.boxes:
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0]]
            w.writerow([round(t, 3), model.names[int(box.cls[0])], round(float(box.conf[0]), 3), x1, y1, x2, y2])
            rows += 1
print(f"Saved {rows} detections to {a.out}")
