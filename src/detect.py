"""Run the trained pothole/crack model on an image or video.

Usage:
    python src/detect.py road.mp4
    python src/detect.py pothole.jpg --conf 0.1
Output is saved under runs/detect/predict*/
"""
import argparse
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("source", help="image or video path")
p.add_argument("--model", default="models/best.pt")
p.add_argument("--conf", type=float, default=0.25)
a = p.parse_args()

model = YOLO(a.model)
model.predict(source=a.source, save=True, conf=a.conf)
print("Done. Check the runs/detect folder.")
