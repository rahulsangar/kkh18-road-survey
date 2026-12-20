# KKH-18 Road Survey (phone-based AI road damage survey)

A smartphone survey tool for rural roads: detect potholes and cracks, tag them with GPS, grade severity, and export GeoJSON for repair planning.

Built for the Kanniyakumari Hackathon (problem KKH-18) and as an idea for the iQOO Builders Cup.
Note for the iQOO Cup: its rules say work must be original and built during the Cup. Keep a clear record of what existed beforehand (the laptop experiments below) and what is built during the event.

## Status
- [x] Laptop setup (Python venv, ultralytics, OpenCV)
- [x] First YOLOv8n model trained on a small Roboflow pothole dataset (~600 images) in Colab
- [x] Accelerometer jolt counter prototype (`src/jolt_detect.py`, tested on synthetic data only)
- [ ] Validate the model on real road video (mAP and false alarms not yet checked)
- [ ] GPS sync, road length, GeoJSON export
- [ ] Export model to TFLite and build the Android app
- [ ] Combine camera + accelerometer into a severity score

## Setup
```
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Run
```
python src/detect.py road.mp4 --conf 0.1
python src/jolt_detect.py ride.csv --time-col time --axis-col z
```
`src/jolt_detect.py` thresholds are starting values. Calibrate them with your own smooth-road and rough-road test rides.

## Plan
1. Camera model finds a pothole at time T.
2. Accelerometer spike near T confirms it and gives a severity (minor / medium / major).
3. Save with GPS; export GeoJSON with a severity field; show on a map.

## Credits and data
- Dataset: a Roboflow Universe pothole dataset (record its name and license here).
- Possible later data: RDD2022 (Arya et al.), cite if used.
- Related public projects studied (ideas only): government PMGSY AI road-video trials, "Dear Gormint" (jolt-based pothole billing app). Check licenses before reusing any code.
