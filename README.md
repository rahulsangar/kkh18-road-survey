# RoadScan: phone-based pothole survey for rural roads

## 1. Theme and problem
Theme: Protecting Two-Wheeler Riders and Pedestrians.
Potholes on rural roads put two-wheeler riders at risk. Repair teams need to know where the damage is and which spots are worst.

## 2. Solution overview
A phone on a two-wheeler records video and GPS. A model detects potholes, and the results are placed on a map and exported as GeoJSON. Intended users: district and panchayat road teams.

## 3. How it works
Video -> `src/detect_video.py` (YOLOv8n) -> detections.csv -> `src/gps_sync.py` (with a GPS track) -> GeoJSON and map.
`src/jolt_detect.py` grades jolts from accelerometer data. It is a separate script and is not yet combined with the camera results.

| Part | Status |
| --- | --- |
| Pothole model | Early prototype (validation mAP50 0.58) |
| GPS matching and GeoJSON export | Runs on made-up test data |
| Jolt detection | Runs on synthetic data |
| Combined severity score, Android app | Not built |

## 4. Setup and run
```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```
The trained weights are included at `models/best.pt`.

```
python src/detect.py pothole.jpg --conf 0.25
python src/detect_video.py road.mp4 --model models/best.pt --stride 3
python src/gps_sync.py --track ride.gpx --detections detections.csv --out result.geojson --html map.html
python src/jolt_detect.py ride.csv --time-col time --axis-col z
```
No model or video needed (made-up test data):
```
python src/gps_sync.py --track tests/sample_ride.gpx --detections tests/sample_detections.csv --out tests/result.geojson --html tests/map.html
```

## 5. Data and components
- Roboflow Universe pothole dataset, about 600 images. Name, link and license: [ADD]
- Libraries: Ultralytics YOLOv8 (AGPL-3.0), OpenCV, NumPy, pandas, gpxpy, folium.
- Hardware: a smartphone and a handlebar mount (assumed cost Rs 300-800).
- Sample photo `pothole.jpg` source: [ADD]
- Related public projects studied (ideas only): government PMGSY AI road-video trials, "Dear Gormint" (jolt-based pothole billing app).

## 6. Results
- Validation set (YOLOv8n, 30 epochs, image size 640): precision 0.63, recall 0.55, mAP50 0.58, mAP50-95 0.23.
- One still photo (`docs/first-test-result.jpg`): four potholes marked, confidence 0.66 to 0.76. This is not an accuracy measure.
- GPS test with made-up data: 0.599 km route, 3 events placed, 1 skipped as outside the GPS time range.
- Not measured: performance on local road video.
- Not tested, possible failure cases: night, rain, water-filled potholes, shadows, motion blur.

## 7. Demo and pitch links
- Demo video: [ADD or delete]
- Pitch deck: [ADD or delete]

## 8. Team (Phoenix)
| Member | Built |
| --- | --- |
| Rahul S | [ADD] |
| Calan Richard T | [ADD] |
| V S Kavin | [ADD] |

## Prior work
This project was also prepared for the Kanniyakumari Hackathon (problem KKH-18) and the iQOO Builders Cup.
