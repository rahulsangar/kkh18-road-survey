Made-up test data (NOT a real ride): a 60 s ride north at ~10 m/s near Bengaluru, with 6 fake detections.
Expected result: route about 0.6 km, 3 damage events placed on the map, 1 skipped (outside the GPS time range).
Run from the repo root:
    python src/gps_sync.py --track tests/sample_ride.gpx --detections tests/sample_detections.csv --out tests/result.geojson --html tests/map.html
