"""Step 2 of the GPS pipeline: match detections to GPS positions and export GeoJSON.

Usage:
    python src/gps_sync.py --track ride.gpx --detections detections.csv --out result.geojson
    python src/gps_sync.py --track ride.csv --lat-col latitude --lon-col longitude --time-col time ...

How the sync works
  * The GPS app and the video recording must start at (almost) the same moment.
  * Detections have a video time in seconds (time_s). GPS point time = track start + time_s + offset.
  * --offset shifts the video against the GPS if you started them a few seconds apart
    (positive = video started LATER than the GPS log).
  * If your GPX has absolute times and you know the exact video start (UTC), use --video-start 2026-12-25T10:15:30Z.

Outputs: GeoJSON (route line + one point per pothole event), road length, and an optional map (--html).
Only the standard library, numpy and pandas are required. folium is optional (for --html).
"""
import argparse
import json
import math
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def parse_time(s):
    s = s.strip().replace("Z", "+00:00")
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def load_gpx(path):
    root = ET.parse(path).getroot()
    pts = []
    for el in root.iter():
        if el.tag.split("}")[-1] == "trkpt":
            t = None
            for ch in el:
                if ch.tag.split("}")[-1] == "time":
                    t = parse_time(ch.text)
            pts.append((float(el.attrib["lat"]), float(el.attrib["lon"]), t))
    if not pts or any(p[2] is None for p in pts):
        raise SystemExit("GPX must have <time> on every track point.")
    t0 = pts[0][2]
    return (np.array([(p[2] - t0).total_seconds() for p in pts]),
            np.array([p[0] for p in pts]), np.array([p[1] for p in pts]), t0)


def load_csv(path, time_col, lat_col, lon_col):
    df = pd.read_csv(path)
    col = df[time_col]
    if pd.api.types.is_numeric_dtype(col):
        t = col.to_numpy(dtype=float)
        t = t - t[0]
        if t.max() > 1e6:  # looks like a unix timestamp in ms or ns, rescale
            raise SystemExit("Time column is a large number. Convert it to seconds or ISO time first.")
        t0 = None
    else:
        dts = col.map(parse_time)
        t = np.array([(d - dts.iloc[0]).total_seconds() for d in dts])
        t0 = dts.iloc[0]
    return t, df[lat_col].to_numpy(dtype=float), df[lon_col].to_numpy(dtype=float), t0


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(h))


def merge_events(det, gap_s):
    """The same pothole appears in several frames. Merge hits of the same class closer than gap_s seconds."""
    events = []
    for cls, g in det.sort_values("time_s").groupby("class"):
        cur = None
        for _, r in g.iterrows():
            if cur and r.time_s - cur["last"] <= gap_s:
                cur["last"] = r.time_s
                cur["frames"] += 1
                if r.conf > cur["conf"]:
                    cur["conf"], cur["time_s"] = float(r.conf), float(r.time_s)
            else:
                if cur:
                    events.append(cur)
                cur = {"class": cls, "time_s": float(r.time_s), "last": float(r.time_s), "conf": float(r.conf), "frames": 1}
        if cur:
            events.append(cur)
    return sorted(events, key=lambda e: e["time_s"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--track", required=True, help="GPS track: .gpx or .csv")
    p.add_argument("--detections", required=True, help="detections.csv from detect_video.py")
    p.add_argument("--out", default="result.geojson")
    p.add_argument("--time-col", default="time")
    p.add_argument("--lat-col", default="latitude")
    p.add_argument("--lon-col", default="longitude")
    p.add_argument("--offset", type=float, default=0.0, help="seconds the video started AFTER the GPS log")
    p.add_argument("--video-start", default=None, help="exact video start time (ISO, UTC); needs absolute GPS times")
    p.add_argument("--merge-gap", type=float, default=1.0, help="merge detections closer than this many seconds")
    p.add_argument("--min-conf", type=float, default=0.0)
    p.add_argument("--html", default=None, help="also write an HTML map (needs folium)")
    a = p.parse_args()

    if a.track.lower().endswith(".gpx"):
        t, lat, lon, t0 = load_gpx(a.track)
    else:
        t, lat, lon, t0 = load_csv(a.track, a.time_col, a.lat_col, a.lon_col)

    offset = a.offset
    if a.video_start:
        if t0 is None:
            raise SystemExit("--video-start needs a GPS track with absolute times.")
        offset = (parse_time(a.video_start) - t0).total_seconds()

    seg = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    length_km = float(seg.sum()) / 1000.0

    det = pd.read_csv(a.detections)
    det = det[det["conf"] >= a.min_conf]
    events = merge_events(det, a.merge_gap) if len(det) else []

    feats = [{
        "type": "Feature",
        "properties": {"kind": "route", "length_km": round(length_km, 3)},
        "geometry": {"type": "LineString", "coordinates": [[float(x), float(y)] for y, x in zip(lat, lon)]},
    }]
    skipped = 0
    for e in events:
        gps_t = e["time_s"] + offset
        if gps_t < t[0] or gps_t > t[-1]:
            skipped += 1  # detection falls outside the GPS log
            continue
        la, lo = float(np.interp(gps_t, t, lat)), float(np.interp(gps_t, t, lon))
        feats.append({
            "type": "Feature",
            "properties": {"kind": "damage", "class": e["class"], "confidence": round(e["conf"], 3),
                           "video_time_s": round(e["time_s"], 2), "frames_seen": e["frames"]},
            "geometry": {"type": "Point", "coordinates": [lo, la]},
        })
    with open(a.out, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)

    n = len(feats) - 1
    print(f"Route length: {length_km:.3f} km  ({len(t)} GPS points)")
    print(f"Damage events placed on map: {n}  (skipped outside GPS time range: {skipped})")
    if length_km > 0:
        print(f"Damage per km: {n / length_km:.1f}")
    print("Saved:", a.out)

    if a.html:
        try:
            import folium
        except ImportError:
            print("folium not installed, skipping --html")
            return
        m = folium.Map(location=[float(lat.mean()), float(lon.mean())], zoom_start=16)
        folium.PolyLine(list(zip(lat, lon)), weight=4).add_to(m)
        for f_ in feats[1:]:
            lo, la = f_["geometry"]["coordinates"]
            pr = f_["properties"]
            folium.CircleMarker([la, lo], radius=7, color="red", fill=True,
                                popup=f"{pr['class']} ({pr['confidence']})").add_to(m)
        m.save(a.html)
        print("Saved map:", a.html)


if __name__ == "__main__":
    main()
