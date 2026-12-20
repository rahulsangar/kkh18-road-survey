"""Count road 'jolts' (possible potholes) from phone accelerometer data.

Usage:
    python src/jolt_detect.py ride.csv --time-col time --axis-col z

Input: a CSV exported from a sensor-logging app (e.g. Sensor Logger) with a
time column (seconds) and the vertical acceleration column.
Method: remove gravity with a rolling mean, flag spikes above a threshold,
merge spikes closer than --min-gap seconds, then grade severity.
Thresholds are starting values: calibrate them with your own test rides.
"""
import argparse
import pandas as pd


def detect_jolts(df, time_col, axis_col, window_s=1.0, minor=2.0, medium=4.0, major=7.0, min_gap=1.0):
    t = df[time_col].astype(float).to_numpy()
    a = df[axis_col].astype(float)
    dt = float(pd.Series(t).diff().median())
    win = max(int(window_s / dt), 3)
    dyn = a - a.rolling(win, center=True, min_periods=1).mean()  # remove gravity / slow trend
    jolts, last_t = [], -1e9
    for ti, v in zip(t, dyn.to_numpy()):
        mag = abs(v)
        if mag < minor:
            continue
        if ti - last_t < min_gap:
            # same event: keep the strongest peak
            if jolts and mag > jolts[-1]["peak"]:
                jolts[-1]["peak"] = mag
            continue
        jolts.append({"time": ti, "peak": mag})
        last_t = ti
    for j in jolts:
        j["severity"] = "major" if j["peak"] >= major else "medium" if j["peak"] >= medium else "minor"
    return pd.DataFrame(jolts, columns=["time", "peak", "severity"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--time-col", default="time")
    p.add_argument("--axis-col", default="z")
    p.add_argument("--minor", type=float, default=2.0)
    p.add_argument("--medium", type=float, default=4.0)
    p.add_argument("--major", type=float, default=7.0)
    a = p.parse_args()
    out = detect_jolts(pd.read_csv(a.csv), a.time_col, a.axis_col, minor=a.minor, medium=a.medium, major=a.major)
    print(out.to_string(index=False))
    print("\nTotal jolts:", len(out))
    print(out["severity"].value_counts().to_string())


if __name__ == "__main__":
    main()
