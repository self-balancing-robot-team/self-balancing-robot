import numpy as np
import pandas as pd


def main():
    csv_path = "data/day1_imu_still.csv"
    df = pd.read_csv(csv_path)

    print(f"Samples: {len(df)}")
    if len(df) < 2:
        print("Not enough samples to estimate sampling rate.")
        return

    # Estimate sampling rate from timestamps in microseconds (t_us)
    t_us = pd.to_numeric(df["t_us"], errors="coerce").dropna().to_numpy()
    dt_s = np.diff(t_us) / 1e6
    mean_dt_s = float(np.mean(dt_s))

    if mean_dt_s > 0:
        fs_hz = 1.0 / mean_dt_s
        print(f"Mean dt: {mean_dt_s * 1000:.2f} ms | Approx sample rate: {fs_hz:.1f} Hz\n")
    else:
        print(f"Mean dt: {mean_dt_s * 1000:.2f} ms | Approx sample rate: N/A\n")

    # Compute mean (bias/offset) and sample std (noise) for each axis
    channels = ["ax", "ay", "az", "gx", "gy", "gz"]
    for col in channels:
        if col not in df.columns:
            print(f"{col:3s} -> missing column")
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        mean_val = series.mean()
        std_val = series.std(ddof=1)
        print(f"{col:3s} -> mean: {mean_val:9.2f} | std: {std_val:8.2f}")


if __name__ == "__main__":
    main()