import argparse
import csv
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sim"))
from pid_balance import rk4_step
from robot_model import RobotParams, WheeledRobotModel


def load_run_csv(csv_path: str):
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV file is empty: {csv_path}")

    t_real = np.array([float(r["t_s"]) for r in rows], dtype=float)
    t_rel = t_real - t_real[0]

    fieldnames = set(rows[0].keys())
    if "theta_deg" in fieldnames:
        th_real_deg = np.array([float(r["theta_deg"]) for r in rows], dtype=float)
        theta0_rad = float(np.deg2rad(th_real_deg[0]))
    elif "theta_rad" in fieldnames:
        th_rad = np.array([float(r["theta_rad"]) for r in rows], dtype=float)
        theta0_rad = float(th_rad[0])
        th_real_deg = np.rad2deg(th_rad)
    else:
        th_rad = np.array([float(r["theta"]) for r in rows], dtype=float)
        theta0_rad = float(th_rad[0])
        th_real_deg = np.rad2deg(th_rad)

    return t_rel, theta0_rad, th_real_deg


def main():
    parser = argparse.ArgumentParser(description="Overlay simulated tilt-only PD vs recorded CSV run")
    parser.add_argument("--csv", type=str, default="", help="Path to CSV in data/real_runs")
    parser.add_argument("--kp", type=float, default=20.0)
    parser.add_argument("--kd", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.005)
    args = parser.parse_args()

    csv_path = args.csv
    if not csv_path:
        files = sorted(glob.glob(os.path.join("data", "real_runs", "*.csv")))
        if not files:
            raise FileNotFoundError("No CSV found in data/real_runs/. Record one from dashboard.py first.")
        csv_path = files[-1]

    t_rel, theta0_rad, th_real_deg = load_run_csv(csv_path)

    model = WheeledRobotModel(RobotParams(r=0.0335))
    state = np.array([0.0, 0.0, theta0_rad, 0.0], dtype=float)
    th_sim_deg = []

    for i in range(len(t_rel)):
        th_sim_deg.append(float(np.rad2deg(state[2])))
        dt_step = float(t_rel[i + 1] - t_rel[i]) if i + 1 < len(t_rel) else args.dt
        dt_step = max(1e-4, min(dt_step, 0.05))
        u = float(np.clip(args.kp * state[2] + args.kd * state[3], -1.0, 1.0))
        state = rk4_step(model, state, u=u, dt=dt_step, substeps=5)

    plt.figure(figsize=(9, 4.8))
    plt.plot(t_rel, th_real_deg, label="Recorded θ (deg)", linewidth=1.8)
    plt.plot(t_rel, th_sim_deg, "--", label=f"Simulated Tilt-Only PD (Kp={args.kp}, Kd={args.kd})", linewidth=1.8)
    plt.xlabel("Elapsed Time (s)")
    plt.ylabel("Tilt θ (deg)")
    plt.title(f"Sim vs Real: {os.path.basename(csv_path)}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_img = os.path.splitext(csv_path)[0] + "_sim_vs_real.png"
    plt.savefig(out_img, dpi=150)
    plt.show()


if __name__ == "__main__":
    main()