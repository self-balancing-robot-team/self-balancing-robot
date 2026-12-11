from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from robot_model import WheeledRobotModel


def run_fall_test(theta0_deg: float = 5.0, threshold_deg: float = 30.0, t_max: float = 1.0):
    model = WheeledRobotModel()
    y0 = np.array([0.0, 0.0, np.deg2rad(theta0_deg), 0.0], dtype=float)
    threshold_rad = np.deg2rad(threshold_deg)

    def hit_threshold(_t, y):
        return y[2] - threshold_rad

    hit_threshold.terminal = False
    hit_threshold.direction = 1

    t_eval = np.linspace(0.0, t_max, 2001)
    sol = solve_ivp(
        lambda _t, y: model.derivatives(y, tau=0.0),
        (0.0, t_max),
        y0,
        t_eval=t_eval,
        events=hit_threshold,
        rtol=1e-9,
        atol=1e-11,
    )

    fall_time = float(sol.t_events[0][0]) if len(sol.t_events[0]) > 0 else float("nan")
    print(f"Wheeled robot fall time (5 deg -> 30 deg): {fall_time:.3f} s")

    plt.figure(figsize=(7, 4))
    plt.plot(sol.t, np.rad2deg(sol.y[2]), label="Tilt Angle θ (deg)")
    plt.axhline(threshold_deg, linestyle="--", color="tab:red", label=f"{threshold_deg:.0f}° Fall Threshold")
    if not np.isnan(fall_time):
        plt.axvline(fall_time, linestyle=":", color="tab:green", label=f"t = {fall_time:.3f} s")
    plt.xlabel("Time (s)")
    plt.ylabel("Tilt Angle (deg)")
    plt.title("Wheeled Inverted Pendulum - Passive Fall Test")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path = Path(__file__).with_name("fall_test_plot.png")
    plt.savefig(out_path)
    plt.show()


if __name__ == "__main__":
    run_fall_test()