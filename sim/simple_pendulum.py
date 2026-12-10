import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# ==========================================
# Fixed-Pivot Simple Pendulum Baseline
# State vector: [theta, theta_dot, phi, phi_dot]
# theta: tilt angle from vertical (rad)
# phi: placeholder wheel angle (rad)
# ==========================================

GRAVITY = 9.81  # Acceleration due to gravity (m/s^2)
LENGTHS_M = [0.25, 0.50]  # Center-of-mass lengths to test (m)
COLORS = ["crimson", "darkorange"]
FALL_THRESHOLD_DEG = 30.0


def pendulum_dynamics(t, state, length):
    theta, theta_dot, phi, phi_dot = state

    # Uncoupled simple pendulum dynamics (u = 0)
    theta_ddot = (GRAVITY / length) * np.sin(theta)
    phi_ddot = 0.0

    return [theta_dot, theta_ddot, phi_dot, phi_ddot]


def run_comparison():
    t_span = (0.0, 2.0)
    t_eval = np.linspace(0.0, 2.0, 200)

    theta_0 = np.deg2rad(5.0)
    initial_state = [theta_0, 0.0, 0.0, 0.0]

    plt.figure(figsize=(8, 5))

    for length, color in zip(LENGTHS_M, COLORS):
        sol = solve_ivp(
            lambda t, y: pendulum_dynamics(t, y, length),
            t_span,
            initial_state,
            t_eval=t_eval,
            max_step=0.01,
        )
        theta_deg = np.rad2deg(sol.y[0])

        exceed_idx = np.where(np.abs(theta_deg) > FALL_THRESHOLD_DEG)[0]
        if len(exceed_idx) > 0:
            fall_time = sol.t[exceed_idx[0]]
            print(f"l = {length:.2f} m: Exceeded {FALL_THRESHOLD_DEG:.0f}° at t = {fall_time:.2f} s")
        else:
            print(f"l = {length:.2f} m: Did not exceed {FALL_THRESHOLD_DEG:.0f}° within {t_span[1]:.1f} s")

        plt.plot(sol.t, theta_deg, label=f"Tilt θ (l = {length:.2f} m)", color=color, linewidth=2)

    plt.axhline(FALL_THRESHOLD_DEG, color="blue", linestyle="--", label="30° Fall Threshold")
    plt.title("Simple Pendulum Baseline - Passive Fall Test (5° Start)")
    plt.xlabel("Time (s)")
    plt.ylabel("Tilt Angle (degrees)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    output_path = "sim/fall_test_plot.png"
    plt.savefig(output_path)
    print(f"Plot saved as {output_path}")
    plt.show()


if __name__ == "__main__":
    run_comparison()