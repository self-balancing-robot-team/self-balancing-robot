import matplotlib.pyplot as plt
import numpy as np

from robot_model import RobotParams, WheeledRobotModel


def rk4_step(model: WheeledRobotModel, state: np.ndarray, u: float, dt: float, substeps: int = 5) -> np.ndarray:
    """Advance coupled wheeled dynamics by dt holding u constant."""
    h = dt / substeps
    y = state.astype(float).copy()
    for _ in range(substeps):
        tau1 = model.motor_torque(u, y[1], y[3])
        k1 = model.derivatives(y, tau1)

        y2 = y + 0.5 * h * k1
        tau2 = model.motor_torque(u, y2[1], y2[3])
        k2 = model.derivatives(y2, tau2)

        y3 = y + 0.5 * h * k2
        tau3 = model.motor_torque(u, y3[1], y3[3])
        k3 = model.derivatives(y3, tau3)

        y4 = y + h * k3
        tau4 = model.motor_torque(u, y4[1], y4[3])
        k4 = model.derivatives(y4, tau4)

        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def run_balance_sim(
    theta0_deg: float = 5.0,
    t_end: float = 10.0,
    dt: float = 0.005,
    kp: float = 10.0,
    kd: float = 0.6,
    kx: float = 0.5,
    kv: float = 1.5,
    fall_limit_deg: float = 45.0,
):
    params = RobotParams(r_motor=11.5)
    model = WheeledRobotModel(params)

    n_steps = int(round(t_end / dt))
    state = np.array([0.0, 0.0, np.deg2rad(theta0_deg), 0.0], dtype=float)

    t_list = []
    x_list = []
    theta_deg_list = []
    u_list = []

    t_curr = 0.0
    for _ in range(n_steps):
        x, x_dot, theta, theta_dot = state
        theta_deg = float(np.rad2deg(theta))

        if abs(theta_deg) > fall_limit_deg:
            break

        u = float(np.clip(kp * theta + kd * theta_dot + kx * x + kv * x_dot, -1.0, 1.0))

        t_list.append(t_curr)
        x_list.append(x)
        theta_deg_list.append(theta_deg)
        u_list.append(u)

        state = rk4_step(model, state, u=u, dt=dt, substeps=5)
        t_curr += dt
    else:
        x, x_dot, theta, theta_dot = state
        theta_deg = float(np.rad2deg(theta))
        u_final = float(np.clip(kp * theta + kd * theta_dot + kx * x + kv * x_dot, -1.0, 1.0))
        t_list.append(t_curr)
        x_list.append(x)
        theta_deg_list.append(theta_deg)
        u_list.append(u_final)

    return (
        np.array(t_list, dtype=float),
        np.array(theta_deg_list, dtype=float),
        np.array(u_list, dtype=float),
        np.array(x_list, dtype=float),
    )


if __name__ == "__main__":
    kp, kd, kx, kv = 10.0, 0.6, 0.5, 1.5

    # 1. Full state feedback: PD + position & wheel speed
    t_full, theta_full, u_full, x_full = run_balance_sim(
        theta0_deg=5.0, t_end=10.0, dt=0.005, kp=kp, kd=kd, kx=kx, kv=kv
    )

    # 2. PD only (Kx = Kv = 0), stopping if |theta| > 45 deg
    t_pd, theta_pd, u_pd, x_pd = run_balance_sim(
        theta0_deg=5.0, t_end=10.0, dt=0.005, kp=kp, kd=kd, kx=0.0, kv=0.0, fall_limit_deg=45.0
    )

    print(
        f"PD + Wheel Speed (Kp={kp}, Kd={kd}, Kx={kx}, Kv={kv}) -> "
        f"End θ: {theta_full[-1]:.2f} deg | End x: {x_full[-1]*1000:.1f} mm | Max |u|: {np.max(np.abs(u_full)):.2f}",
        flush=True,
    )
    print(
        f"PD Only          (Kp={kp}, Kd={kd}, Kx=0.0, Kv=0.0) -> "
        f"Stopped at t={t_pd[-1]:.2f} s | θ: {theta_pd[-1]:.2f} deg | x: {x_pd[-1]:.2f} m",
        flush=True,
    )

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    ax1.plot(t_full, theta_full, label="PD + Wheel Speed (Kp=10, Kd=0.6, Kx=0.5, Kv=1.5)", linewidth=1.8)
    ax1.plot(t_pd, theta_pd, "--", color="tab:gray", label="PD Only (Kx=0, Kv=0, stops >45°)")
    ax1.axhline(2.0, linestyle=":", color="tab:red", linewidth=0.9, label="±2° Target Band")
    ax1.axhline(-2.0, linestyle=":", color="tab:red", linewidth=0.9)
    ax1.set_ylabel("Tilt θ (deg)")
    ax1.set_title("Wheeled Robot Balance: PD Only vs. PD + Position/Speed Feedback (r_motor = 11.5 Ω)")
    ax1.legend(loc="upper right")
    ax1.grid(True)

    ax2.plot(t_full, u_full, color="tab:orange", label="u (PD + Speed)", linewidth=1.8)
    ax2.plot(t_pd, u_pd, "--", color="tab:gray", label="u (PD Only)")
    ax2.set_ylabel("Control u [-1, 1]")
    ax2.legend(loc="upper right")
    ax2.grid(True)

    ax3.plot(t_full, x_full, color="tab:green", label="x (PD + Speed)", linewidth=1.8)
    ax3.plot(t_pd, x_pd, "--", color="tab:gray", label="x (PD Only, stops >45°)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Position x (m)")
    ax3.legend(loc="upper right")
    ax3.grid(True)

    plt.tight_layout()
    plt.savefig("pid_balance_plot.png")
    plt.show()