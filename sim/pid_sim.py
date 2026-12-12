from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from robot_model import WheeledRobotModel


def rk4_step(model: WheeledRobotModel, state: np.ndarray, u: float, dt: float, substeps: int = 5) -> np.ndarray:
    """Advance state by dt holding u constant, using sub-stepped RK4."""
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


class PIDController:
    def __init__(self, kp: float, ki: float, kd: float, dt: float, integral_limit: float = 1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.integral_limit = integral_limit
        self.integral = 0.0

    def step(self, theta: float, theta_dot: float) -> float:
        """u = Kp*theta + Ki*integral(theta) + Kd*theta_dot, clipped to [-1, 1]."""
        self.integral = float(np.clip(
            self.integral + theta * self.dt,
            -self.integral_limit,
            self.integral_limit,
        ))
        u_raw = self.kp * theta + self.ki * self.integral + self.kd * theta_dot
        return float(np.clip(u_raw, -1.0, 1.0))


def run_pid_sim(
    theta0_deg: float = 5.0 ,
    t_end: float = 5.0,
    dt_ctrl: float = 0.005,
    kp: float = 35.0,
    ki: float = 0.0,
    kd: float = 5.0,
):
    model = WheeledRobotModel()
    pid = PIDController(kp=kp, ki=ki, kd=kd, dt=dt_ctrl)

    n_steps = int(round(t_end / dt_ctrl))
    state = np.array([0.0, 0.0, np.deg2rad(theta0_deg), 0.0], dtype=float)

    t_log = np.zeros(n_steps + 1, dtype=float)
    x_log = np.zeros(n_steps + 1, dtype=float)
    theta_deg_log = np.zeros(n_steps + 1, dtype=float)
    u_log = np.zeros(n_steps + 1, dtype=float)

    t_curr = 0.0
    for i in range(n_steps):
        _x, _x_dot, theta, theta_dot = state
        u = pid.step(theta=theta, theta_dot=theta_dot)

        t_log[i] = t_curr
        x_log[i] = state[0]
        theta_deg_log[i] = np.rad2deg(theta)
        u_log[i] = u

        state = rk4_step(model, state, u=u, dt=dt_ctrl, substeps=5)
        t_curr += dt_ctrl

    u_final = pid.step(theta=state[2], theta_dot=state[3])
    t_log[-1] = t_curr
    x_log[-1] = state[0]
    theta_deg_log[-1] = np.rad2deg(state[2])
    u_log[-1] = u_final

    return t_log, theta_deg_log, u_log, x_log


if __name__ == "__main__":
    kp, ki, kd = 12.0, 1.0, 1.5
    t, theta_deg, u, x = run_pid_sim(theta0_deg=5.0, t_end=5.0, dt_ctrl=0.005, kp=kp, ki=ki, kd=kd)

    print(f"Gains: Kp={kp}, Ki={ki}, Kd={kd}", flush=True)
    print(f"Start tilt: {theta_deg[0]:.2f} deg | End tilt: {theta_deg[-1]:.2f} deg | Max |tilt|: {np.max(np.abs(theta_deg)):.2f} deg", flush=True)
    print(f"Final x: {x[-1]:.3f} m | Max |u|: {np.max(np.abs(u)):.2f}", flush=True)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 7), sharex=True)

    ax1.plot(t, theta_deg, label="Tilt θ(t) [deg]")
    ax1.axhline(2.0, linestyle="--", color="tab:red", linewidth=0.9, label="±2° Target Band")
    ax1.axhline(-2.0, linestyle="--", color="tab:red", linewidth=0.9)
    ax1.axhline(0.0, linestyle=":", color="gray", linewidth=0.9)
    ax1.set_ylabel("Tilt (deg)")
    ax1.set_title("Wheeled Robot 5 ms PID Balance Simulation")
    ax1.legend(loc="upper right")
    ax1.grid(True)

    ax2.plot(t, u, color="tab:orange", label="Control u(t) [-1, 1]")
    ax2.set_ylabel("u (norm)")
    ax2.legend(loc="upper right")
    ax2.grid(True)

    ax3.plot(t, x, color="tab:green", label="Position x(t) [m]")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("x (m)")
    ax3.legend(loc="upper right")
    ax3.grid(True)

    plt.tight_layout()
    out_path = Path(__file__).with_name("pid_sim_plot.png")
    plt.savefig(out_path)
    plt.show()