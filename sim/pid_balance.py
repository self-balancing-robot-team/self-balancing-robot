import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


# --- Coupled Wheel/Cart + Inverted Pendulum Model ---
GRAVITY = 9.81          # m/s^2
LENGTH = 0.25           # pendulum COM length (m)
MASS_PEND = 0.8         # pendulum/body mass (kg)
MASS_WHEEL = 0.3        # wheel/base mass (kg)
WHEEL_RADIUS = 0.05     # wheel radius (m)
MAX_TORQUE = 1.5        # N*m cap on motor output


def motor_torque(cmd: float) -> float:
    """Clamp control command to physical motor torque limits."""
    return float(np.clip(cmd, -MAX_TORQUE, MAX_TORQUE))


def pendulum_derivatives(state: np.ndarray, tau: float) -> np.ndarray:
    """
    State: [theta, theta_dot, x, x_dot]
    theta = 0 is upright; positive theta is tilting forward (+x).
    Positive wheel torque tau pushes the wheel forward (+x), producing
    a stabilizing counter-torque on the tilt angle.
    """
    theta, theta_dot, x, x_dot = state
    force_x = tau / WHEEL_RADIUS
    total_mass = MASS_PEND + MASS_WHEEL
    inertia = MASS_PEND * (LENGTH ** 2)

    sin_t = np.sin(theta)
    cos_t = np.cos(theta)

    # Coupled cart-pole equations of motion
    denom = total_mass * inertia - (MASS_PEND * LENGTH * cos_t) ** 2
    x_ddot = (
        inertia * (force_x + MASS_PEND * LENGTH * (theta_dot ** 2) * sin_t - 0.1 * x_dot)
        + MASS_PEND * LENGTH * cos_t * (MASS_PEND * GRAVITY * LENGTH * sin_t - 0.05 * theta_dot)
    ) / denom

    theta_ddot = (
        total_mass * (MASS_PEND * GRAVITY * LENGTH * sin_t - 0.05 * theta_dot)
        + MASS_PEND * LENGTH * cos_t * (force_x + MASS_PEND * LENGTH * (theta_dot ** 2) * sin_t - 0.1 * x_dot)
    ) / denom

    return np.array([theta_dot, theta_ddot, x_dot, x_ddot], dtype=float)


class PIDController:
    def __init__(self, kp: float, ki: float, kd: float, dt: float, integral_limit: float = 1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.integral_limit = integral_limit
        self.integral = 0.0
        self.prev_error = 0.0
        self.first_step = True

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.first_step = True

    def update(self, setpoint: float, measurement: float) -> float:
        error = setpoint - measurement
        self.integral = float(np.clip(
            self.integral + error * self.dt,
            -self.integral_limit,
            self.integral_limit,
        ))
        if self.first_step:
            derivative = 0.0
            self.first_step = False
        else:
            derivative = (error - self.prev_error) / self.dt
        self.prev_error = error

        return self.kp * error + self.ki * self.integral + self.kd * derivative


def simulate_balance(
    theta0_deg: float = 2.0,
    t_end: float = 3.0,
    dt: float = 0.01,
    kp: float = 12.0,
    ki: float = 0.0,
    kd: float = 2.5,
):
    """Simulate a balance loop around upright (theta = 0 rad)."""
    pid = PIDController(kp=kp, ki=ki, kd=kd, dt=dt)
    times = np.arange(0.0, t_end + dt, dt)
    state = np.array([np.deg2rad(theta0_deg), 0.0, 0.0, 0.0], dtype=float)
    history = np.zeros((len(times), 5), dtype=float)  # t, theta_deg, theta_dot, x, torque

    for idx, t in enumerate(times):
        theta, theta_dot, x, x_dot = state
        raw_cmd = pid.update(setpoint=0.0, measurement=theta)
        tau = motor_torque(raw_cmd)

        history[idx] = [t, np.rad2deg(theta), theta_dot, x, tau]

        sol = solve_ivp(
            lambda _t, y: pendulum_derivatives(y, tau),
            (0.0, dt),
            state,
            t_eval=[dt],
        )
        state = sol.y[:, -1]

    return history


if __name__ == "__main__":
    data = simulate_balance(theta0_deg=2.0, ki=0.0, kp=12.0, kd=2.5)
    t, theta_deg, theta_dot, x, tau = data.T
    print(f"Start angle: {theta_deg[0]:.2f} deg -> End angle: {theta_deg[-1]:.2f} deg")
    print(f"Max wheel travel: {np.max(np.abs(x)):.3f} m | Max torque: {np.max(np.abs(tau)):.2f} N*m")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(t, theta_deg, label="Tilt Angle θ (deg)")
    ax1.axhline(0.0, linestyle="--", color="gray", label="Upright (0°)")
    ax1.set_ylabel("Tilt (deg)")
    ax1.set_title("PID Balance Simulation")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(t, tau, color="tab:orange", label="Motor Torque (N·m)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Torque (N·m)")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("sim/pid_balance_plot.png")
    plt.show()