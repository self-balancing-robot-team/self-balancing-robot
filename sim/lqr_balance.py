import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, signal

from pid_balance import rk4_step
from robot_model import RobotParams, WheeledRobotModel


def f_closed_input(model: WheeledRobotModel, state: np.ndarray, u: float) -> np.ndarray:
    """State derivative s_dot = f(s, u) using motor_torque(u, x_dot, theta_dot)."""
    x, x_dot, theta, theta_dot = state
    tau = model.motor_torque(u, x_dot, theta_dot)
    return model.derivatives(state, tau)


def linearize_upright(model: WheeledRobotModel, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference linearization around upright equilibrium s0 = [0,0,0,0], u0 = 0."""
    s0 = np.zeros(4, dtype=float)
    u0 = 0.0
    n = s0.size
    A = np.zeros((n, n), dtype=float)

    for j in range(n):
        ej = np.zeros(n, dtype=float)
        ej[j] = eps
        f_plus = f_closed_input(model, s0 + ej, u0)
        f_minus = f_closed_input(model, s0 - ej, u0)
        A[:, j] = (f_plus - f_minus) / (2.0 * eps)

    B = ((f_closed_input(model, s0, u0 + eps) - f_closed_input(model, s0, u0 - eps)) / (2.0 * eps)).reshape(n, 1)
    return A, B


def design_lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: float | np.ndarray, dt: float = 0.005):
    """Discretize (A, B) at dt and solve discrete-time LQR gain K such that u = -K @ s."""
    Ad, Bd, _, _, _ = signal.cont2discrete((A, B, np.eye(4), np.zeros((4, 1))), dt, method="zoh")
    R_mat = np.atleast_2d(np.array(R, dtype=float))

    P = linalg.solve_discrete_are(Ad, Bd, Q, R_mat)
    # K = (R + Bd^T P Bd)^(-1) (Bd^T P Ad)
    K = linalg.solve(R_mat + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    eigvals = np.linalg.eigvals(Ad - Bd @ K)
    return K, eigvals, Ad, Bd


def simulate_controller(
    model: WheeledRobotModel,
    ctrl_fn,
    theta0_deg: float = 5.0,
    t_end: float = 10.0,
    dt: float = 0.005,
    fall_limit_deg: float = 45.0,
):
    n_steps = int(round(t_end / dt))
    state = np.array([0.0, 0.0, np.deg2rad(theta0_deg), 0.0], dtype=float)

    t_list, x_list, theta_deg_list, u_list = [], [], [], []
    t_curr = 0.0

    for _ in range(n_steps):
        theta_deg = float(np.rad2deg(state[2]))
        if abs(theta_deg) > fall_limit_deg:
            break

        u = float(np.clip(ctrl_fn(state), -1.0, 1.0))
        t_list.append(t_curr)
        x_list.append(state[0])
        theta_deg_list.append(theta_deg)
        u_list.append(u)

        state = rk4_step(model, state, u=u, dt=dt, substeps=5)
        t_curr += dt
    else:
        theta_deg = float(np.rad2deg(state[2]))
        u_final = float(np.clip(ctrl_fn(state), -1.0, 1.0))
        t_list.append(t_curr)
        x_list.append(state[0])
        theta_deg_list.append(theta_deg)
        u_list.append(u_final)

    return (
        np.array(t_list, dtype=float),
        np.array(theta_deg_list, dtype=float),
        np.array(u_list, dtype=float),
        np.array(x_list, dtype=float),
    )


if __name__ == "__main__":
    dt = 0.005
    params = RobotParams(r_motor=11.5)
    model = WheeledRobotModel(params)

    A, B = linearize_upright(model, eps=1e-5)

    # Baseline LQR: Q = diag(1, 1, 10, 1), R = 1 on state [x, x_dot, theta, theta_dot]
    Q_base = np.diag([1.0, 1.0, 10.0, 1.0])
    R_val = 1.0
    K_lqr, eig_lqr, _, _ = design_lqr(A, B, Q_base, R_val, dt=dt)

    print("LQR gain K [Kx, Kv, Kp, Kd] (for u = -K @ s):", np.round(K_lqr.ravel(), 4))
    print("Negated gain -K [Kx, Kv, Kp, Kd] (compare to [0.5, 1.5, 10.0, 0.6]):", np.round(-K_lqr.ravel(), 4))
    print("Closed-loop eigenvalues (Ad - Bd @ K):", eig_lqr)
    print("Eigenvalue magnitudes |eig|:", np.round(np.abs(eig_lqr), 4))
    assert np.all(np.abs(eig_lqr) < 1.0), "Unstable closed-loop discrete eigenvalues!"

    # PD + speed controller: u = 10*theta + 0.6*theta_dot + 0.5*x + 1.5*x_dot
    kp, kd, kx, kv = 10.0, 0.6, 0.5, 1.5
    pd_ctrl = lambda s: kp * s[2] + kd * s[3] + kx * s[0] + kv * s[1]
    lqr_ctrl = lambda s: float(-(K_lqr @ s).item())

    t_pd, th_pd, u_pd, x_pd = simulate_controller(model, pd_ctrl, theta0_deg=5.0, t_end=10.0, dt=dt)
    t_lqr, th_lqr, u_lqr, x_lqr = simulate_controller(model, lqr_ctrl, theta0_deg=5.0, t_end=10.0, dt=dt)

    # Compare 2 additional Q weightings to see tilt vs. position drift trade-off
    q_cases = [
        ("Q=diag(1,1,10,1)", np.diag([1.0, 1.0, 10.0, 1.0]), th_lqr, u_lqr, x_lqr, t_lqr),
        ("Q=diag(1,1,50,2) [tighter tilt]", np.diag([1.0, 1.0, 50.0, 2.0]), None, None, None, None),
        ("Q=diag(10,2,10,1) [tighter pos]", np.diag([10.0, 2.0, 10.0, 1.0]), None, None, None, None),
    ]

    for idx in range(1, len(q_cases)):
        label, Q_alt, _, _, _, _ = q_cases[idx]
        K_alt, eig_alt, _, _ = design_lqr(A, B, Q_alt, R_val, dt=dt)
        t_a, th_a, u_a, x_a = simulate_controller(
            model, lambda s, K=K_alt: float(-(K @ s).item()), theta0_deg=5.0, t_end=10.0, dt=dt
        )
        q_cases[idx] = (label, Q_alt, th_a, u_a, x_a, t_a)
        print(
            f"{label} -> -K={np.round(-K_alt.ravel(), 3)} | max|eig|={np.max(np.abs(eig_alt)):.4f} | "
            f"end θ={th_a[-1]:.3f} deg | end x={x_a[-1]*1000:.1f} mm"
        )

    # Main comparison plot: PD + speed vs LQR (theta, u, x)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    ax1.plot(t_pd, th_pd, "--", color="tab:gray", label="PD + Speed ([0.5, 1.5, 10, 0.6])", linewidth=1.8)
    ax1.plot(t_lqr, th_lqr, label="LQR Q=diag(1,1,10,1), R=1", linewidth=2.0)
    ax1.axhline(2.0, linestyle=":", color="tab:red", linewidth=1.0, label="±2° Target Band")
    ax1.axhline(-2.0, linestyle=":", color="tab:red", linewidth=1.0)
    ax1.set_ylabel("Tilt θ (deg)")
    ax1.set_title("Wheeled Robot 10 s Balance from 5°: LQR vs. PD + Speed (200 Hz)")
    ax1.legend(loc="upper right")
    ax1.grid(True)

    ax2.plot(t_pd, u_pd, "--", color="tab:gray", label="u (PD + Speed)", linewidth=1.8)
    ax2.plot(t_lqr, u_lqr, color="tab:orange", label="u (LQR)", linewidth=2.0)
    ax2.set_ylabel("Control u [-1, 1]")
    ax2.legend(loc="upper right")
    ax2.grid(True)

    ax3.plot(t_pd, x_pd, "--", color="tab:gray", label="x (PD + Speed)", linewidth=1.8)
    ax3.plot(t_lqr, x_lqr, color="tab:green", label="x (LQR)", linewidth=2.0)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Position x (m)")
    ax3.legend(loc="upper right")
    ax3.grid(True)

    plt.tight_layout()
    plt.savefig("lqr_balance_plot.png", dpi=150)

    # Secondary figure: Q trade-off (tilt vs drift)
    fig2, (qa1, qa2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for label, _, th_c, _, x_c, t_c in q_cases:
        qa1.plot(t_c, th_c, label=label, linewidth=1.8)
        qa2.plot(t_c, x_c, label=label, linewidth=1.8)
    qa1.set_ylabel("Tilt θ (deg)")
    qa1.set_title("LQR Q Trade-off: Tilt Angle vs. Position Drift (5° Initial Tilt)")
    qa1.legend(loc="upper right")
    qa1.grid(True)
    qa2.set_xlabel("Time (s)")
    qa2.set_ylabel("Position x (m)")
    qa2.grid(True)
    plt.tight_layout()
    plt.savefig("lqr_q_tradeoff.png", dpi=150)

    plt.show()