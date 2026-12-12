from collections import deque
import dataclasses
import matplotlib.pyplot as plt
import numpy as np

from lqr_balance import design_lqr, linearize_upright
from pid_balance import rk4_step
from robot_model import RobotParams, WheeledRobotModel


def perturb_params(base_params: RobotParams, scale: float) -> RobotParams:
    """Scale mass and height/pendulum length parameters on the plant only."""
    updates = {}
    for field in dataclasses.fields(base_params):
        if field.name in {"mass", "m", "body_mass", "pend_mass", "l", "length", "height", "com_h"}:
            val = getattr(base_params, field.name)
            if isinstance(val, (int, float)):
                updates[field.name] = val * scale
    return dataclasses.replace(base_params, **updates)


def run_stress_case(
    case_name: str,
    ctrl_fn,
    nominal_model: WheeledRobotModel,
    plant_model: WheeledRobotModel,
    theta0_deg: float = 5.0,
    t_end: float = 10.0,
    dt: float = 0.005,
    delay_steps: int = 0,
    deadband: float = 0.0,
    gyro_noise_deg_s: float = 0.0,
    fall_limit_deg: float = 45.0,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_end / dt))
    state = np.array([0.0, 0.0, np.deg2rad(theta0_deg), 0.0], dtype=float)
    q_len = max(delay_steps, 1)
    cmd_queue = deque([0.0] * q_len, maxlen=q_len)

    t_out, th_out, u_out, x_out = [], [], [], []
    t_curr = 0.0
    fell_at = None

    for _ in range(n_steps):
        th_deg = float(np.rad2deg(state[2]))
        if abs(th_deg) > fall_limit_deg:
            fell_at = t_curr
            break

        # Noise goes strictly into the controller's observation, not physics
        obs_state = state.copy()
        if gyro_noise_deg_s > 0.0:
            obs_state[3] += float(rng.normal(0.0, np.deg2rad(gyro_noise_deg_s)))

        u_raw = float(np.clip(ctrl_fn(obs_state), -1.0, 1.0))
        if abs(u_raw) < deadband:
            u_raw = 0.0

        if delay_steps > 0:
            cmd_queue.append(u_raw)
            u_applied = cmd_queue[0]
        else:
            u_applied = u_raw

        t_out.append(t_curr)
        th_out.append(th_deg)
        u_out.append(u_applied)
        x_out.append(state[0])

        state = rk4_step(plant_model, state, u=u_applied, dt=dt, substeps=5)
        t_curr += dt

    if fell_at is None:
        th_deg = float(np.rad2deg(state[2]))
        if abs(th_deg) > fall_limit_deg:
            fell_at = t_curr
        t_out.append(t_curr)
        th_out.append(th_deg)
        u_out.append(0.0)
        x_out.append(state[0])

    return {
        "name": case_name,
        "t": np.array(t_out),
        "theta": np.array(th_out),
        "u": np.array(u_out),
        "x": np.array(x_out),
        "fell_at": fell_at,
        "max_abs_theta": float(np.max(np.abs(th_out))),
        "final_x_mm": float(x_out[-1] * 1000.0),
    }


def fmt_result(res: dict) -> str:
    if res["fell_at"] is not None:
        return f"FELL @ {res['fell_at']:.2f}s"
    return f"OK (max|θ|={res['max_abs_theta']:.2f}°, x={res['final_x_mm']:.1f}mm)"


if __name__ == "__main__":
    dt = 0.005
    base_params = RobotParams(r_motor=11.5)
    nom_model = WheeledRobotModel(base_params)

    # K is computed strictly on the nominal model
    A, B = linearize_upright(nom_model, eps=1e-5)
    Q = np.diag([1.0, 1.0, 10.0, 1.0])
    K_lqr, _, _, _ = design_lqr(A, B, Q, R=1.0, dt=dt)

    kp, kd, kx, kv = 10.0, 0.6, 0.5, 1.5
    pd_fn = lambda s: kp * s[2] + kd * s[3] + kx * s[0] + kv * s[1]
    lqr_fn = lambda s: float(-(K_lqr @ s).item())

    sweep_cases = [
        # Delay: 10, 20, 40, 80 ms (at dt = 5 ms -> 2, 4, 8, 16 steps)
        ("Delay 10 ms", nom_model, dict(delay_steps=2)),
        ("Delay 20 ms", nom_model, dict(delay_steps=4)),
        ("Delay 40 ms", nom_model, dict(delay_steps=8)),
        ("Delay 80 ms", nom_model, dict(delay_steps=16)),
        # Deadband: 0.08, 0.15, 0.25
        ("Deadband 0.08", nom_model, dict(deadband=0.08)),
        ("Deadband 0.15", nom_model, dict(deadband=0.15)),
        ("Deadband 0.25", nom_model, dict(deadband=0.25)),
        # Gyro noise: 0.5, 2, 5 °/s
        ("Gyro Noise 0.5 °/s", nom_model, dict(gyro_noise_deg_s=0.5)),
        ("Gyro Noise 2.0 °/s", nom_model, dict(gyro_noise_deg_s=2.0)),
        ("Gyro Noise 5.0 °/s", nom_model, dict(gyro_noise_deg_s=5.0)),
        # Parameters: ±30%, ±60%
        ("Params +30% (m, l)", WheeledRobotModel(perturb_params(base_params, 1.3)), {}),
        ("Params -30% (m, l)", WheeledRobotModel(perturb_params(base_params, 0.7)), {}),
        ("Params +60% (m, l)", WheeledRobotModel(perturb_params(base_params, 1.6)), {}),
        ("Params -60% (m, l)", WheeledRobotModel(perturb_params(base_params, 0.4)), {}),
    ]

    print(f"{'Scenario':22s} | {'PD + Speed':28s} | {'LQR':28s}")
    print("-" * 84)

    results = []
    for label, p_model, kwargs in sweep_cases:
        res_pd = run_stress_case(label, pd_fn, nom_model, p_model, **kwargs)
        res_lqr = run_stress_case(label, lqr_fn, nom_model, p_model, **kwargs)
        results.append((label, res_pd, res_lqr))
        print(f"{label:22s} | {fmt_result(res_pd):28s} | {fmt_result(res_lqr):28s}")

    # Plot zoomed tilt (±3°) and position x across all sweep cases
    n_rows = len(results)
    fig, axes = plt.subplots(n_rows, 2, figsize=(11, 2.1 * n_rows), sharex=True)
    for idx, (label, res_pd, res_lqr) in enumerate(results):
        ax_th = axes[idx, 0]
        ax_x = axes[idx, 1]

        ax_th.plot(res_pd["t"], res_pd["theta"], "--", color="tab:gray", linewidth=1.5, label="PD+Speed")
        ax_th.plot(res_lqr["t"], res_lqr["theta"], color="tab:blue", linewidth=1.5, label="LQR")
        ax_th.set_ylim(-3.0, 3.0)
        ax_th.set_ylabel(f"{label}\nθ (deg)", fontsize=8)
        ax_th.grid(True)

        ax_x.plot(res_pd["t"], res_pd["x"], "--", color="tab:gray", linewidth=1.5, label="PD+Speed")
        ax_x.plot(res_lqr["t"], res_lqr["x"], color="tab:green", linewidth=1.5, label="LQR")
        ax_x.set_ylabel("x (m)", fontsize=8)
        ax_x.grid(True)

        if idx == 0:
            ax_th.legend(loc="upper right", fontsize=8)
            ax_x.legend(loc="upper right", fontsize=8)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle("Robustness Sweep (Tilt Zoomed to ±3°)", y=0.995)
    plt.tight_layout()
    plt.savefig("robustness_sweep.png", dpi=150)
    plt.show()