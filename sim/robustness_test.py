from collections import deque
import dataclasses
import os
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from lqr_balance import design_lqr, linearize_upright
from pid_balance import rk4_step
from robot_model import RobotParams, WheeledRobotModel


def perturb_params(base_params: RobotParams, scale: float) -> RobotParams:
    updates = {}
    for field in dataclasses.fields(base_params):
        if field.name in {"mass", "m", "body_mass", "pend_mass", "l", "length", "height", "com_h"}:
            val = getattr(base_params, field.name)
            if isinstance(val, (int, float)):
                updates[field.name] = val * scale
    return dataclasses.replace(base_params, **updates)


def run_stress_case(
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
        "t": np.array(t_out),
        "theta": np.array(th_out),
        "u": np.array(u_out),
        "x": np.array(x_out),
        "fell_at": fell_at,
        "max_abs_theta": float(np.max(np.abs(th_out))),
        "final_x_mm": float(x_out[-1] * 1000.0),
    }


def first_failure_label(levels_and_results):
    for level_str, res in levels_and_results:
        if res["fell_at"] is not None:
            return f"{level_str} (@ {res['fell_at']:.2f}s)"
    return "No fall in sweep"


if __name__ == "__main__":
    dt = 0.005
    base_params = RobotParams(r=0.0335)
    nom_model = WheeledRobotModel(base_params)

    A, B = linearize_upright(nom_model, eps=1e-5)
    K_lqr, _, _, _ = design_lqr(A, B, np.diag([1.0, 1.0, 10.0, 1.0]), R=1.0, dt=dt)

    kp, kd, kx, kv = 10.0, 0.6, 0.5, 1.5
    pd_fn = lambda s: kp * s[2] + kd * s[3] + kx * s[0] + kv * s[1]
    lqr_fn = lambda s: float(-(K_lqr @ s).item())

    ppo_path = "ppo_balance_pos50_seed0.zip" if os.path.exists("ppo_balance_pos50_seed0.zip") else "ppo_balance_seed0.zip"
    ppo_model = PPO.load(ppo_path)
    ppo_fn = lambda s: float(
        np.clip(np.asarray(ppo_model.predict(s.astype(np.float32), deterministic=True)[0]).item(), -1.0, 1.0)
    )

    controllers = {"PD + Speed": pd_fn, "LQR": lqr_fn, "PPO": ppo_fn}

    delay_levels = [(f"{ms} ms", dict(delay_steps=ms // 5)) for ms in [10, 20, 30, 40, 50, 60, 80]]
    deadband_levels = [(f"{db}", dict(deadband=db)) for db in [0.08, 0.15, 0.25]]
    noise_levels = [(f"{gn} °/s", dict(gyro_noise_deg_s=gn)) for gn in [0.5, 2.0, 5.0]]
    param_levels = [
        ("+30% (m, l)", dict(plant_model=WheeledRobotModel(perturb_params(base_params, 1.3)))),
        ("-30% (m, l)", dict(plant_model=WheeledRobotModel(perturb_params(base_params, 0.7)))),
        ("+60% (m, l)", dict(plant_model=WheeledRobotModel(perturb_params(base_params, 1.6)))),
        ("-60% (m, l)", dict(plant_model=WheeledRobotModel(perturb_params(base_params, 0.4)))),
    ]

    def eval_group(levels):
        out = {}
        for cname, cfn in controllers.items():
            series = []
            for lbl, kw in levels:
                p_mod = kw.get("plant_model", nom_model)
                clean_kw = {k: v for k, v in kw.items() if k != "plant_model"}
                res = run_stress_case(cfn, nom_model, p_mod, **clean_kw)
                series.append((lbl, res))
            out[cname] = series
        return out

    delay_res = eval_group(delay_levels)
    db_res = eval_group(deadband_levels)
    noise_res = eval_group(noise_levels)
    param_res = eval_group(param_levels)

    # Print delay sweep details
    print("Delay Sweep (10, 20, 30, 40, 50, 60, 80 ms):")
    for ms_idx, (ms_lbl, _) in enumerate(delay_levels):
        row_str = f"  {ms_lbl:8s}"
        for cname in controllers:
            r = delay_res[cname][ms_idx][1]
            status = f"FELL@{r['fell_at']:.2f}s" if r["fell_at"] else f"max|θ|={r['max_abs_theta']:.2f}°"
            row_str += f" | {cname}: {status}"
        print(row_str)

    # Plot delay sweep zoomed to ±3°
    fig, axes = plt.subplots(len(delay_levels), 2, figsize=(11, 2.0 * len(delay_levels)), sharex=True)
    for idx, (ms_lbl, _) in enumerate(delay_levels):
        ax_th, ax_x = axes[idx, 0], axes[idx, 1]
        for cname, style in [("PD + Speed", "--"), ("LQR", "-"), ("PPO", "-.")]:
            r = delay_res[cname][idx][1]
            ax_th.plot(r["t"], r["theta"], style, linewidth=1.4, label=cname)
            ax_x.plot(r["t"], r["x"], style, linewidth=1.4, label=cname)
        ax_th.set_ylim(-3.0, 3.0)
        ax_th.set_ylabel(f"{ms_lbl}\nθ (deg)", fontsize=8)
        ax_x.set_ylabel("x (m)", fontsize=8)
        ax_th.grid(True)
        ax_x.grid(True)
        if idx == 0:
            ax_th.legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle("Delay Sweep (10–80 ms, Tilt Zoomed to ±3°, r = 0.0335 m)", y=0.995)
    plt.tight_layout()
    plt.savefig("delay_sweep.png", dpi=150)

    # Write docs/results.md failure table
    os.makedirs(os.path.join("..", "docs"), exist_ok=True)
    results_path = os.path.join("..", "docs", "results.md")
    lines = [
        "# Simulation Robustness & Failure Thresholds (`r = 0.0335 m`)",
        "",
        "First perturbation level at which each controller exceeds `|θ| > 45°` during a `10 s` rollout from `5°`:",
        "",
        "| Perturbation | PD + Speed | LQR | PPO |",
        "| :--- | :--- | :--- | :--- |",
        f"| Delay (`10–80 ms`) | {first_failure_label(delay_res['PD + Speed'])} | {first_failure_label(delay_res['LQR'])} | {first_failure_label(delay_res['PPO'])} |",
        f"| Deadband (`0.08–0.25`) | {first_failure_label(db_res['PD + Speed'])} | {first_failure_label(db_res['LQR'])} | {first_failure_label(db_res['PPO'])} |",
        f"| Gyro Noise (`0.5–5 °/s`) | {first_failure_label(noise_res['PD + Speed'])} | {first_failure_label(noise_res['LQR'])} | {first_failure_label(noise_res['PPO'])} |",
        f"| Parameters (`±30%, ±60%`) | {first_failure_label(param_res['PD + Speed'])} | {first_failure_label(param_res['LQR'])} | {first_failure_label(param_res['PPO'])} |",
        "",
    ]
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {results_path}")
    plt.show()