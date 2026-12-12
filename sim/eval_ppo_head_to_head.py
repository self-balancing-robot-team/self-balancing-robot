from balance_env import WheeledBalanceEnv
from lqr_balance import design_lqr, linearize_upright
import matplotlib.pyplot as plt
import numpy as np
from pid_balance import rk4_step
from robot_model import RobotParams, WheeledRobotModel
from robustness_test import perturb_params, run_stress_case
from stable_baselines3 import PPO


def rollout_ppo_deterministic(
    ppo_model: PPO,
    plant_model: WheeledRobotModel,
    theta0_deg: float = 5.0,
    t_end: float = 10.0,
    dt: float = 0.005,
    fall_limit_deg: float = 45.0,
):
    n_steps = int(round(t_end / dt))
    state = np.array([0.0, 0.0, np.deg2rad(theta0_deg), 0.0], dtype=float)
    t_out, th_out, u_out, x_out = [], [], [], []
    t_curr = 0.0

    for _ in range(n_steps):
        th_deg = float(np.rad2deg(state[2]))
        if abs(th_deg) > fall_limit_deg:
            break
        action, _ = ppo_model.predict(state.astype(np.float32), deterministic=True)
        u = float(np.clip(np.asarray(action).item(), -1.0, 1.0))

        t_out.append(t_curr)
        th_out.append(th_deg)
        u_out.append(u)
        x_out.append(state[0])

        state = rk4_step(plant_model, state, u=u, dt=dt, substeps=5)
        t_curr += dt

    return np.array(t_out), np.array(th_out), np.array(u_out), np.array(x_out)


if __name__ == "__main__":
    dt = 0.005
    base_params = RobotParams(r_motor=11.5)
    nom_model = WheeledRobotModel(base_params)

    A, B = linearize_upright(nom_model, eps=1e-5)
    K_lqr, _, _, _ = design_lqr(A, B, np.diag([1.0, 1.0, 10.0, 1.0]), R=1.0, dt=dt)

    kp, kd, kx, kv = 10.0, 0.6, 0.5, 1.5
    pd_fn = lambda s: kp * s[2] + kd * s[3] + kx * s[0] + kv * s[1]
    lqr_fn = lambda s: float(-(K_lqr @ s).item())

    ppo_model = PPO.load("ppo_balance_seed0")
    ppo_fn = lambda s: float(
        np.clip(np.asarray(ppo_model.predict(s.astype(np.float32), deterministic=True)[0]).item(), -1.0, 1.0)
    )

    # 1. Head-to-head deterministic rollout from 5 deg over 10 s
    n_steps = int(round(10.0 / dt))
    s_pd = np.array([0.0, 0.0, np.deg2rad(5.0), 0.0])
    s_lqr = s_pd.copy()
    s_ppo = s_pd.copy()

    t_arr = np.arange(n_steps) * dt
    th_pd, u_pd, x_pd = [], [], []
    th_lqr, u_lqr, x_lqr = [], [], []
    th_ppo, u_ppo, x_ppo = [], [], []

    for _ in range(n_steps):
        up = float(np.clip(pd_fn(s_pd), -1.0, 1.0))
        ul = float(np.clip(lqr_fn(s_lqr), -1.0, 1.0))
        uo = float(np.clip(ppo_fn(s_ppo), -1.0, 1.0))

        th_pd.append(np.rad2deg(s_pd[2])); u_pd.append(up); x_pd.append(s_pd[0])
        th_lqr.append(np.rad2deg(s_lqr[2])); u_lqr.append(ul); x_lqr.append(s_lqr[0])
        th_ppo.append(np.rad2deg(s_ppo[2])); u_ppo.append(uo); x_ppo.append(s_ppo[0])

        s_pd = rk4_step(nom_model, s_pd, u=up, dt=dt, substeps=5)
        s_lqr = rk4_step(nom_model, s_lqr, u=ul, dt=dt, substeps=5)
        s_ppo = rk4_step(nom_model, s_ppo, u=uo, dt=dt, substeps=5)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax1.plot(t_arr, th_pd, "--", color="tab:gray", label="PD + Speed")
    ax1.plot(t_arr, th_lqr, color="tab:blue", label="LQR")
    ax1.plot(t_arr, th_ppo, color="tab:purple", alpha=0.85, label="PPO (det)")
    ax1.set_ylabel("Tilt θ (deg)")
    ax1.set_title("Head-to-Head Rollout from 5°: PD + Speed vs. LQR vs. PPO")
    ax1.legend(loc="upper right")
    ax1.grid(True)

    ax2.plot(t_arr, u_pd, "--", color="tab:gray", label="PD + Speed")
    ax2.plot(t_arr, u_lqr, color="tab:orange", label="LQR")
    ax2.plot(t_arr, u_ppo, color="tab:purple", alpha=0.85, label="PPO (det)")
    ax2.set_ylabel("Control u [-1, 1]")
    ax2.legend(loc="upper right")
    ax2.grid(True)

    ax3.plot(t_arr, x_pd, "--", color="tab:gray", label="PD + Speed")
    ax3.plot(t_arr, x_lqr, color="tab:green", label="LQR")
    ax3.plot(t_arr, x_ppo, color="tab:purple", alpha=0.85, label="PPO (det)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Position x (m)")
    ax3.legend(loc="upper right")
    ax3.grid(True)

    plt.tight_layout()
    plt.savefig("head_to_head_ppo.png", dpi=150)

    # 2. Robustness comparison: LQR vs PPO on delay & deadband
    key_cases = [
        ("Delay 10 ms", nom_model, dict(delay_steps=2)),
        ("Delay 20 ms", nom_model, dict(delay_steps=4)),
        ("Delay 40 ms", nom_model, dict(delay_steps=8)),
        ("Delay 80 ms", nom_model, dict(delay_steps=16)),
        ("Deadband 0.08", nom_model, dict(deadband=0.08)),
        ("Deadband 0.15", nom_model, dict(deadband=0.15)),
        ("Deadband 0.25", nom_model, dict(deadband=0.25)),
    ]
    print("\nLQR vs PPO (Delay & Deadband):")
    for label, p_mod, kw in key_cases:
        rl = run_stress_case(label, lqr_fn, nom_model, p_mod, **kw)
        rp = run_stress_case(label, ppo_fn, nom_model, p_mod, **kw)
        fl = f"FELL@{rl['fell_at']:.2f}s" if rl["fell_at"] else f"x={rl['final_x_mm']:.1f}mm"
        fp = f"FELL@{rp['fell_at']:.2f}s" if rp["fell_at"] else f"x={rp['final_x_mm']:.1f}mm"
        print(f"  {label:16s} | LQR: {fl:14s} | PPO: {fp:14s}")

    plt.show()