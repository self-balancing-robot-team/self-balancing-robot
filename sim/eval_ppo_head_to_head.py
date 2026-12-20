from lqr_balance import design_lqr, linearize_upright
import matplotlib.pyplot as plt
import numpy as np
from pid_balance import rk4_step
from robot_model import RobotParams, WheeledRobotModel
from stable_baselines3 import PPO


def rollout_ctrl(model: WheeledRobotModel, ctrl_fn, theta0_deg: float = 5.0, t_end: float = 10.0, dt: float = 0.005):
    n_steps = int(round(t_end / dt))
    s = np.array([0.0, 0.0, np.deg2rad(theta0_deg), 0.0], dtype=float)
    t_arr = np.arange(n_steps) * dt
    th, u_list, x = [], [], []
    for _ in range(n_steps):
        u = float(np.clip(ctrl_fn(s), -1.0, 1.0))
        th.append(np.rad2deg(s[2]))
        u_list.append(u)
        x.append(s[0])
        s = rk4_step(model, s, u=u, dt=dt, substeps=5)
    return t_arr, np.array(th), np.array(u_list), np.array(x)


if __name__ == "__main__":
    dt = 0.005
    params = RobotParams(r_motor=11.5)
    nom_model = WheeledRobotModel(params)

    A, B = linearize_upright(nom_model, eps=1e-5)
    K_lqr, _, _, _ = design_lqr(A, B, np.diag([1.0, 1.0, 10.0, 1.0]), R=1.0, dt=dt)

    kp, kd, kx, kv = 10.0, 0.6, 0.5, 1.5
    pd_fn = lambda s: kp * s[2] + kd * s[3] + kx * s[0] + kv * s[1]
    lqr_fn = lambda s: float(-(K_lqr @ s).item())

    ppo_v1 = PPO.load("ppo_balance_seed0")
    ppo_pos50 = PPO.load("ppo_balance_pos50_seed0")

    ppo_v1_fn = lambda s: float(
        np.clip(np.asarray(ppo_v1.predict(s.astype(np.float32), deterministic=True)[0]).item(), -1.0, 1.0)
    )
    ppo_pos50_fn = lambda s: float(
        np.clip(np.asarray(ppo_pos50.predict(s.astype(np.float32), deterministic=True)[0]).item(), -1.0, 1.0)
    )

    t, th_pd, u_pd, x_pd = rollout_ctrl(nom_model, pd_fn)
    _, th_lqr, u_lqr, x_lqr = rollout_ctrl(nom_model, lqr_fn)
    _, th_v1, u_v1, x_v1 = rollout_ctrl(nom_model, ppo_v1_fn)
    _, th_p50, u_p50, x_p50 = rollout_ctrl(nom_model, ppo_pos50_fn)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.5, 8.5), sharex=True)

    ax1.plot(t, th_pd, "--", color="tab:gray", label="PD + Speed")
    ax1.plot(t, th_lqr, color="tab:blue", label="LQR")
    ax1.plot(t, th_v1, color="tab:purple", alpha=0.85, label="PPO v1 (0.1x²)")
    ax1.plot(t, th_p50, color="tab:red", linestyle="-.", label="PPO 50x Pos (5x² + 0.1ẋ²)")
    ax1.set_ylabel("Tilt θ (deg)")
    ax1.set_title("5° Deterministic Rollout: PD+Speed vs. LQR vs. PPO v1 vs. PPO (50x Pos)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True)

    ax2.plot(t, u_pd, "--", color="tab:gray", label="PD + Speed")
    ax2.plot(t, u_lqr, color="tab:orange", label="LQR")
    ax2.plot(t, u_v1, color="tab:purple", alpha=0.85, label="PPO v1")
    ax2.plot(t, u_p50, color="tab:red", linestyle="-.", label="PPO 50x Pos")
    ax2.set_ylabel("Control u [-1, 1]")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True)

    ax3.plot(t, x_pd, "--", color="tab:gray", label="PD + Speed")
    ax3.plot(t, x_lqr, color="tab:green", label="LQR")
    ax3.plot(t, x_v1, color="tab:purple", alpha=0.85, label="PPO v1")
    ax3.plot(t, x_p50, color="tab:red", linestyle="-.", label="PPO 50x Pos")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Position x (m)")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True)

    plt.tight_layout()
    plt.savefig("ppo_head_to_head_overlay.png", dpi=150)
    plt.show()