from balance_env import WheeledBalanceEnv
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


class RewardCurveCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episode_rewards = []
        self.timesteps = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(float(info["episode"]["r"]))
                self.timesteps.append(int(self.num_timesteps))
        return True


if __name__ == "__main__":
    seeds = [0, 1, 2]
    total_timesteps = 200_000
    runs = {}

    for seed in seeds:
        env = WheeledBalanceEnv(
            dt=0.005,
            max_time=10.0,
            fall_limit_deg=30.0,
            init_tilt_deg=10.0,
            randomize_init=True,
            strong_pos_reward=True,
        )
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            n_steps=2048,
            batch_size=64,
            learning_rate=3e-4,
            gamma=0.99,
            seed=seed,
        )
        cb = RewardCurveCallback()
        print(f"\n=== Training PPO (50x pos weight) Seed {seed} ===")
        model.learn(total_timesteps=total_timesteps, callback=cb)

        save_name = f"ppo_balance_pos50_seed{seed}"
        model.save(save_name)
        if seed == 0:
            model.save("ppo_balance_pos50")

        runs[seed] = (np.array(cb.timesteps), np.array(cb.episode_rewards))
        env.close()

    plt.figure(figsize=(9, 5))
    for seed, (steps, rews) in runs.items():
        if len(rews) > 0:
            win = min(25, len(rews))
            smooth = np.convolve(rews, np.ones(win) / win, mode="valid")
            plt.plot(steps[win - 1 :], smooth, linewidth=2.0, label=f"Seed {seed} (MA {win})")

    plt.xlabel("Timesteps")
    plt.ylabel("Episode Return")
    plt.title("PPO Reward Curves (50x Position Term: 1 - θ² - 5x² - 0.1ẋ² - 0.01u²)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("ppo_pos50_reward_curve.png", dpi=150)
    plt.show()