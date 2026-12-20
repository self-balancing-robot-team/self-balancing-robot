import gymnasium as gym
from gymnasium import spaces
import numpy as np

from pid_balance import rk4_step
from robot_model import RobotParams, WheeledRobotModel


class WheeledBalanceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        dt: float = 0.005,
        max_time: float = 10.0,
        fall_limit_deg: float = 30.0,
        init_tilt_deg: float = 10.0,
        randomize_init: bool = True,
        r_motor: float = 11.5,
        strong_pos_reward: bool = False,
    ):
        super().__init__()
        self.dt = float(dt)
        self.max_steps = int(round(max_time / self.dt))
        self.fall_limit_rad = float(np.deg2rad(fall_limit_deg))
        self.init_tilt_rad = float(np.deg2rad(init_tilt_deg))
        self.randomize_init = randomize_init
        self.strong_pos_reward = bool(strong_pos_reward)

        self.model = WheeledRobotModel(RobotParams(r_motor=r_motor))

        high = np.array([10.0, 20.0, np.pi, 50.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.state = np.zeros(4, dtype=np.float64)
        self.step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.randomize_init:
            theta0 = float(self.np_random.uniform(-self.init_tilt_rad, self.init_tilt_rad))
            x0 = float(self.np_random.uniform(-0.1, 0.1))
            xdot0 = float(self.np_random.uniform(-0.3, 0.3))
            tdot0 = float(self.np_random.uniform(-0.5, 0.5))
        else:
            theta0, x0, xdot0, tdot0 = self.init_tilt_rad, 0.0, 0.0, 0.0

        self.state = np.array([x0, xdot0, theta0, tdot0], dtype=np.float64)
        self.step_count = 0
        return self.state.astype(np.float32), {}

    def step(self, action):
        u = float(np.clip(np.asarray(action, dtype=np.float64).item(), -1.0, 1.0))
        self.state = rk4_step(self.model, self.state, u=u, dt=self.dt, substeps=5)
        self.step_count += 1

        x, x_dot, theta, theta_dot = self.state
        if self.strong_pos_reward:
            reward = float(
                1.0
                - (theta ** 2)
                - 5.0 * (x ** 2)
                - 0.1 * (x_dot ** 2)
                - 0.01 * (u ** 2)
            )
        else:
            reward = float(1.0 - (theta ** 2) - 0.1 * (x ** 2) - 0.01 * (u ** 2))

        terminated = bool(abs(theta) > self.fall_limit_rad)
        truncated = bool(self.step_count >= self.max_steps)

        return self.state.astype(np.float32), reward, terminated, truncated, {}