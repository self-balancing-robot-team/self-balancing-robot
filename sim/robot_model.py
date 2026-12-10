from dataclasses import dataclass
import numpy as np


@dataclass
class RobotModel:
    mass: float = 1.0          # kg
    com_height: float = 0.25   # center of mass height (m)
    gravity: float = 9.81      # m/s^2

    def angular_accel(self, theta: float, torque: float = 0.0) -> float:
        """Unforced or torque-driven tilt acceleration around upright (theta = 0)."""
        inertia = self.mass * (self.com_height ** 2)
        return (self.mass * self.gravity * self.com_height * np.sin(theta) + torque) / inertia

    def step_derivatives(self, state: np.ndarray, torque: float = 0.0) -> np.ndarray:
        """Return [theta_dot, theta_ddot] for state = [theta, theta_dot]."""
        theta, theta_dot = state
        theta_ddot = self.angular_accel(theta, torque=torque)
        return np.array([theta_dot, theta_ddot], dtype=float)