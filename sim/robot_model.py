from dataclasses import dataclass
import numpy as np


@dataclass
class RobotParams:
    g: float = 9.81          # gravity (m/s^2)
    m_b: float = 0.80        # body mass (kg)
    m_w: float = 0.15        # total wheel mass (kg)
    l: float = 0.15          # distance from wheel axle to body COM (m)
    r: float = 0.0325      # wheel radius (m)
    i_b: float = 0.006       # body moment of inertia about COM (kg*m^2)
    i_w: float = 0.0001      # total wheel rotational inertia (kg*m^2)
    kv: float = 0.41         # back-EMF constant (V / (rad/s))
    kt: float = 0.26         # motor torque constant (N*m / A)
    r_motor: float = 13.0    # armature resistance (Ohm)
    v_max: float = 10.0      # supply voltage scaling (V = 10 * u)


class WheeledRobotModel:
    def __init__(self, params: RobotParams | None = None):
        self.p = params or RobotParams()

    def motor_torque(self, u: float, x_dot: float, theta_dot: float) -> float:
        """Compute total wheel torque from normalized input u in [-1, 1]."""
        u_clipped = float(np.clip(u, -1.0, 1.0))
        voltage = self.p.v_max * u_clipped
        omega_rel = (x_dot / self.p.r) - theta_dot
        return 2.0 * self.p.kt * (voltage - self.p.kv * omega_rel) / self.p.r_motor

    def derivatives(self, state: np.ndarray, tau: float = 0.0) -> np.ndarray:
        """
        Coupled 2D wheeled inverted pendulum equations of motion.
        State: [x, x_dot, theta, theta_dot]
        theta = 0 is upright; positive theta tilts in +x.
        """
        x, x_dot, theta, theta_dot = state
        p = self.p

        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        m_w_eff = p.m_w + p.i_w / (p.r ** 2)

        m11 = m_w_eff + p.m_b
        m12 = p.m_b * p.l * cos_t
        m21 = p.m_b * p.l * cos_t
        m22 = p.i_b + p.m_b * (p.l ** 2)

        rhs1 = (tau / p.r) + p.m_b * p.l * (theta_dot ** 2) * sin_t
        rhs2 = p.m_b * p.g * p.l * sin_t - tau

        det = m11 * m22 - m12 * m21
        x_ddot = (m22 * rhs1 - m12 * rhs2) / det
        theta_ddot = (m11 * rhs2 - m21 * rhs1) / det

        return np.array([x_dot, x_ddot, theta_dot, theta_ddot], dtype=float)