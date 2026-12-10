import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ==========================================
# Wheeled Inverted Pendulum - Passive Fall Test
# State vector: [theta, theta_dot, phi, phi_dot]
# theta: pendulum tilt angle (rad)
# phi: wheel position (rad)
# ==========================================

# Documented placeholder parameters
g = 9.81   # Acceleration due to gravity (m/s^2)
l_1 = 0.25
l_2 = 0.50 # Pendulum length to center of mass (m)
def wip_dynamics(t, state):
    theta, theta_dot, phi, phi_dot = state
    
    # Nonlinear passive pendulum dynamics (no control input u = 0)
    theta_ddot = (g / l_2) * np.sin(theta)
    
    # Wheel acceleration placeholder (free-wheeling)
    phi_ddot = 0.0 
    
    return [theta_dot, theta_ddot, phi_dot, phi_ddot]

# Simulation time settings (2 seconds total)
t_span = (0, 2.0)
t_eval = np.linspace(0, 2.0, 200)

# Initial state: 5 degrees tilt (converted to radians), zero velocities
theta_0 = np.deg2rad(5.0)
initial_state = [theta_0, 0.0, 0.0, 0.0]

# Run the ODE solver
sol = solve_ivp(wip_dynamics, t_span, initial_state, t_eval=t_eval)

# Convert tilt angle to degrees for analysis and plotting
theta_deg = np.rad2deg(sol.y[0])

# Check when it falls beyond 30 degrees
exceed_30 = np.where(np.abs(theta_deg) > 30.0)[0]
if len(exceed_30) > 0:
    fall_time = sol.t[exceed_30[0]]
    print(f"SUCCESS: Pendulum exceeded 30° at t = {fall_time:.2f} seconds.")
else:
    print("Pendulum did not exceed 30° within the time limit.")

# Generate and save the plot
plt.figure(figsize=(8, 5))
plt.plot(sol.t, theta_deg, label='Tilt Angle θ (deg)', color='crimson', linewidth=2)
plt.axhline(30, color='blue', linestyle='--', label='30° Fall Threshold')
plt.title('Wheeled Inverted Pendulum - Passive Fall Test (5° Start)')
plt.xlabel('Time (s)')
plt.ylabel('Tilt Angle (degrees)')
plt.grid(True)
plt.legend()
plt.tight_layout()

# Save plot to sim folder
plt.savefig('sim/fall_test_plot.png')
print("Plot saved as sim/fall_test_plot.png")

# Display the plot window
plt.show()