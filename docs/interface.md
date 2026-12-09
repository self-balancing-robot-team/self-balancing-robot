# Interface Contract v0

Firmware (ESP32) and simulation (Python) use exactly these names, units and signs.
Change this file only when both of you agree, and note the change at the bottom.

## Frame
- Mark one side of the chassis **FRONT** with tape. "Forward" always means toward FRONT.
- All units are SI: radians, rad/s, metres, seconds, volts.

## State vector  x = [theta, theta_dot, phi, phi_dot]

| Symbol    | Meaning                                   | Unit  | Positive when                     |
|-----------|-------------------------------------------|-------|-----------------------------------|
| theta     | Body tilt (0 = upright)                   | rad   | Top of the robot leans toward FRONT |
| theta_dot | Tilt rate                                 | rad/s | Leaning further toward FRONT      |
| phi       | Average wheel angle = (left + right) / 2  | rad   | Wheels have rolled the robot forward |
| phi_dot   | Average wheel speed                       | rad/s | Moving forward                    |

Position along the floor: x = phi * wheel_radius

IMPORTANT: phi is the wheel angle measured against the ground, not against the body.
The encoders measure the wheel relative to the body, so the firmware computes:
  phi = encoder_angle + theta
(Both are positive in the same rotational sense when the robot faces FRONT.)

## Control input  u
- u = V_cmd / 10 V, clipped to [-1, 1]. Positive u drives the robot forward.
- How the firmware applies u:
  1. V_cmd = 10 * u
  2. If V_cmd != 0, add sign(V_cmd) * V_deadband (V_deadband is measured on the bench)
  3. PWM duty = V_cmd / V_supply (measured on GPIO34), clipped to [-1, 1]
- Sign check: if theta > 0 (leaning forward), the wheels must roll forward (u > 0).
  A PD controller is therefore u = +Kp*theta + Kd*theta_dot, with positive gains.

## Timing
- Control loop: 200 Hz (every 5 ms). Every sample has a timestamp.
- Speed/position loop: 50 Hz.

## Telemetry (UDP, port 4210, little-endian)
- 10 samples per packet, so 20 packets per second.
- Header (6 bytes): 'S','B' | version uint8 = 0 | count uint8 | seq uint16
- Sample (32 bytes):
  - t_us uint32
  - theta, theta_dot, phi, phi_dot, u, V_supply as float32
  - mode uint8 (0 = off, 1 = balancing, 2 = tilt cutoff, 3 = low voltage)
  - 3 padding bytes
- Serial CSV logs use the same fields, in the same order.

## Parameters (fill in as they are measured)

| Parameter                       | Symbol     | Value | How it's measured                      |
|---------------------------------|------------|-------|----------------------------------------|
| Body mass                       | m_b        |       | Scale, robot without wheels            |
| Wheel mass (each)               | m_w        |       | Scale                                  |
| Wheel radius                    | r          |       | Calipers                               |
| Axle-to-centre-of-mass distance | l          |       | Balance the body on a knife edge       |
| Body inertia about the axle     | I_b        |       | Hang it as a pendulum, time 20 swings  |
| Gear ratio                      | N          |       | Listing, then checked with encoder     |
| Motor resistance                | R          |       | Multimeter across the motor terminals  |
| Back-EMF / torque constant      | k_e = k_t  |       | Free-running speed at 3 voltages       |
| Deadband voltage                | V_deadband |       | Raise voltage until the wheel turns    |
| Encoder counts per wheel rev    | CPR        |       | Turn the wheel 10 times by hand        |

## Change log
- v0 (6 Dec 2026): first version
- v0.1 (6 Dec 2026): clarified phi = encoder_angle + theta (absolute wheel angle)
