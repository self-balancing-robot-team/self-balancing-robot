# Simulation Robustness & Failure Thresholds (`r = 0.0335 m`)

First perturbation level at which each controller exceeds `|θ| > 45°` during a `10 s` rollout from `5°`:

| Perturbation | PD + Speed | LQR | PPO |
| :--- | :--- | :--- | :--- |
| Delay (`10–80 ms`) | 80 ms (@ 6.90s) | No fall in sweep | 60 ms (@ 2.77s) |
| Deadband (`0.08–0.25`) | No fall in sweep | No fall in sweep | No fall in sweep |
| Gyro Noise (`0.5–5 °/s`) | No fall in sweep | No fall in sweep | No fall in sweep |
| Parameters (`±30%, ±60%`) | No fall in sweep | No fall in sweep | No fall in sweep |
