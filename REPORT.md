# Safe and Efficient Autonomous Driving with Deep Reinforcement Learning

## 1. Problem
highway-v0. Observation: 5 vehicles x (presence, x, y, vx, vy). Actions: left, idle,
right, faster, slower. An episode ends on a collision or at the time limit.

## 2. Methods
Double DQN (own implementation): the online network selects the next action, the target
network evaluates it; replay buffer 50,000; target update every 500 steps; two layers of 256.
PPO (Stable-Baselines3): actor-critic, GAE, clipped objective; two layers of 256.

## 3. Protocol
100,000 steps per run, 3 seeds, 50 test episodes with fixed seeds, densities 0.5 / 1 / 2.
Training on highway-fast-v0 at density 1 (simplified simulator), testing on highway-v0.
Rewards: default, A (speed), B (safety), C (balanced). Weights: see envs.py.
Hyper-parameters: lr 5e-4, gamma 0.95, epsilon decay over 30% of steps, clip 0.2.

## 4. Results (insert from out/)
- Learning curves: curves_*.png
- Safety and efficiency: evaluation.csv, crash.png, speed.png, distance.png
- Cost: training_cost.csv, steps_to_target.csv, inference_ms.png
- Sensitivity: sensitivity.csv

## 5. Analysis (write after seeing the results)
Which algorithm is safer, faster, more stable? Does a higher return mean better driving?
How do the policies behave at unseen densities? Describe failure cases from the videos.

## 6. Limitations and extensions
Simulator only; few seeds; simplified training environment; a collision penalty does not
guarantee safety. Possible extensions: action masking / safety shield, longer training,
training on mixed densities.
