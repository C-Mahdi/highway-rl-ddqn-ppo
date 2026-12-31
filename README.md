# Safe and Efficient Autonomous Driving with Deep Reinforcement Learning

Double DQN (own PyTorch implementation) and PPO (Stable-Baselines3) on
[HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv), with four reward designs
and three traffic densities.

**Author:** Mahdi Chaabani · [Full report](report.pdf)

## Demo

Balanced reward (C), normal traffic (density 1).

| Episode | Double DQN | PPO |
|---|---|---|
| 1 | ![](videos/ddqn_C_s0.pt-episode-0.gif) | ![](videos/ppo_C_s0.zip-episode-0.gif) |
| 2 | ![](videos/ddqn_C_s0.pt-episode-1.gif) | ![](videos/ppo_C_s0.zip-episode-1.gif) |
| 3 | ![](videos/ddqn_C_s0.pt-episode-2.gif) | ![](videos/ppo_C_s0.zip-episode-2.gif) |

Reward C is not the safest setting: at this density, Double DQN collided in 60% of test episodes and PPO in 86.7%.

Each clip is a single episode; see the tables below for averages.

## Problem

- **Observation:** 5 vehicles x (presence, x, y, vx, vy)
- **Actions:** lane left, idle, lane right, faster, slower
- **Training:** `highway-fast-v0`, 100,000 steps. **Testing:** `highway-v0`

| Reward | Aim | Speed | Crash | Lane change | Speed change |
|---|---|---|---|---|---|
| default | HighwayEnv reward | - | - | - | - |
| A | efficiency | 1.0 | 1.0 | 0 | 0 |
| B | safety | 0.3 | 5.0 | 0.1 | 0.05 |
| C | balanced | 0.6 | 2.0 | 0.05 | 0.02 |

## Results at density 1.0

15 test episodes per model. Seeds: 3 (default), 2 (A), 1 (B, C).

| Policy | Collision rate | Speed (m/s) | Distance (m) |
|---|---|---|---|
| PPO default | 6.7% | 20.9 | 806 |
| PPO B | 6.7% | 21.5 | 810 |
| Double DQN B | 46.7% | 26.5 | 864 |
| Double DQN default | 48.9% | 24.7 | 692 |
| Double DQN C | 60.0% | 28.0 | 693 |
| Double DQN A | 86.7% | 28.4 | 574 |
| PPO C | 86.7% | 26.2 | 517 |
| PPO A | 96.7% | 26.1 | 469 |
| Idle / Random | 100% | 24.3 / 24.9 | 463 / 245 |

- The safest policies (PPO default and B) drive slowly.
- A higher training return did not always mean safer driving.
- No policy handles density 2.0: collision rates are above 90%.

## Learning curves

| Default | Reward A |
|---|---|
| ![](out/curves_default.png) | ![](out/curves_A.png) |
| **Reward B** | **Reward C** |
| ![](out/curves_B.png) | ![](out/curves_C.png) |

## Evaluation

### Safety
![Collision rate](out/crash.png)
![Completed episodes](out/completed.png)
![Near-miss rate](out/near_miss_rate.png)

### Efficiency and behaviour
![Speed](out/speed.png)
![Distance](out/distance.png)
![Lane changes](out/lane_changes.png)

### Sensitivity and cost
![Sensitivity](out/sensitivity.png)
![Inference time](out/inference_ms.png)

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py
```

The results above use 15 test episodes: set this value in `run_all.py` to reproduce them.

Record the demo clips (needs trained models):

```bash
python evaluate.py models/ppo_default_s0.zip models/ddqn_B_s0.pt --densities 1 2 --episodes 3 --video
python make_gifs.py
```

## Limitations

Few seeds and test episodes, a simplified training simulator, and no safety guarantee
from a collision penalty.