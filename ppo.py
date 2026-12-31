import argparse, json, time
from pathlib import Path
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from envs import make_env

p = argparse.ArgumentParser()
p.add_argument("--reward", default="default", choices=["default", "A", "B", "C"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=100_000)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--gamma", type=float, default=0.95)
p.add_argument("--clip", type=float, default=0.2)
p.add_argument("--tag", default="")
a = p.parse_args()

run = f"ppo_{a.reward}{'-' + a.tag if a.tag else ''}_s{a.seed}"
Path("models").mkdir(exist_ok=True); Path("logs").mkdir(exist_ok=True)
env = Monitor(make_env(a.reward), f"logs/{run}")
model = PPO("MlpPolicy", env, seed=a.seed, learning_rate=a.lr, gamma=a.gamma,
            n_steps=512, batch_size=64, clip_range=a.clip,
            policy_kwargs={"net_arch": [256, 256]}, device="cpu")
start = time.time()
model.learn(a.steps)
model.save(f"models/{run}.zip")
minutes = (time.time() - start) / 60

# same CSV format as ddqn.py
m = pd.read_csv(f"logs/{run}.monitor.csv", skiprows=1)
pd.DataFrame({"step": m.l.cumsum(), "reward": m.r, "length": m.l}).to_csv(
    f"logs/{run}.csv", index=False)
Path(f"logs/{run}.json").write_text(json.dumps({"minutes": minutes, "steps": a.steps}))
print(f"{run} done in {minutes:.1f} min")
