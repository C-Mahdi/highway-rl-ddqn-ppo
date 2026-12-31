import argparse, os, time
import numpy as np
import pandas as pd
import torch
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from ddqn import network
from envs import make_env


def load(path, env):
    if path == "random":
        return lambda o: env.action_space.sample()
    if path == "idle":
        return lambda o: 1
    if path.endswith(".pt"):
        q = network(env.observation_space.shape[0], env.action_space.n)
        q.load_state_dict(torch.load(path))
        return lambda o: int(q(torch.as_tensor(o)).argmax())
    model = PPO.load(path, device="cpu")
    return lambda o: int(model.predict(o, deterministic=True)[0])


def evaluate(path, density, episodes, video):
    env = make_env(density=density, render="rgb_array" if video else None,
                   env_id="highway-v0")
    if video:
        env = RecordVideo(env, "videos", name_prefix=os.path.basename(path),
                          episode_trigger=lambda i: i < 3)
    env.action_space.seed(0)
    policy = load(path, env)
    rows, times = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=10_000 + ep)  # test seeds, same for all models
        car = env.unwrapped.vehicle
        x0, speeds, lanes, near, done = car.position[0], [], 0, 0, False
        while not done:
            lane = car.target_lane_index[2]
            t = time.perf_counter()
            with torch.no_grad():
                action = policy(obs)
            times.append(time.perf_counter() - t)
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
            speeds.append(car.speed)
            lanes += car.target_lane_index[2] != lane
            front, _ = env.unwrapped.road.neighbour_vehicles(car, car.lane_index)
            if front is not None:
                gap = front.position[0] - car.position[0] - car.LENGTH
                closing = car.speed - front.speed
                near += bool(closing > 0 and gap / closing < 1.5)
        rows.append({"crash": car.crashed, "completed": not car.crashed, "speed": np.mean(speeds),
                     "distance": car.position[0] - x0, "steps": len(speeds),
                     "lane_changes": lanes, "near_miss_rate": near / len(speeds)})
    env.close()
    res = pd.DataFrame(rows).astype(float).mean().to_dict()
    res["inference_ms"] = 1000 * np.mean(times)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="model files, 'random' or 'idle'")
    p.add_argument("--densities", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--video", action="store_true")
    a = p.parse_args()
    os.makedirs("results", exist_ok=True)
    for m in a.models:
        name = os.path.splitext(os.path.basename(m))[0]
        out = []
        for d in a.densities:
            out.append({"model": name, "density": d,
                        **evaluate(m, d, a.episodes, a.video)})
            print(out[-1])
        if not a.video:  # recording videos never changes the results
            pd.DataFrame(out).to_csv(f"results/{name}.csv", index=False)
