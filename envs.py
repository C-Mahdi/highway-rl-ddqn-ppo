import gymnasium as gym
import highway_env  # noqa: F401 (registers highway-v0)
import numpy as np

# weights: speed, crash, lane change, speed change
WEIGHTS = {"A": (1.0, 1.0, 0.0, 0.0),
           "B": (0.3, 5.0, 0.1, 0.05),
           "C": (0.6, 2.0, 0.05, 0.02)}


class Reward(gym.Wrapper):
    def __init__(self, env, name):
        super().__init__(env)
        self.w = WEIGHTS[name]

    def step(self, action):
        lane = self.unwrapped.vehicle.target_lane_index[2]
        obs, _, term, trunc, info = self.env.step(action)
        car = self.unwrapped.vehicle
        ws, wc, wl, wa = self.w
        r = (ws * np.clip((car.speed - 20) / 10, 0, 1)
             - wc * car.crashed
             - wl * (car.target_lane_index[2] != lane)
             - wa * (int(action) in (3, 4)))
        return obs, float(r), term, trunc, info


def make_env(reward="default", density=1.0, render=None, env_id="highway-fast-v0"):
    env = gym.make(env_id, render_mode=render,
                   config={"vehicles_density": density})
    if reward != "default":
        env = Reward(env, reward)
    env = gym.wrappers.FlattenObservation(env)
    return gym.wrappers.RecordEpisodeStatistics(env)
