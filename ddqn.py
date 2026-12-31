import argparse, csv, json, random, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from envs import make_env


def network(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, n_out))


def train(reward, seed, steps, lr=5e-4, gamma=0.95, eps_frac=0.3, tag="", warmup=1000):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = make_env(reward)
    n_obs, n_act = env.observation_space.shape[0], env.action_space.n
    q, target = network(n_obs, n_act), network(n_obs, n_act)
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    buffer = deque(maxlen=50_000)
    run = f"ddqn_{reward}{'-' + tag if tag else ''}_s{seed}"
    Path("models").mkdir(exist_ok=True); Path("logs").mkdir(exist_ok=True)
    log = open(f"logs/{run}.csv", "w", newline="")
    writer = csv.writer(log); writer.writerow(["step", "reward", "length"])
    obs, _ = env.reset(seed=seed); start = time.time()
    for step in range(1, steps + 1):
        eps = max(0.05, 1 - 0.95 * step / (eps_frac * steps))
        if random.random() < eps:
            action = random.randrange(n_act)
        else:
            with torch.no_grad():
                action = int(q(torch.as_tensor(obs)).argmax())
        nxt, r, term, trunc, info = env.step(action)
        buffer.append((obs, action, r, nxt, float(term)))
        obs = nxt
        if term or trunc:
            writer.writerow([step, info["episode"]["r"], info["episode"]["l"]])
            log.flush()
            obs, _ = env.reset()
        if len(buffer) >= warmup:
            s, a, rew, s2, done = (torch.as_tensor(np.array(x)) for x in
                                   zip(*random.sample(buffer, 64)))
            with torch.no_grad():
                best = q(s2).argmax(1, keepdim=True)          # online net selects
                next_q = target(s2).gather(1, best).squeeze(1)  # target net evaluates
                y = rew.float() + gamma * (1 - done.float()) * next_q
            pred = q(s).gather(1, a.long().unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10)
            opt.step()
        if step % 500 == 0:
            target.load_state_dict(q.state_dict())
    torch.save(q.state_dict(), f"models/{run}.pt")
    minutes = (time.time() - start) / 60
    Path(f"logs/{run}.json").write_text(json.dumps({"minutes": minutes, "steps": steps}))
    print(f"{run} done in {minutes:.1f} min")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reward", default="default", choices=["default", "A", "B", "C"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--eps-frac", type=float, default=0.3)
    p.add_argument("--tag", default="")
    train(**vars(p.parse_args()))
