"""Builds every table and figure of the report in out/."""
import glob, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAME = re.compile(r"(ddqn|ppo)_(default|A|B|C)(?:-(.+))?_s(\d+)$")
METRICS = ["crash", "completed", "speed", "distance", "lane_changes",
           "near_miss_rate", "inference_ms"]
os.makedirs("out", exist_ok=True)


def save(df, name):
    df.round(3).to_csv(f"out/{name}.csv", index=False)
    print(f"\n{name}\n{df.round(3).to_string(index=False)}")


def parse(name):
    m = NAME.match(name)
    if not m:  # baselines
        return {"algo": name, "reward": "-", "tag": "", "seed": 0}
    return {"algo": m[1], "reward": m[2], "tag": m[3] or "", "seed": int(m[4])}


# Evaluation tables: mean and std over seeds
res = pd.concat([pd.read_csv(f) for f in glob.glob("results/*.csv")], ignore_index=True)
res = pd.concat([res, pd.DataFrame([parse(n) for n in res.model])], axis=1)
g = res.groupby(["algo", "reward", "tag", "density"])[METRICS]
table = g.mean().join(g.std().add_suffix("_std")).reset_index()
main = table[table.tag == ""]
save(main.drop(columns="tag"), "evaluation")

# One bar chart per metric and density
for metric in METRICS:
    pivot = main.assign(model=main.algo + " " + main.reward).pivot(
        index="model", columns="density", values=metric)
    pivot.plot.bar(figsize=(9, 4), ylabel=metric)
    plt.tight_layout(); plt.savefig(f"out/{metric}.png", dpi=200); plt.close()

# Learning curves, cost and steps to reach a target
runs, cost = {}, []
for f in glob.glob("logs/*.json"):
    name = os.path.basename(f)[:-5]
    info, log = parse(name), pd.read_csv(f"logs/{name}.csv")
    cost.append({**info, **json.load(open(f))})
    if not info["tag"] and len(log):
        log["smooth"] = log.reward.rolling(50, min_periods=1).mean()
        runs.setdefault((info["reward"], info["algo"]), []).append(log)

# target = 90% of the best smoothed reward reached by any run with that reward
steps_rows = []
for (reward, algo), logs in runs.items():
    best = max(d.smooth.iloc[49:].max() if len(d) > 49 else d.smooth.max()
               for (r, _), ds in runs.items() if r == reward for d in ds)
    hits = [d.step[(d.smooth >= 0.9 * best) & (d.index >= min(49, len(d) - 1))]
            for d in logs]
    reached = [h.iloc[0] for h in hits if len(h)]
    steps_rows.append({"reward": reward, "algo": algo, "target": 0.9 * best,
                       "seeds_reaching_it": f"{len(reached)}/{len(logs)}",
                       "mean_steps": np.mean(reached) if reached else np.nan})
save(pd.DataFrame(steps_rows), "steps_to_target")

c = pd.DataFrame(cost)
save(c[c.tag == ""].groupby(["algo", "reward"])[["minutes", "steps"]].mean().reset_index(),
     "training_cost")

for reward in sorted({r for r, _ in runs}):
    plt.figure()
    for (r, algo), logs in sorted(runs.items()):
        if r != reward:
            continue
        x = np.linspace(0, min(d.step.iloc[-1] for d in logs), 200)
        y = np.array([np.interp(x, d.step, d.smooth) for d in logs])
        plt.plot(x, y.mean(0), label=algo.upper())
        plt.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), alpha=0.2)
    plt.xlabel("environment steps"); plt.ylabel("episode reward")
    plt.title(f"Reward {reward}"); plt.legend()
    plt.savefig(f"out/curves_{reward}.png", dpi=200); plt.close()

# Hyper-parameter sensitivity (reward C, density 1), "base" = default values
s = table[(table.reward == "C") & (table.density == 1.0)].copy()
s["setting"] = s.algo + " " + s.tag.replace("", "base")
save(s[["setting", "crash", "speed", "distance"]], "sensitivity")
if len(s):
    s.set_index("setting")[["crash"]].plot.bar(figsize=(10, 4), legend=False,
                                               ylabel="collision rate")
    plt.tight_layout(); plt.savefig("out/sensitivity.png", dpi=200); plt.close()
