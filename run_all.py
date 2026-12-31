"""Train, evaluate and report. Safe to stop and restart: finished runs are skipped."""
import argparse, os, subprocess, sys

p = argparse.ArgumentParser()
p.add_argument("--quick", action="store_true", help="tiny test of the whole pipeline")
quick = p.parse_args().quick
if quick and os.path.exists("logs") and not os.path.exists(".quick"):
    sys.exit("Real results exist here: run --quick in a copy of the folder.")
if not quick and os.path.exists(".quick"):
    sys.exit("Delete logs, models, results, out and .quick before the full run.")
if quick:
    open(".quick", "w").close()

STEPS, SEEDS, EPISODES = (1200, [0], 1) if quick else (100_000, [0], 15)
REWARDS = ["default", "C"] if quick else ["default", "A", "B", "C"]
SWEEP = {
    "ddqn": [("lr", 1e-4), ("eps-frac", 0.1)],
    "ppo": [("lr", 1e-4), ("clip", 0.1)],
}
if quick:
    SWEEP = {"ddqn": [("lr", 1e-4)], "ppo": [("clip", 0.1)]}


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


jobs = [(a, r, s, None) for r in REWARDS for s in SEEDS for a in ("ddqn", "ppo")]
jobs += [(a, "C", s, hp) for a in SWEEP for hp in SWEEP[a] for s in SEEDS[:1]]
models = []
for i, (algo, reward, seed, hp) in enumerate(jobs, 1):
    tag = f"{hp[0]}{hp[1]}" if hp else ""
    name = f"{algo}_{reward}{'-' + tag if tag else ''}_s{seed}"
    models.append(f"models/{name}.{'pt' if algo == 'ddqn' else 'zip'}")
    if os.path.exists(f"logs/{name}.json"):
        continue
    print(f"[{i}/{len(jobs)}] training {name}", flush=True)
    extra = [f"--{hp[0]}", hp[1], "--tag", tag] if hp else []
    run(f"{algo}.py", "--reward", reward, "--seed", seed, "--steps", STEPS, *extra)

for m in ["random", "idle", *models]:
    name = os.path.splitext(os.path.basename(m))[0]
    if not os.path.exists(f"results/{name}.csv"):
        # sensitivity models are only tested at density 1
        densities = [1.0] if "-" in name else [0.5, 1.0, 2.0]
        run("evaluate.py", m, "--episodes", EPISODES, "--densities", *densities)
run("report.py")
