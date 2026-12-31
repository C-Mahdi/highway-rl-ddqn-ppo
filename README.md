# Safe highway driving: Double DQN vs PPO

    pip install -r requirements.txt
    python run_all.py          # trains, evaluates, builds tables and figures in out/

It can be stopped and restarted: finished runs are skipped.
To test the installation first, run `python run_all.py --quick` in a COPY of this folder.

Videos (after training):

    python evaluate.py models/ddqn_C_s0.pt models/ppo_C_s0.zip --densities 1 --episodes 3 --video

Training uses highway-fast-v0, evaluation uses highway-v0.
