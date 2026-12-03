"""Leaderboard-style local score on the 35 stand-in envs from tools.make_leaderboard_envs.

Score = sum of the 35 per-scenario scores (max 35). Like the official evaluation, levels run in order and the
evaluation stops after the first level whose mean completion (arrival rate) is below 25%; later levels score 0.
Both the gated and the ungated totals are printed.

PPO_CHECKPOINT=reinforcement_learning/ppo/checkpoint_ppo.pt python -m tools.leaderboard --workers 8
"""
import argparse
import glob
import os
import re
import warnings
from multiprocessing import Pool

import numpy as np

from tools.evaluate import run_one

warnings.filterwarnings("ignore")
GATE = 0.25
REFERENCE = [("v4-sipp-locks (winner, non-RL)", 20.84), ("flatland_v3", 12.49),
             ("heuristic baseline", 10.73), ("RL baseline", 9.42)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="reinforcement_learning.ppo.model.PPOPolicy")
    p.add_argument("--obs", default="reinforcement_learning.ppo.obs.DecisionObsBuilder")
    p.add_argument("--root", default="reinforcement_learning/leaderboard")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    os.environ.setdefault("PPO_THREADS", "1")
    files = sorted(glob.glob(f"{a.root}/level_*/*.pkl"))
    if not files:
        raise SystemExit(f"no envs under {a.root}; run python -m tools.make_leaderboard_envs first")
    # biggest first so the pool finishes sooner
    order = sorted(files, key=lambda f: -int(re.search(r"_a-(\d+)", f).group(1)))
    with Pool(a.workers) as pool:
        res = dict(zip(order, pool.map(run_one, [(f, a.policy, a.obs) for f in order], chunksize=1)))

    gated, ungated, stopped_at = 0.0, 0.0, None
    for lvl in sorted({int(re.search(r"level_(\d+)", f).group(1)) for f in files}):
        rs = [res[f] for f in files if f"level_{lvl}/" in f]
        lvl_score = sum(r["score"] for r in rs)
        lvl_arr = float(np.mean([r["arrived"] for r in rs]))
        ungated += lvl_score
        if stopped_at is None:
            gated += lvl_score
        flag = "" if stopped_at is None else "  (not evaluated: gate)"
        print(f"level_{lvl}: score {lvl_score:5.2f}/{len(rs)}  completion {lvl_arr:5.1%}{flag}")
        for r in rs:
            print(f"    {r['env']:32s} n={r['n']:3d} score={r['score']:.3f} arrived={r['arrived']:.2f} time={r['sec']:.0f}s")
        if stopped_at is None and lvl_arr < GATE:
            stopped_at = lvl
            print(f"  -> completion < {GATE:.0%}: official evaluation would stop after level_{lvl}")
    print(f"\nLEADERBOARD-STYLE TOTAL (with level gate): {gated:.2f} / 35")
    print(f"total without gate:                        {ungated:.2f} / 35")
    print("reference leaderboard: " + ", ".join(f"{n} {s}" for n, s in REFERENCE))


if __name__ == "__main__":
    main()
