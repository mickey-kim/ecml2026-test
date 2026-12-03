"""Pre-generate training env pools (env generation with many agents takes minutes, loading takes <1s).

python -m reinforcement_learning.ppo.make_pool --workers 16
"""
import argparse
import os
import random
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")

POOL_DIR = Path("reinforcement_learning/ppo/pool")
SCENES = ["scene_1", "scene_2", "scene_3", "scene_4", "scene_5"]
# stage -> (count, agent range, line lengths)
STAGES = {
    "s0": (60, (4, 16), (2, 3)),
    "s1": (60, (16, 48), (3, 4)),
    "s2": (50, (48, 120), (3, 4, 6)),
    "s3": (30, (120, 300), (4, 6)),
}


def _make(job):
    stage, idx, seed, scene, n, ll = job
    import numpy as np
    from flatland.envs.persistence import RailEnvPersister
    from reinforcement_learning.create_curriculum_env_fixed import create_env
    warnings.filterwarnings("ignore")
    out = POOL_DIR / stage / f"{stage}_{idx:03d}_{scene}_ll-{ll}_a-{n}.pkl"
    if out.exists():
        return str(out)
    np.random.seed(seed)
    env = create_env(scene=scene, n_agents=n, line_length=ll, seed=seed)
    RailEnvPersister.save(env, str(out))
    return str(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--stages", default="s0,s1,s2,s3")
    a = p.parse_args()
    rng = random.Random(0)
    jobs = []
    for stage in a.stages.split(","):
        count, (lo, hi), lls = STAGES[stage]
        (POOL_DIR / stage).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            jobs.append((stage, i, 10_000 * (int(stage[1]) + 1) + i, rng.choice(SCENES), rng.randint(lo, hi), rng.choice(lls)))
    # small envs first so training can start early
    with Pool(a.workers) as pool:
        for path in pool.imap_unordered(_make, jobs):
            print(path, flush=True)


if __name__ == "__main__":
    main()
