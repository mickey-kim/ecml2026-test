"""Generate a local stand-in for the hidden ECML2026 test set: 7 levels x 5 scenarios = 35 envs.

Follows the public level description (flatland-book challenges/ecml2026/levelconfig):
  level_0: agents 8,11,14,26,28      stops 3,3,4,6,6  no malfunctions
  level_1: agents 36,50,62,118,210   stops 3,3,4,6,6  no malfunctions
  level_2: agents 90,125,150,300,532 stops 3,3,4,6,6  no malfunctions
  level_3: like level_1 + breakdowns
  level_4: like level_2 + breakdowns + departure delays
  level_5: like level_4, more severe malfunctions
  level_6: 532 agents x 5, 6 stops, full map (scene_5), breakdowns + departure delays
           (infrastructure disruptions are not reproduced)
Scenario s uses scene_s (level_6: scene_5). The real generator parameters and seeds are hidden,
so this only approximates the test set.

python -m tools.make_leaderboard_envs --workers 6
"""
import argparse
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
OUT = Path("reinforcement_learning/leaderboard")

SMALL, MID, BIG = (8, 11, 14, 26, 28), (36, 50, 62, 118, 210), (90, 125, 150, 300, 532)
STOPS = (3, 3, 4, 6, 6)
BREAK = (1 / 540, 20, 50)          # rate, min, max duration (as in the starterkit sample scenario)
BREAK_SEVERE = (1 / 270, 20, 80)
DEP = (0.1, 2, 5)                  # departure malfunctions at stops (as in the sample scenario)
DEP_SEVERE = (0.2, 2, 10)
LEVELS = [  # agents, stops, scenes, breakdowns, departure delays
    (SMALL, STOPS, None, None, None),
    (MID, STOPS, None, None, None),
    (BIG, STOPS, None, None, None),
    (MID, STOPS, None, BREAK, None),
    (BIG, STOPS, None, BREAK, DEP),
    (BIG, STOPS, None, BREAK_SEVERE, DEP_SEVERE),
    ((532,) * 5, (6,) * 5, ("scene_5",) * 5, BREAK_SEVERE, DEP_SEVERE),
]


def _effects(brk, dep):
    from flatland.core.effects_generator import EffectsGenerator, MultiEffectsGeneratorWrapped
    from flatland.envs.malfunction_effects_generators import (MalfunctionEffectsGenerator,
                                                              IntermediateStopMalfunctionEffectsGenerator)
    from flatland.envs.malfunction_generators import ParamMalfunctionGen, MalfunctionParameters
    gens = []
    if dep is not None:
        gens.append(IntermediateStopMalfunctionEffectsGenerator(malfunction_rate=dep[0], min_duration=dep[1],
                                                                max_duration=dep[2], earliest_malfunction=0))
    if brk is not None:
        gens.append(MalfunctionEffectsGenerator(ParamMalfunctionGen(MalfunctionParameters(*brk))))
    if not gens:
        return MalfunctionEffectsGenerator(ParamMalfunctionGen(MalfunctionParameters(0.0, 0, 0)))
    return gens[0] if len(gens) == 1 else MultiEffectsGeneratorWrapped(*gens)


def _make(job):
    lvl, s, n, ll, scene, brk, dep = job
    import numpy as np
    from flatland.envs.persistence import RailEnvPersister
    from reinforcement_learning.create_curriculum_env_fixed import create_env
    warnings.filterwarnings("ignore")
    out = OUT / f"level_{lvl}" / f"l{lvl}_s{s}_{scene}_ll-{ll}_a-{n}.pkl"
    if out.exists():
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seed = 2026_00 + 10 * lvl + s
    np.random.seed(seed)
    env = create_env(scene=scene, n_agents=n, line_length=ll, seed=seed)
    env.effects_generator = _effects(brk, dep)
    RailEnvPersister.save(env, str(out))
    return str(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    jobs = []
    for lvl, (agents, stops, scenes, brk, dep) in enumerate(LEVELS):
        for i in range(5):
            scene = scenes[i] if scenes else f"scene_{i + 1}"
            jobs.append((lvl, i + 1, agents[i], stops[i], scene, brk, dep))
    jobs.sort(key=lambda j: j[2])  # small first
    with Pool(a.workers) as pool:
        for path in pool.imap_unordered(_make, jobs):
            print(path, flush=True)


if __name__ == "__main__":
    main()
