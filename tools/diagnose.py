"""Penalty breakdown + behaviour stats for a PPO checkpoint.

PPO_CHECKPOINT=... python -m tools.diagnose --envs "reinforcement_learning/testlike/*.pkl"
"""
import argparse, glob, os, warnings
from collections import Counter
from multiprocessing import Pool
import numpy as np

warnings.filterwarnings("ignore")


def run(path):
    os.environ.setdefault("PPO_THREADS", "1")
    from flatland.envs.persistence import RailEnvPersister
    from flatland.envs.step_utils.states import TrainState
    from reinforcement_learning.ppo.obs import DecisionObsBuilder
    from reinforcement_learning.ppo.model import PPOPolicy
    try:  # flatland >= 4.3: per-penalty breakdown of the ECML2026 rewards
        from flatland.envs.rewards import BaseECML2026Rewards
        rew = BaseECML2026Rewards()
    except ImportError:
        from flatland.envs.rewards import BaseDefaultRewards
        rew = BaseDefaultRewards(cancellation_factor=5.0, cancellation_time_buffer=0.0, target_not_reached_minimum_penalty=100.0,
                                 intermediate_not_served_penalty=50.0, intermediate_late_arrival_penalty_factor=0.5,
                                 intermediate_early_departure_penalty_factor=0.5, collision_factor=250.0)
    pol = PPOPolicy()
    ob = DecisionObsBuilder()
    env, _ = RailEnvPersister.load_new(path, obs_builder=ob, rewards=rew)
    obs = env._get_observations()
    n, T = env.get_num_agents(), env._max_episode_steps
    tot = [Counter() for _ in range(n)]
    dec = Counter()
    stops = Counter()
    first_move = [None] * n
    for _ in range(T):
        o = np.asarray(list(obs.values()), np.float32)
        acts = pol.act_many(env.get_agent_handles(), list(o))
        for h in range(n):
            if o[h, 0] > 0.5:
                kind = "ready" if o[h, 1] > .5 else "moving" if o[h, 2] > .5 else "stopped"
                dec[(kind, "wait" if acts[h] in (0, 4) else "go")] += 1
        prev = [a.state for a in env.agents]
        obs, r, d, _ = env.step(acts)
        for h, a in enumerate(env.agents):
            for k, v in r[h].items():
                tot[h][k] += v
            if prev[h] == TrainState.MOVING and a.state == TrainState.STOPPED:
                stops["voluntary" if acts[h] == 4 else "blocked"] += 1
            if first_move[h] is None and a.state == TrainState.MOVING:
                first_move[h] = env._elapsed_steps
        if d["__all__"]:
            break
    agg = Counter()
    for c in tot:
        agg.update(c)
    per = np.array([sum(c.values()) for c in tot])
    score = np.sum(np.maximum(per, -T)) / (T * n) + 1
    states = Counter(a.state.name for a in env.agents)
    late_dep = [first_move[h] - a.earliest_departure for h, a in enumerate(env.agents) if first_move[h] is not None]
    n_stops = sum(len(a.waypoints) - 2 for a in env.agents)
    skipped = sum(ob._skipped)
    served = sum(ob._leg[h] - ob._skipped[h] for h in range(n) if env.agents[h].state != TrainState.DONE) + \
        sum(len(a.waypoints) - 2 - ob._skipped[h] for h, a in enumerate(env.agents) if a.state == TrainState.DONE)
    return dict(env=os.path.basename(path), n=n, T=T, score=score, agg={k: v / n for k, v in agg.items() if v},
                stops=dict(total=n_stops, served=served, skipped=skipped),
                states=dict(states), dec=dict(dec), forced_stops=dict(stops),
                capped=float(np.mean(per <= -T)), dep_delay=float(np.median(late_dep)) if late_dep else -1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--envs", default="reinforcement_learning/testlike/*.pkl")
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    with Pool(a.workers) as pool:
        res = pool.map(run, sorted(glob.glob(a.envs)), chunksize=1)
    for r in res:
        print(f"\n{r['env']} n={r['n']} T={r['T']} score={r['score']:.3f} capped_at_-T={r['capped']:.2f} median_departure_delay={r['dep_delay']}")
        print("  penalty per agent:", {k: round(v, 1) for k, v in sorted(r['agg'].items(), key=lambda x: x[1])})
        print("  final states:", r['states'], " moving->stopped:", r['forced_stops'], " intermediate stops:", r['stops'])
        print("  decisions:", r['dec'])
    print(f"\nMEAN score {np.mean([r['score'] for r in res]):.3f}")
