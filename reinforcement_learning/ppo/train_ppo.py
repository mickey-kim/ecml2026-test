"""Decision-point (semi-MDP) PPO with parameter sharing for ECML2026 Flatland.

Reward = true ECML2026 per-agent env reward / 100 + potential shaping F = Phi(s') - Phi(s).

Phi(s) = -(terminal penalty the agent would get if it now drove on via its remaining stops) / 100,
with route = remaining distance via the remaining intermediate stops (obs builder route_info):
  * done                          -> 0 (its penalty has already been paid by the env)
  * can still arrive before T     -> late-arrival penalty  max(0, t + route - latest_arrival)
  * on map, cannot arrive         -> target-not-reached    max(100, t + route - latest_arrival) + 50 per remaining stop
  * off map, cannot arrive        -> min(that, cancellation 5 * shortest travel time + 50 per stop)
  + 50 per intermediate stop already skipped; capped at T like the score.
  * deadlocked (obs builder: can never move again) -> target-not-reached at T, immediately.
Idle cost (--idle_cost 0.2, growing x1 -> x5 with the length of the wait): a real cost per step for standing still with nothing to wait for (ready but not
departing, or stopped while not stuck and not dwelling at a stop before its departure time). Without it,
waiting is free until a train is late, and the policy learned to park trains with a free path ahead.

Cooperative credit ("blame", --blame 0.2): trains that form a deadlock cycle also carry blame x (their share of)
the loss of every train trapped behind that deadlock, and this part is *kept* at the end of the episode (a real
cost, not shaping). A train that blocks a single track therefore pays for the queue it creates, so the policy
learns that one train waiting (own delay) is better than many trains stuck (the score sums all trains). At the last step Phi is set to 0 because the env pays the real penalty then.
The shaping is *not* multiplied by gamma: with gamma < 1, gamma*Phi' - Phi contains -(1-gamma)*Phi > 0
for late agents, which paid them for waiting (the bug of the first run). Phi' - Phi telescopes to a constant
per agent, and the residual discount bias only penalises time spent in bad (negative-Phi) states.
This brings the end-of-episode cancellation / not-reached penalties forward to the moment they become
unavoidable, instead of 1000+ steps later where gamma would wipe them out.

Decisions are semi-MDP: macro WAIT (model.HoldTracker) holds an agent for 5 or 20 steps.
Best checkpoint = deterministic (argmax) validation score on fixed held-out envs, i.e. the way the
submission actually acts.

Rollouts: CPU worker processes, one full episode each. Learner: GPU.

python -m reinforcement_learning.ppo.train_ppo --workers 14 --iters 3000
"""
import argparse
import glob
import os
import random
import time
import warnings
from collections import deque
from multiprocessing import get_context

import numpy as np

warnings.filterwarnings("ignore")

CKPT_DIR = "reinforcement_learning/ppo"
POOL_DIR = "reinforcement_learning/ppo/pool"
CURRICULUM_DIR = "reinforcement_learning/curriculum/curriculum/example_curriculum"

# held-out validation envs (fixed, never trained on): last VAL_PER_STAGE files of each pool stage
VAL_PER_STAGE = 3
VAL_STAGES = ("s0", "s1", "s2", "s3")


def _val_files():
    out = []
    for st in VAL_STAGES:
        out += sorted(glob.glob(f"{POOL_DIR}/{st}/*.pkl"))[-VAL_PER_STAGE:]
    return out


# (name, env globs with weights, promote when mean score over window >= threshold)
STAGES = [
    ("s0", [(f"{CURRICULUM_DIR}/*_a-1*.pkl", 0.3), (f"{POOL_DIR}/s0/*.pkl", 0.7)], 0.80),
    ("s1", [(f"{POOL_DIR}/s0/*.pkl", 0.3), (f"{POOL_DIR}/s1/*.pkl", 0.7)], 0.70),
    ("s2", [(f"{POOL_DIR}/s1/*.pkl", 0.3), (f"{POOL_DIR}/s2/*.pkl", 0.7)], 0.65),
    ("s3", [(f"{POOL_DIR}/s1/*.pkl", 0.15), (f"{POOL_DIR}/s2/*.pkl", 0.35), (f"{POOL_DIR}/s3/*.pkl", 0.5)], 1.01),
]


# ---------------------------------------------------------------- rollout worker
_W = {}


def _release_env_caches():
    """RailEnv uses @lru_cache on instance methods, which keeps every env ever created alive
    (~130 MB per 100-agent episode). Clear those caches after each episode."""
    import gc
    from flatland.envs.rail_env import RailEnv
    for name in dir(RailEnv):
        fn = getattr(RailEnv, name, None)
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
    gc.collect()


def _mem_available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("inf")


def _worker_init():
    import torch
    torch.set_num_threads(1)
    from reinforcement_learning.ppo.model import ActorCritic
    _W["model"] = ActorCritic()
    _W["model"].eval()


def run_episode(job):
    import torch
    from flatland.envs.persistence import RailEnvPersister
    from flatland.envs.rewards import ECML2026Rewards
    from flatland.envs.step_utils.states import TrainState
    from reinforcement_learning.ppo.obs import (DecisionObsBuilder, OBS_DIM, N_POLICY_ACTIONS, DEFAULT_IDX,
                                                agent_initial, STOP_PENALTY)
    from reinforcement_learning.ppo.model import to_env_actions, wait_env_action, HoldTracker, select_deterministic

    env_path, state_dict, seed, gamma, lam, shaping, deterministic, blame, idle_cost = job
    model = _W["model"]
    model.load_state_dict(state_dict)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    env, _ = RailEnvPersister.load_new(env_path, obs_builder=DecisionObsBuilder(), rewards=ECML2026Rewards())
    env.reset(regenerate_rail=False, regenerate_schedule=False, random_seed=int(seed))
    obs_dict = env._get_observations()
    n = env.get_num_agents()
    T = env._max_episode_steps
    dm = env.distance_map.get()
    agents = env.agents

    def _dist(h, p, d):
        v = dm[h, p[0], p[1], d]
        return v if np.isfinite(v) else 300.0

    ob = env.obs_builder
    inits = [agent_initial(a) for a in agents]
    cancel = np.array([5.0 * _dist(h, *inits[h]) for h in range(n)])
    n_stops = np.array([len(a.waypoints) - 2 for a in agents])

    def own_pen(h):
        """Terminal penalty agent h would get if it drove on via its remaining stops (0 when done)."""
        a = agents[h]
        if a.state == TrainState.DONE:
            return 0.0
        t = env._elapsed_steps
        route, n_rem, n_skip = ob.route_info(h)
        on_map = a.state.is_on_map_state()
        pen = STOP_PENALTY * n_skip
        if h in ob._doomed:
            # stuck for good: target-not-reached at the end, remaining stops lost
            pen += max(100.0, T + route - a.latest_arrival) + STOP_PENALTY * n_rem
        elif t + route <= T:
            pen += max(0.0, t + route - a.latest_arrival)
        else:
            # cannot arrive: target-not-reached (or cancellation if still off map); remaining stops are lost too
            pen += max(100.0, t + route - a.latest_arrival) + STOP_PENALTY * n_rem
            if not on_map:
                pen = min(pen, cancel[h] + STOP_PENALTY * n_stops[h])
        return min(pen, T)

    def blame_pen(h):
        """Share of the loss of trains trapped behind a deadlock that agent h is a root cause of."""
        if blame <= 0.0:
            return 0.0
        fol, share = ob.blame_followers(h)
        return min(blame * share * sum(own_pen(j) for j in fol), T) if fol else 0.0

    def phi(h):
        return -(own_pen(h) + blame_pen(h)) / 100.0

    def idle(h):
        """Steps a train has been standing still with nothing to wait for (0 = not idle): ready to depart
        (always past earliest departure) or stopped on the map, but not stuck for good and not dwelling at a
        served stop before its departure time."""
        a = agents[h]
        st = a.state
        t = env._elapsed_steps
        if h in ob._doomed:
            return 0
        if st == TrainState.READY_TO_DEPART:
            return max(1, t - a.earliest_departure)
        if st != TrainState.STOPPED:
            return 0
        ed = ob._served_ed[h]
        if ed is not None and t < ed:
            return 0
        return max(1, t - ob._stopped_since.get(h, t))

    def phi_end(h):
        # the env pays the agent's own terminal penalty at the end; the blame is not paid by the env,
        # so it stays in the potential (i.e. it is a real cost for the agent, not just shaping)
        return -blame_pen(h) / 100.0

    # per-agent chains of transitions
    chains = [[] for _ in range(n)]  # each: [obs, mask, act, logp, value, R, disc, done]
    pending = [None] * n
    phis = np.array([phi(h) for h in range(n)], dtype=np.float64)
    ep_rew = np.zeros(n)
    n_dec = 0
    hold = HoldTracker()
    keys = list(range(n))

    for _ in range(T):
        obs = np.stack([obs_dict[h] for h in range(n)]).astype(np.float32)
        actions = obs[:, DEFAULT_IDX].astype(np.int64)
        dec, held = hold.split(obs, np.nonzero(obs[:, 0] > 0.5)[0], keys)
        for h in held:
            actions[h] = wait_env_action(obs[h])
        if len(dec):
            o = torch.from_numpy(obs[dec, :OBS_DIM])
            m = torch.from_numpy(obs[dec, OBS_DIM:OBS_DIM + N_POLICY_ACTIONS])
            with torch.no_grad():
                logits, values = model(o, m)
                dist = torch.distributions.Categorical(logits=logits)
                pa = select_deterministic(logits) if deterministic else dist.sample()
                logp = dist.log_prob(pa)
            pa_np = pa.numpy()
            actions[dec] = to_env_actions(pa_np, obs[dec])
            hold.record(obs, dec, keys, pa_np)
            n_dec += len(dec)
            for j, h in enumerate(dec):
                if pending[h] is not None:
                    chains[h].append(pending[h])
                pending[h] = [obs[h, :OBS_DIM], obs[h, OBS_DIM:OBS_DIM + N_POLICY_ACTIONS], int(pa_np[j]),
                              float(logp[j]), float(values[j]), 0.0, 1.0, 0.0]
        obs_dict, rewards, dones, _ = env.step({h: int(actions[h]) for h in range(n)})
        all_done = dones["__all__"]
        for h in range(n):
            r_env = rewards.get(h, 0.0)
            ep_rew[h] += r_env
            p = pending[h]
            if p is None:
                if shaping:
                    phis[h] = phi(h)
                continue
            r = r_env / 100.0
            if idle_cost > 0.0:
                dur = idle(h)
                if dur:
                    # real cost, growing with the wait (x1 -> x5 over 400 steps) so that standoffs get broken
                    r -= idle_cost * min(5.0, 1.0 + dur / 100.0) / 100.0
            if shaping:
                new_phi = phi_end(h) if all_done else phi(h)
                r += new_phi - phis[h]
                phis[h] = new_phi
            p[5] += p[6] * r
            p[6] *= gamma
            if agents[h].state == TrainState.DONE or all_done:
                p[7] = 1.0
                chains[h].append(p)
                pending[h] = None
        if all_done:
            break
    for h in range(n):  # safety: episode ended without done flag
        if pending[h] is not None:
            pending[h][7] = 1.0
            chains[h].append(pending[h])

    # GAE over each agent's semi-MDP chain
    O, M, A, LP, ADV, RET = [], [], [], [], [], []
    for ch in chains:
        next_v, next_adv = 0.0, 0.0
        for tr in reversed(ch):
            ob, mk, a, lp, v, R, disc, done = tr
            nv = 0.0 if done else next_v
            delta = R + disc * nv - v
            adv = delta + (0.0 if done else disc * lam * next_adv)
            O.append(ob); M.append(mk); A.append(a); LP.append(lp); ADV.append(adv); RET.append(adv + v)
            next_v, next_adv = v, adv

    score = float(np.sum(np.maximum(ep_rew, -T)) / (T * n) + 1)
    arrived = float(np.mean([a.state == TrainState.DONE for a in agents]))
    stats = dict(env=os.path.basename(env_path), n=n, score=score, arrived=arrived, steps=env._elapsed_steps, decisions=n_dec)
    del env, agents, dm, obs_dict, chains, pending
    _release_env_caches()
    if not O or deterministic:
        return None, stats
    batch = dict(obs=np.asarray(O, np.float32), mask=np.asarray(M, np.float32), act=np.asarray(A, np.int64),
                 logp=np.asarray(LP, np.float32), adv=np.asarray(ADV, np.float32), ret=np.asarray(RET, np.float32))
    return batch, stats


# ---------------------------------------------------------------------- terminal output
STAGE_ICON = {"s0": "🟢", "s1": "🟡", "s2": "🟠", "s3": "🔴"}
STAGE_DESC = {"s0": "열차 1~16대", "s1": "열차 16~48대", "s2": "열차 48~120대", "s3": "열차 120~300대"}


def _bar(x, width=10):
    x = min(max(x, 0.0), 1.0)
    n = int(round(x * width))
    return "█" * n + "·" * (width - n)


def pretty_iter(ep, it, stage, promote_at, score, arr, win, n_win, ent, kl, vl, n_dec, sec):
    goal = f"승급 {promote_at:.2f}" if promote_at <= 1.0 else "마지막 단계"
    warn = []
    if ent < 0.1:
        warn.append("⚠️ 엔트로피 낮음")
    if abs(kl) > 0.03:
        warn.append("⚠️ KL 큼")
    return (f"🚂 에피소드 {ep:>7,} │ {STAGE_ICON.get(stage, '')} {stage} │ "
            f"🎯 점수 {score:.3f} │ 🏁 도착 {arr * 100:5.1f}% {_bar(arr)} │ "
            f"📈 최근{n_win}판 {win:.3f} ({goal}) │ "
            f"🎲 엔트로피 {ent:.2f} · KL {kl:+.4f} · 가치손실 {vl:.3f} │ 🧩 결정 {n_dec:,} │ ⏱ {sec:.0f}s"
            + (" │ " + " ".join(warn) if warn else ""))


def pretty_val(ep, score, arr, per, sec, best):
    return ("━" * 100 + "\n"
            f"✅ 검증 (제출 방식, env 12개) │ 에피소드 {ep:,} │ 🎯 점수 {score:.3f} │ 🏁 도착 {arr * 100:.1f}% {_bar(arr)} │ ⏱ {sec:.0f}s"
            + ("  🏆 최고 기록! 체크포인트 저장" if best else "") + "\n"
            f"   env별 점수 │ " + " │ ".join(f"{STAGE_ICON[k]} {k}: " + " ".join(f"{x:.2f}" for x in per[3 * i:3 * i + 3])
                                       for i, k in enumerate(("s0", "s1", "s2", "s3"))) + "\n"
            + "━" * 100)


# ---------------------------------------------------------------------- learner
def sample_env(stage_idx, rng, exclude=frozenset()):
    _, specs, _ = STAGES[stage_idx]
    files, weights = [], []
    for g, w in specs:
        fs = sorted(f for f in glob.glob(g) if f not in exclude)
        if fs:
            files.append(fs)
            weights.append(w)
    k = rng.choices(range(len(files)), weights=weights)[0]
    return rng.choice(files[k])


def main():
    import torch
    import torch.nn.functional as F
    from reinforcement_learning.ppo.model import ActorCritic

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--episodes_per_iter", type=int, default=20)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.9995, help="~2000-step horizon = whole episode")
    ap.add_argument("--lam", type=float, default=0.98)
    ap.add_argument("--idle_cost", type=float, default=0.2,
                    help="cost per step of standing still with nothing to wait for (late arrival costs 1 per step)")
    ap.add_argument("--init", default=None, help="initialise model weights from this checkpoint (fresh optimiser/iter)")
    ap.add_argument("--blame", type=float, default=0.2,
                    help="share of trapped followers' loss charged to the trains forming the deadlock")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.03, help="initial entropy coefficient")
    ap.add_argument("--ent_final", type=float, default=0.005, help="entropy coefficient after annealing")
    ap.add_argument("--ent_anneal_iters", type=int, default=2000)
    ap.add_argument("--val_every", type=int, default=25, help="deterministic validation every N iters (0 = off)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--no_shaping", action="store_true")
    ap.add_argument("--stage", type=int, default=None, help="force start stage")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="ppo6")
    ap.add_argument("--min_free_gb", type=float, default=8.0, help="stop cleanly if available RAM drops below this")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    stage_idx, it0 = 0, 0
    ckpt_path = os.path.join(CKPT_DIR, f"checkpoint_{args.tag}.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        stage_idx, it0 = ck.get("stage_idx", 0), ck.get("iter", 0)
        best_val = ck.get("best_val", -1e9)
        print(f"🔁 이어서 학습: {ckpt_path} │ 단계 {STAGES[stage_idx][0]} │ 에피소드 {it0 * args.episodes_per_iter:,} │ 최고 검증 {best_val:.3f}")
    else:
        best_val = -1e9
        if args.init:
            ck = torch.load(args.init, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            print(f"initialised weights from {args.init}")
    if args.stage is not None:
        stage_idx = args.stage

    rng = random.Random(1234 + it0)
    window = deque(maxlen=60)
    val_files = _val_files()
    val_set = frozenset(val_files)
    print(f"🧪 검증 env {len(val_files)}개 (학습에 안 씀): " + ", ".join(os.path.basename(f).split("_scene")[0] for f in val_files), flush=True)
    print(f"🚀 학습 시작 │ 태그 {args.tag} │ 워커 {args.workers} │ 반복당 {args.episodes_per_iter}판 │ "
          f"목표 {args.iters * args.episodes_per_iter:,}판 │ γ {args.gamma} λ {args.lam} │ 대기비용 {args.idle_cost} │ 책임 {args.blame}", flush=True)
    ctx = get_context("spawn")
    log = open(os.path.join(CKPT_DIR, f"train_{args.tag}.log"), "a")

    with ctx.Pool(args.workers, initializer=_worker_init, maxtasksperchild=10) as pool:
        for it in range(it0, args.iters):
            t0 = time.time()
            avail = _mem_available_gb()
            if avail < args.min_free_gb:
                msg = f"!!! only {avail:.1f} GB RAM available (< {args.min_free_gb}), stopping cleanly; resume with --resume"
                print(f"🛑 메모리 부족: 여유 {avail:.1f}GB (< {args.min_free_gb}GB) → 안전하게 멈춤. --resume 으로 이어서 학습하세요", flush=True)
                log.write(msg + "\n"); log.flush()
                break
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            jobs = [(sample_env(stage_idx, rng, val_set), sd, rng.randrange(1 << 30), args.gamma, args.lam,
                     not args.no_shaping, False, args.blame, args.idle_cost)
                    for _ in range(args.episodes_per_iter)]
            results = pool.map(run_episode, jobs, chunksize=1)
            batches = [b for b, _ in results if b is not None]
            stats = [s for _, s in results]
            for s in stats:
                window.append(s["score"])
            t_roll = time.time() - t0
            if not batches:
                continue
            data = {k: torch.from_numpy(np.concatenate([b[k] for b in batches])).to(device) for k in batches[0]}
            N = data["obs"].shape[0]
            adv = data["adv"]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            ent_coef = args.ent + (args.ent_final - args.ent) * min(1.0, it / max(1, args.ent_anneal_iters))
            model.train()
            pl_sum = vl_sum = ent_sum = kl_sum = 0.0
            n_mb = 0
            for _ in range(args.epochs):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, args.minibatch):
                    idx = perm[s:s + args.minibatch]
                    logits, v = model(data["obs"][idx], data["mask"][idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    lp = dist.log_prob(data["act"][idx])
                    ratio = torch.exp(lp - data["logp"][idx])
                    a = adv[idx]
                    pl = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                    vl = F.smooth_l1_loss(v, data["ret"][idx])
                    ent = dist.entropy().mean()
                    loss = pl + 0.5 * vl - ent_coef * ent
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    with torch.no_grad():
                        kl_sum += (data["logp"][idx] - lp).mean().item()
                    pl_sum += pl.item(); vl_sum += vl.item(); ent_sum += ent.item(); n_mb += 1
            model.eval()
            del data, adv, batches, results

            mean_score = float(np.mean([s["score"] for s in stats]))
            mean_arr = float(np.mean([s["arrived"] for s in stats]))
            wmean = float(np.mean(window))
            msg = (f"it {it:5d} {STAGES[stage_idx][0]} score {mean_score:.3f} arr {mean_arr:.3f} win {wmean:.3f} "
                   f"N {N:6d} ec {ent_coef:.3f} pl {pl_sum/n_mb:+.4f} vl {vl_sum/n_mb:.4f} ent {ent_sum/n_mb:.3f} kl {kl_sum/n_mb:+.4f} "
                   f"roll {t_roll:.0f}s tot {time.time()-t0:.0f}s")
            ep_done = (it + 1) * args.episodes_per_iter
            print(pretty_iter(ep_done, it, STAGES[stage_idx][0], STAGES[stage_idx][2], mean_score, mean_arr, wmean,
                              len(window), ent_sum / n_mb, kl_sum / n_mb, vl_sum / n_mb, N, time.time() - t0), flush=True)
            log.write(msg + "\n"); log.flush()

            # deterministic validation on fixed held-out envs (argmax + holds, exactly like the submission)
            val_msg = None
            if args.val_every and val_files and (it + 1) % args.val_every == 0:
                tv = time.time()
                sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                vjobs = [(f, sd, 7, args.gamma, args.lam, False, True, 0.0, 0.0) for f in val_files]
                vstats = [st for _, st in pool.map(run_episode, vjobs, chunksize=1)]
                vscore = float(np.mean([v["score"] for v in vstats]))
                varr = float(np.mean([v["arrived"] for v in vstats]))
                per = " ".join(f"{v['score']:.2f}" for v in vstats)
                val_msg = f"VAL it {it:5d} score {vscore:.3f} arr {varr:.3f} [{per}] {time.time()-tv:.0f}s"
                is_best = vscore > best_val
                if is_best:
                    best_val = vscore
                    val_msg += " *best*"
                val_pretty = pretty_val((it + 1) * args.episodes_per_iter, vscore, varr,
                                        [round(v["score"], 2) for v in vstats], time.time() - tv, is_best)

            ck = dict(model=model.state_dict(), opt=opt.state_dict(), stage_idx=stage_idx, iter=it + 1,
                      window_score=wmean, best_val=best_val, args=vars(args))
            torch.save(ck, ckpt_path)
            if val_msg is not None:
                print(val_pretty, flush=True)
                log.write(val_msg + "\n"); log.flush()
                if val_msg.endswith("*best*"):
                    torch.save(ck, os.path.join(CKPT_DIR, f"checkpoint_{args.tag}_best.pt"))
            if it % 50 == 0:
                torch.save(ck, os.path.join(CKPT_DIR, f"checkpoint_{args.tag}_it{it:05d}.pt"))

            if len(window) >= 40 and wmean >= STAGES[stage_idx][2] and stage_idx < len(STAGES) - 1:
                nxt = stage_idx + 1
                if any(glob.glob(g) for g, _ in STAGES[nxt][1] if "/s" in g and g.endswith(f"s{nxt}/*.pkl")):
                    stage_idx = nxt
                    window.clear()
                    st_new = STAGES[stage_idx][0]
                    print(f"\n🎉🎉 승급! {STAGES[stage_idx - 1][0]} → {STAGE_ICON[st_new]} {st_new} ({STAGE_DESC[st_new]}) "
                          f"│ 에피소드 {(it + 1) * args.episodes_per_iter:,} 🎉🎉\n", flush=True)
                    log.write(f"=== promote to {STAGES[stage_idx][0]} ===\n")


if __name__ == "__main__":
    main()
