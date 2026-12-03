# Decision-point PPO (RL track)

## Why this design
ECML2026 reward facts (flatland-rl 4.2.6, verified empirically):
- Any MOVING -> STOPPED transition costs **-250** (voluntary STOP *or* being blocked by a train ahead).
  Staying STOPPED or waiting off-map before departure is free (only delay counts).
- Serving an intermediate stop needs a STOPPED state there (-250); skipping it costs -50, so we route
  straight to the final target.
- Score per scenario = 1 + sum_a max(r_a, -T) / (T * N). Test: 35 scenarios, 36-532 agents, 4 CPUs, no GPU,
  30 min per scenario, evaluation stops if mean completion in a level < 25%.

So the learnable decisions are: depart now or wait, which branch at a switch, and whether to hold before a switch.
Everything else is "keep moving".

## v6: standoffs and distant deadlocks (2026-12-03)
Diagnosing v5 (it 99) showed only 1 of 6 trains arriving on a 6-train validation env. Two trains stood facing each other about 14 cells apart,
with 6 switches in between, and both waited for the other forever. It is a symmetric policy failure: same policy, same view, so both choose "wait".
- **Standoff features** for the first oncoming train on each branch:
  - slack difference: > 0 means I have more time and should give way
  - a fixed tie-break (handle order)
  - how long the oncoming train has itself been waiting
  - the distance to my nearest switch where I could take another branch
  BRANCH_DIM is 24 and the observation has 102 features.
- **Growing idle cost**: 0.2 per step x (1 + wait/100), capped at x5 (= 1.0, like lateness), so standoffs get broken.
- **Distant deadlocks**: trains facing each other on a stretch with no switch in either direction between them (and no target in between)
  can never pass, however far apart they are. Trains behind them on such a stretch are stuck too. Deadlocks are sticky: a breakdown of a stuck
  train frees nothing. Verified on 118, 300 and 532-train episodes: no train judged stuck ever arrived. 20 to 25% of deadlocks are now
  detected while the trains are still apart, so the penalty and blame come earlier.
- Speed: 532 trains take 49 s per episode. The tag is `ppo6`. v5 results are in `runs/ppo5/`.

## v5: idle cost, softer blame, two-stage argmax (2026-12-03)
Diagnosing v4 (it 74 best) showed no deadlocks but parked trains. On a 118-train env, 25 to 46 trains stood still with a free
path ahead for hundreds of steps, and 34 trains never departed. Their action probabilities were about wait-short 0.37,
wait-long 0.45, forward 0.16. Waiting is free until a train is late, and moving risked a deadlock plus blame.
- `--idle_cost 0.2`: a real cost per step for standing still with nothing to wait for. This covers trains ready but not departing, and trains
  stopped while not stuck and not dwelling at a served stop before its departure time. Late arrival costs 1 per step.
- `--blame 0.2`, down from 0.5: less over-caution.
- Two-stage deterministic action: first wait vs go on summed probabilities, then the best action in that group. This applies to the
  submission policy and to validation. Two WAIT actions can no longer outvote a single clear branch.
- The observation is unchanged from v4, so `--init <ppo4 ckpt>` can warm-start. The tag is `ppo5`. v4 results are in `runs/ppo4/`.

## v4: deadlocks and cooperative credit (2026-12-03)
Diagnosing v3 (it 74) showed few forced stops but mass gridlock. On t03, 107 of 118 trains ended stopped:
8 head-on pairs on single track, with queues behind them. Changes:
- **Deadlock detection** (obs builder, every step). Trains cannot reverse, so the greatest set of trains whose every exit is
  blocked by trains of the same set can never move again. Broken-down trains are excluded because they recover.
  Occupancy uses flatland's resources, so trains crossing at right angles on level-free crossings (bridges) do not conflict.
  Verified on 3 envs: no train marked stuck ever moved again. All cycles were head-on pairs.
  Each stuck train is mapped to the root cycle it waits on.
- **Potential**: a stuck train immediately gets its end-of-episode loss (target-not-reached at T plus its remaining stops),
  instead of about 1000 steps later.
- **Cooperative credit (`--blame 0.5`)**: the trains forming a deadlock cycle also carry blame x their share of the loss of
  every train trapped behind it. This part is kept at the end of the episode, so it is a real cost, not shaping.
  The score sums over all trains, so one train waiting (its own delay) must beat many trains stuck.
- **Observation (90 features)**:
  - Each branch shows the distance to the first stuck train and the number of stuck trains on its path.
  - Global features: fraction stuck, fraction stopped, and fraction waiting to depart. These let the shared critic anticipate network-wide outcomes.
  - A flag marks decisions that commit to a branch or segment. Those decisions scan 120 cells instead of 48.
  - Stuck trains get no decisions, which removes useless samples.
- **Long horizon**: gamma 0.9995 and lambda 0.98, so the horizon is about a whole episode. The potential is an analytic estimate of each train's
  end-of-episode loss, and the critic learns the remainder.
- The tag is `ppo4`.

## v3: flatland-rl 4.3.0 (2026-12-03)
The post-competition round (flatland-benchmarks #668 / PR #694) is planned on flatland-rl 4.3.0, and 4.3.0 changes the rewards.
Verified empirically on our envs:
- A **voluntary** STOP while moving is now free. Only env-forced stops (blocked by a train, invalid action) cost -250.
- Serving an intermediate stop (STOPPED at one of its (position, direction) alternatives) therefore costs only time,
  and skipping costs -50. Serving all 3 stops of a test train gave 0 penalty and an on-time arrival.
  Skipping them gave -150.
- Timetables are built for the route via the stops. That route is about 2x the direct distance, but slack stays >= 0 for every train.
- The agent API changed. position/direction became current_configuration, and initial_position became initial_configuration.
  `ObservationBuilder.reset(env)` replaces `set_env`.
- The base image `flatland-baselines:v4.3.0-py3.12` is plain python (no conda). See the Dockerfile.

Design changes:
- `routing.RailRouter`: BFS distance maps to any set of (position, direction) targets, cached per stop (73 maps, 0.3 s per env).
  It matches flatland's own distance map exactly for final targets.
- obs v3 (80 features):
  - Trains route to the next unserved stop, then to the target. The stop pointer advances when the train is STOPPED at the stop (served),
    when it leaves the stop without stopping, or when the stop becomes unreachable (both count as skipped).
  - New decision points: arriving at the next stop, and the cell ahead holding a stopped, broken or oncoming train.
  - New self features: at-stop flag, time until the stop's earliest departure, remaining and skipped stops, stop slack,
    distance to the next stop, and the cell ahead occupied or blocking. Slack and arrival features use the route via the remaining stops.
  - New branch features: detour w.r.t. the final target, and whether the next stop lies on the branch.
- model priors: waiting is cheaper (moving -2 instead of -4). New priors: ready -1.5, at-stop +4, dwell +2 x (ed - t)/50, blocked-ahead +2.
  All are learnable.
- potential: route via the remaining stops, plus 50 per skipped stop. If the train can no longer arrive, the potential adds 50 per remaining stop.
- Training and evaluation now use `.venv43` (python 3.12, flatland-rl 4.3.0, torch 2.9.1 cu128). The tag is `ppo3`.
  Old envs and pools load fine in 4.3.

## v2 changes (2026-12-03, after inspecting the first 878-iteration run)
The first run (`checkpoint_ppo*.pt`, tag `ppo`) learned to never depart. Testlike argmax was 0.401, and over 70% of
agents were cancelled. Causes and fixes:
1. **Shaping bias**: `gamma*Phi' - Phi` with gamma<1 gave late agents +reward for waiting. Now the shaping is `Phi' - Phi`.
2. **Penalties too far away**: cancellation and not-reached penalties arrive 1000+ steps later, and gamma=0.995 erased them.
   Phi is now the terminal penalty the agent would get if it went to its target now: late arrival, then target-not-reached,
   then cancellation for off-map agents once they can no longer arrive. It is set to 0 at the last step, and gamma is now 0.999 and lambda 0.97.
3. **Per-step departure decisions**: ready agents decided every step (700k wait decisions in one episode), so argmax never departed.
   There are now two macro actions, WAIT_SHORT (5 steps) and WAIT_LONG (20 steps), via `model.HoldTracker`, shared by training and submission.
4. **Entropy collapse and checkpoint choice**: entropy is annealed from 0.03 to 0.005 over 2000 iterations. The best checkpoint is chosen by a deterministic
   (argmax) validation score on 12 held-out pool envs (the last 3 of each stage), every 25 iterations. These envs are excluded from training.
5. **Observation**: ready agents scan 120 cells (on-map agents 48), and distances are normalised by a fixed 120. The scan separates opposing trains
   from crossing (diamond) traffic, records whether the first opposing train is stopped, and records the scanned length. Self features add a
   can-arrive-before-T flag and the cancellation cost. The waiting-time features use a log scale and no longer saturate at 50/100 steps.
   Layout: 66 features, a 5-action mask, the default action and elapsed steps.

The v2 obs/model are not compatible with v1 checkpoints. v2 trains under tag `ppo2`.

## Files
- `obs.py`: `DecisionObsBuilder`. Self features (16) plus 3 branch scans (13 each) along the shortest path:
  oncoming and same-direction trains, deadlock hazard in the next single-track segment, trains about to spawn,
  free run length. Non-deciding agents get a "no decision" vector with a default action. 532 agents take about 35 s per episode.
- `model.py`: `ActorCritic` (shared branch encoder, wait head, value head, learnable priors) and `PPOPolicy` (submission policy).
- `train_ppo.py`: semi-MDP PPO with parameter sharing, CPU rollout workers and a GPU learner.
  The reward is the true env reward / 100 plus potential-based lateness shaping. Curriculum s0 -> s3 by agent count.
- `make_pool.py`: pre-generates training envs into `pool/s0..s3`.

## Commands
```bash
# 1. env pools (s2/s3 take a while; training can start once s0/s1 exist)
python -m reinforcement_learning.ppo.make_pool --workers 14

# 2. train on flatland 4.3 (log: train_ppo6.log, ckpts: checkpoint_ppo6*.pt; VAL lines = argmax validation)
#    14 workers use ~13 GB RAM; --min_free_gb stops cleanly if memory runs low
PYTHONPATH=. .venv43/bin/python -m reinforcement_learning.ppo.train_ppo --workers 14 --episodes_per_iter 20 --iters 3000 \
  2>&1 | tee -a reinforcement_learning/ppo/train_ppo6.out
#    resume: add --resume

# 3. local evaluation on test-like envs (36-532 agents)
PYTHONPATH=. PPO_THREADS=1 PPO_CHECKPOINT=reinforcement_learning/ppo/checkpoint_ppo6_best.pt \
.venv43/bin/python -m tools.evaluate --policy reinforcement_learning.ppo.model.PPOPolicy \
  --obs reinforcement_learning.ppo.obs.DecisionObsBuilder --envs "reinforcement_learning/testlike/*.pkl" --workers 10

# 4. penalty breakdown (cancellation / late / collisions / not reached) and wait-vs-go decisions
PPO_CHECKPOINT=... python -m tools.diagnose --envs "reinforcement_learning/testlike/*.pkl"
# leaderboard-style score (35 stand-in envs, 7 levels x 5, level gate 25%); envs: python -m tools.make_leaderboard_envs
PYTHONPATH=. PPO_CHECKPOINT=... .venv43/bin/python -m tools.leaderboard --workers 8
# comparison baselines: tools.baselines.NeverDepart / AlwaysForward (use with --obs of either builder)
```

## Switching the submission to PPO
Copy the checkpoint to `reinforcement_learning/ppo/checkpoint_ppo.pt` (the default path) and set in the `Dockerfile`:
```
ENV POLICY=reinforcement_learning.ppo.model.PPOPolicy
ENV OBS_BUILDER=reinforcement_learning.ppo.obs.DecisionObsBuilder
```

## Results so far (test-like envs, mean of 10)
| model | mean score |
|---|---|
| NeverDepart baseline (all trains wait) | 0.313 |
| AlwaysForward baseline | 0.297 |
| old attention DQN (`submission/checkpoint_dqn.pt`) | 0.284 (arrival 1-36%), **deprecated** |
| PPO v1 after 40 iterations (`checkpoint_smoke.pt`) | 0.497 |
| PPO v1 best, iter 874, argmax | 0.401 (70%+ never depart) |
| PPO v1 best, iter 874, sampled | 0.593 (arrival 5-35%) |
| PPO v2 untrained (priors only) | 0.395 |

The old DQN (`submission/my_policy.py`, `my_observation_builder.py`, `train_dqn.py`) is deprecated. Its training reward has
no -250 stop, -50 intermediate or cancellation penalties. Its mask forces trains to keep moving, and its observation is O(N^2).
It scores below doing nothing. It is still the policy in the `Dockerfile` (branch `dqn-baseline-submission`) only until a PPO v2 checkpoint replaces it.
