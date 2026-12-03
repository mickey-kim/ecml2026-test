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

# 2. train (log: reinforcement_learning/ppo/train_ppo2.log, ckpts: checkpoint_ppo2*.pt; VAL lines = argmax validation)
#    14 workers use ~13 GB RAM; --min_free_gb stops cleanly if memory runs low
nohup python -m reinforcement_learning.ppo.train_ppo --workers 14 --episodes_per_iter 20 --iters 3000 \
  > reinforcement_learning/ppo/train_ppo2.out 2>&1 &
#    resume: add --resume

# 3. local evaluation on test-like envs (36-532 agents)
PPO_THREADS=1 PPO_CHECKPOINT=reinforcement_learning/ppo/checkpoint_ppo2_best.pt \
python -m tools.evaluate --policy reinforcement_learning.ppo.model.PPOPolicy \
  --obs reinforcement_learning.ppo.obs.DecisionObsBuilder --envs "reinforcement_learning/testlike/*.pkl" --workers 10

# 4. penalty breakdown (cancellation / late / collisions / not reached) and wait-vs-go decisions
PPO_CHECKPOINT=... python -m tools.diagnose --envs "reinforcement_learning/testlike/*.pkl"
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
