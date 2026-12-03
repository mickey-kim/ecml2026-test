"""Shared actor-critic for decision-point PPO and the submission policy wrapper."""
import os
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from reinforcement_learning.ppo.obs import (OBS_DIM, N_POLICY_ACTIONS, SELF_DIM, BRANCH_DIM, N_BRANCH, N_WAIT,
                                            DEFAULT_IDX, TIME_IDX)

# policy actions: 0 WAIT_SHORT, 1 WAIT_LONG, 2 LEFT, 3 FORWARD, 4 RIGHT
# env actions:
STOP, DO_NOTHING = 4, 0
# macro WAIT: a waiting agent is not asked again for this many steps (it keeps waiting meanwhile)
HOLD_STEPS = (5, 20)


class ActorCritic(nn.Module):
    """Self encoder + shared per-branch encoder; branch logits are scored from (self, branch) pairs,
    so LEFT/FORWARD/RIGHT share weights and the model generalizes across switch geometries."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.self_enc = nn.Sequential(nn.Linear(SELF_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.branch_enc = nn.Sequential(nn.Linear(BRANCH_DIM + 3, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.branch_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.wait_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, N_WAIT))
        self.value_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.register_buffer("branch_id", torch.eye(3))
        # learnable priors (initial values only; trained by PPO like any other weight)
        self.dist_coef = nn.Parameter(torch.tensor(10.0))          # prefer branch towards the next stop / target
        # flatland 4.3: a voluntary stop is free, only being blocked costs -250
        self.wait_bias_moving = nn.Parameter(torch.tensor(-2.0))   # stopping still costs time
        self.wait_bias_stopped = nn.Parameter(torch.tensor(-1.0))
        self.wait_bias_ready = nn.Parameter(torch.tensor(-1.5))    # READY only after earliest departure: usually go
        self.wait_bias_at_stop = nn.Parameter(torch.tensor(4.0))   # stop at the next stop (skipping = -50)
        self.wait_bias_dwell = nn.Parameter(torch.tensor(2.0))     # x (earliest departure - t)/50: wait there
        self.wait_bias_blocked = nn.Parameter(torch.tensor(2.0))   # train ahead stopped/oncoming: stop before being blocked

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        B = obs.shape[0]
        s = self.self_enc(obs[:, :SELF_DIM])
        br = obs[:, SELF_DIM:OBS_DIM].view(B, N_BRANCH, BRANCH_DIM)
        br = torch.cat([br, self.branch_id.expand(B, 3, 3)], dim=-1)
        b = self.branch_enc(br)  # B,3,H
        valid = mask[:, N_WAIT:] > 0.5
        bm = (b * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        b_max = b.masked_fill(~valid.unsqueeze(-1), -1e4).max(1).values
        b_max = torch.where(valid.any(1, keepdim=True), b_max, torch.zeros_like(b_max))
        ctx = torch.cat([s, b_max], -1)
        branch_logits = self.branch_head(torch.cat([s.unsqueeze(1).expand_as(b), b], -1)).squeeze(-1)
        branch_logits = branch_logits - self.dist_coef * br[:, :, 1] + 5.0 * (br[:, :, 2] - 1.0)
        raw = obs[:, :SELF_DIM]
        prior = (self.wait_bias_ready * raw[:, 1] + self.wait_bias_moving * raw[:, 2] + self.wait_bias_stopped * raw[:, 3]
                 + self.wait_bias_at_stop * raw[:, 18] + self.wait_bias_dwell * raw[:, 19].clamp(min=0.0)
                 + self.wait_bias_blocked * raw[:, 23])
        wait_logits = self.wait_head(torch.cat([s, bm], -1)) + prior.unsqueeze(-1)
        logits = torch.cat([wait_logits, branch_logits], -1)
        logits = logits.masked_fill(mask < 0.5, -1e9)
        value = self.value_head(ctx).squeeze(-1)
        return logits, value


def select_deterministic(logits: torch.Tensor) -> torch.Tensor:
    """Two-stage argmax: first wait vs go (summed probabilities, so two WAIT actions cannot outvote a single
    clear branch), then the most likely action within the chosen group."""
    p = torch.softmax(logits, -1)
    p_wait = p[:, :N_WAIT].sum(-1)
    p_go = p[:, N_WAIT:].sum(-1)
    best_wait = p[:, :N_WAIT].argmax(-1)
    best_go = p[:, N_WAIT:].argmax(-1) + N_WAIT
    return torch.where(p_go >= p_wait, best_go, best_wait)


def wait_env_action(obs_row: np.ndarray) -> int:
    """WAIT -> DO_NOTHING when off-map ready (obs[1]), else STOP_MOVING."""
    return DO_NOTHING if obs_row[1] > 0.5 else STOP


def to_env_actions(policy_actions: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """WAIT_* -> wait action per state; LEFT/FORWARD/RIGHT -> env actions 1/2/3."""
    env_a = policy_actions - (N_WAIT - 1)
    wait = policy_actions < N_WAIT
    env_a[wait] = np.where(obs[wait, 1] > 0.5, DO_NOTHING, STOP)
    return env_a


class HoldTracker:
    """Macro WAIT. An agent that chose WAIT_SHORT / WAIT_LONG keeps waiting for HOLD_STEPS steps without
    querying the network, as long as it stays off-map ready or stopped. Used identically in training
    and in the submission policy, so the decision process the policy was trained on is the one it runs in."""

    def __init__(self):
        self.until = {}
        self.last_t = -1

    def split(self, obs: np.ndarray, rows: np.ndarray, keys) -> tuple:
        """rows: candidate decision rows. Returns (rows that must query the network, rows currently held)."""
        t = int(obs[0, TIME_IDX]) if len(obs) else 0
        if t < self.last_t:  # new episode
            self.until.clear()
        self.last_t = t
        ask, held = [], []
        for r in rows:
            k = keys[r]
            u = self.until.get(k)
            if u is not None and t < u and (obs[r, 1] > 0.5 or obs[r, 3] > 0.5):
                held.append(r)
            else:
                if u is not None:
                    del self.until[k]
                ask.append(r)
        return np.asarray(ask, dtype=np.int64), np.asarray(held, dtype=np.int64)

    def record(self, obs: np.ndarray, rows: np.ndarray, keys, policy_actions: np.ndarray):
        t = int(obs[0, TIME_IDX]) if len(obs) else 0
        for r, pa in zip(rows, policy_actions):
            if pa < N_WAIT:
                self.until[keys[r]] = t + HOLD_STEPS[int(pa)]


class PPOPolicy:
    """Submission policy: decision agents go through the network, others take the default action."""

    def __init__(self, checkpoint_path: str = None, deterministic: bool = True):
        torch.set_num_threads(int(os.environ.get("PPO_THREADS", max(1, min(4, os.cpu_count() or 1)))))
        if checkpoint_path is None:
            checkpoint_path = os.environ.get(
                "PPO_CHECKPOINT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoint_ppo.pt"))
        self.model = ActorCritic()
        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.deterministic = deterministic and os.environ.get("PPO_SAMPLE", "0") != "1"
        self.hold = HoldTracker()

    @torch.no_grad()
    def act_many(self, handles: List[int], observations: List[Any], **kwargs) -> Dict[int, int]:
        obs = np.asarray(observations, dtype=np.float32)
        actions = obs[:, DEFAULT_IDX].astype(np.int64)
        dec, held = self.hold.split(obs, np.nonzero(obs[:, 0] > 0.5)[0], handles)
        for r in held:
            actions[r] = wait_env_action(obs[r])
        if len(dec):
            o = torch.from_numpy(obs[dec, :OBS_DIM])
            m = torch.from_numpy(obs[dec, OBS_DIM:OBS_DIM + N_POLICY_ACTIONS])
            logits, _ = self.model(o, m)
            if self.deterministic:
                pa = select_deterministic(logits).numpy()
            else:
                pa = torch.distributions.Categorical(logits=logits).sample().numpy()
            actions[dec] = to_env_actions(pa, obs[dec])
            self.hold.record(obs, dec, handles, pa)
        return {h: int(a) for h, a in zip(handles, actions)}


MyPolicy = PPOPolicy
