"""Decision-point observation builder for ECML2026 Flatland (RL track).

Design (driven by the ECML2026 reward):
  * MOVING -> STOPPED costs -250 (voluntary stop or being blocked), so the only cheap place to
    wait is off-map before departure, or while already STOPPED.
  * Serving an intermediate stop requires a STOPPED state there (-250) while skipping costs -50,
    so the agent navigates straight to its final target (env distance map).
  * Agents only need a decision when off-map ready to depart, already stopped, on a switch with
    several exits, or one cell before such a switch. Everywhere else the observation says
    "no decision" and the policy just keeps moving. This keeps cost ~O(#deciding agents * horizon)
    instead of O(N^2) and makes 500+ agents feasible on 4 CPUs.

Ready-to-depart agents scan further ahead (HORIZON_READY) because a departure commits the train to a
whole route; with macro WAIT actions (see model.HoldTracker) they decide only every few steps, so this stays cheap.

Output per agent (float32, length OBS_TOTAL):
  [0:OBS_DIM]                         features (self + 3 branches)
  [OBS_DIM:OBS_DIM+5]                 action mask over [WAIT_SHORT, WAIT_LONG, LEFT, FORWARD, RIGHT]
  [OBS_DIM+5]                         default env action used when there is no decision
  [OBS_DIM+6]                         elapsed env steps (lets the policy track hold timers and detect resets)
"""
import numpy as np

from flatland.core.env_observation_builder import ObservationBuilder
from flatland.core.grid.grid4_utils import get_new_position
from flatland.envs.step_utils.states import TrainState

HORIZON = 48          # scan length for agents on the map
HORIZON_READY = 120   # scan length for agents about to depart
DIST_NORM = float(HORIZON_READY)  # distances are normalised by a fixed constant, independent of the scan length
SELF_DIM = 18
BRANCH_DIM = 16
N_BRANCH = 3
OBS_DIM = SELF_DIM + N_BRANCH * BRANCH_DIM  # 66
N_WAIT = 2            # WAIT_SHORT, WAIT_LONG
N_POLICY_ACTIONS = N_WAIT + N_BRANCH  # WAIT_SHORT, WAIT_LONG, LEFT, FORWARD, RIGHT
DEFAULT_IDX = OBS_DIM + N_POLICY_ACTIONS
TIME_IDX = DEFAULT_IDX + 1
OBS_TOTAL = TIME_IDX + 1

ON_MAP = (TrainState.MOVING, TrainState.STOPPED, TrainState.MALFUNCTION)


class DecisionObsBuilder(ObservationBuilder):
    def __init__(self, horizon: int = HORIZON, horizon_ready: int = HORIZON_READY):
        super().__init__()
        self.horizon = horizon
        self.horizon_ready = horizon_ready
        self._trans = {}
        self._stopped_since = {}

    # ------------------------------------------------------------------ setup
    def reset(self):
        self._trans = {}
        self._stopped_since = {}

    def _exits(self, pos, d):
        key = (pos[0], pos[1], d)
        v = self._trans.get(key)
        if v is None:
            t = self.env.rail.get_transitions((pos, d))
            v = tuple(nd for nd in range(4) if t[nd])
            self._trans[key] = v
        return v

    def _is_choice(self, pos, d):
        return len(self._exits(pos, d)) > 1

    # -------------------------------------------------------------- per step
    def get_many(self, handles=None):
        env = self.env
        if handles is None:
            handles = env.get_agent_handles()
        self._t = env._elapsed_steps
        self._T = max(1, env._max_episode_steps)
        self._dm = env.distance_map.get()
        occ = {}
        ready_at = {}
        n_on = n_done = 0
        for a in env.agents:
            st = a.state
            if st in ON_MAP and a.position is not None:
                occ[a.position] = a.handle
                n_on += 1
            elif st == TrainState.READY_TO_DEPART or st == TrainState.MALFUNCTION_OFF_MAP:
                ready_at.setdefault(a.initial_position, []).append(a.handle)
            elif st == TrainState.DONE:
                n_done += 1
            # time since the agent last moved (helps breaking waits)
            if st == TrainState.MOVING:
                self._stopped_since[a.handle] = self._t
            else:
                self._stopped_since.setdefault(a.handle, self._t)
        self._occ = occ
        self._ready_at = ready_at
        n = max(1, len(env.agents))
        self._frac_on = n_on / n
        self._frac_done = n_done / n
        return {h: self.get(h) for h in handles}

    # ------------------------------------------------------------ branch scan
    def _trace(self, h, pos, d, prev, H):
        """Follow the track from (pos, d) along the agent's shortest path for H cells.
        `prev` is the cell the train comes from (used to tell opposing trains from crossing ones)."""
        agents = self.env.agents
        dmh = self._dm[h]
        f = np.zeros(BRANCH_DIM, dtype=np.float32)
        first_onc = first_same = first_any = spawn_first = -1
        n_onc = seg_onc = n_switch = n_spawn = n_cross = 0
        same_stopped = same_malf = onc_stopped = 0.0
        seg_len = -1
        k = 0
        p, dd, q = pos, d, prev  # k=0 is the first cell the train would occupy on this branch
        while k < H:
            o = self._occ.get(p)
            if o is not None and o != h:
                oa = agents[o]
                if first_any < 0:
                    first_any = k
                if oa.direction == dd:
                    if first_same < 0:
                        first_same = k
                        if oa.state == TrainState.MALFUNCTION:
                            same_malf = min(1.0, oa.malfunction_handler.malfunction_down_counter / 50.0)
                            same_stopped = 1.0
                        elif oa.state == TrainState.STOPPED:
                            same_stopped = 1.0
                elif q is not None and any(get_new_position(p, e) == q for e in self._exits(p, oa.direction)):
                    # heading into the cell we come from -> opposing train on our track
                    n_onc += 1
                    if first_onc < 0:
                        first_onc = k
                        onc_stopped = float(oa.state != TrainState.MOVING)
                    if seg_len < 0:
                        seg_onc += 1
                else:
                    n_cross += 1  # crossing (diamond) or merging traffic, not a head-on conflict
            sp = self._ready_at.get(p)
            if sp is not None:
                for s in sp:
                    if s != h:
                        n_spawn += 1
                        if spawn_first < 0:
                            spawn_first = k
            exits = self._exits(p, dd)
            # a segment ends where either direction offers a choice (possible passing place)
            if seg_len < 0 and k > 0 and (len(exits) > 1 or len(self._exits(p, (dd + 2) % 4)) > 1):
                seg_len = k
            if not exits:
                break
            if len(exits) == 1:
                nd = exits[0]
            else:
                n_switch += 1
                best, nd = np.inf, exits[0]
                for e in exits:
                    r = get_new_position(p, e)
                    v = dmh[r[0], r[1], e]
                    if v < best:
                        best, nd = v, e
            q = p
            p = get_new_position(p, nd)
            dd = nd
            k += 1
        if seg_len < 0:
            seg_len = k
        prox = lambda x: 0.0 if x < 0 else 1.0 - x / DIST_NORM
        f[0] = 1.0
        f[3] = prox(first_onc)
        f[4] = min(1.0, n_onc / 5.0)
        f[5] = min(1.0, seg_onc / 3.0)
        f[6] = seg_len / DIST_NORM
        f[7] = prox(first_same)
        f[8] = same_stopped
        f[9] = same_malf
        f[10] = min(1.0, n_switch / 5.0)
        f[11] = min(1.0, n_spawn / 3.0) if spawn_first >= 0 else 0.0
        f[12] = (first_any if first_any >= 0 else k) / DIST_NORM
        f[13] = onc_stopped
        f[14] = min(1.0, n_cross / 3.0)
        f[15] = k / DIST_NORM  # how far this scan actually looked
        return f

    def _count_behind(self, h, pos, d, max_k=10):
        agents = self.env.agents
        cnt = 0
        p, back = pos, (d + 2) % 4
        for _ in range(max_k):
            ex = self._exits(p, back)
            if len(ex) != 1:
                break
            back = ex[0]
            p = get_new_position(p, back)
            o = self._occ.get(p)
            if o is not None and agents[o].direction == (back + 2) % 4:
                cnt += 1
        return cnt

    # ------------------------------------------------------------------ main
    def get(self, handle: int = 0):
        out = np.zeros(OBS_TOTAL, dtype=np.float32)
        a = self.env.agents[handle]
        st = a.state
        default = 0
        decision = False
        if st == TrainState.READY_TO_DEPART:
            pos, d = a.initial_position, a.initial_direction
            decision = True
        elif st == TrainState.STOPPED:
            pos, d = a.position, a.direction
            decision = True
        elif st == TrainState.MOVING:
            pos, d = a.position, a.direction
            default = 2
            if self._is_choice(pos, d):
                decision = True
            else:
                ex = self._exits(pos, d)
                if len(ex) == 1:
                    nxt = get_new_position(pos, ex[0])
                    decision = self._is_choice(nxt, ex[0])
        elif st == TrainState.MALFUNCTION:
            default = 2
        out[DEFAULT_IDX] = default
        out[TIME_IDX] = self._t
        if not decision:
            return out

        t, T = self._t, self._T
        dmh = self._dm[handle]
        dist_now = dmh[pos[0], pos[1], d]
        if not np.isfinite(dist_now):
            dist_now = 300.0
        la = a.latest_arrival if a.latest_arrival is not None else T

        s = out[:SELF_DIM]
        s[0] = 1.0
        s[1] = st == TrainState.READY_TO_DEPART
        s[2] = st == TrainState.MOVING
        s[3] = st == TrainState.STOPPED
        s[4] = self._is_choice(pos, d)
        ex = self._exits(pos, d)
        s[5] = len(ex) == 1 and self._is_choice(get_new_position(pos, ex[0]), ex[0])
        s[6] = min(1.0, dist_now / 300.0)
        s[7] = np.clip((la - t - dist_now) / 100.0, -3.0, 3.0)
        s[8] = t / T
        s[9] = np.clip((T - t - dist_now) / 300.0, -1.0, 1.0)
        s[10] = 0.0 if st == TrainState.READY_TO_DEPART else min(1.0, self._count_behind(handle, pos, d) / 3.0)
        s[11] = min(1.0, (len(self._ready_at.get(pos, [])) - 1) / 5.0) if st == TrainState.READY_TO_DEPART else 0.0
        s[12] = self._frac_on
        s[13] = self._frac_done
        logT = np.log1p(T)
        s[14] = np.log1p(t - self._stopped_since.get(handle, t)) / logT
        s[15] = np.log1p(max(0, t - a.earliest_departure)) / logT
        s[16] = float(t + dist_now + 1 <= T)  # can still reach the target before the episode ends
        # what never departing would cost: cancellation = 5 x shortest travel time (normalised like the score)
        ip, idr = a.initial_position, a.initial_direction
        sp = dmh[ip[0], ip[1], idr]
        s[17] = min(1.0, 5.0 * (sp if np.isfinite(sp) else 300.0) / T)

        mask = out[OBS_DIM:OBS_DIM + N_POLICY_ACTIONS]
        mask[:N_WAIT] = 1.0  # WAIT_SHORT, WAIT_LONG
        branches = {}
        if st == TrainState.READY_TO_DEPART:
            branches[1] = (pos, d, None)  # entering the initial cell
        else:
            rel = {(d - 1) % 4: 0, d: 1, (d + 1) % 4: 2}
            if len(ex) == 1 and ex[0] == (d + 2) % 4:  # dead-end turnaround via MOVE_FORWARD
                branches[1] = (get_new_position(pos, ex[0]), ex[0], pos)
            else:
                for nd in ex:
                    if nd in rel:
                        branches[rel[nd]] = (get_new_position(pos, nd), nd, pos)
        dists = {}
        for b, (bp, bd, _) in branches.items():
            v = dmh[bp[0], bp[1], bd]
            dists[b] = v if np.isfinite(v) else np.inf
        finite = [v for v in dists.values() if np.isfinite(v)]
        dmin = min(finite) if finite else 0.0
        H = self.horizon_ready if st == TrainState.READY_TO_DEPART else self.horizon
        for b, (bp, bd, prev) in branches.items():
            if prev is None:  # off-map: the "previous" cell is the one behind the start cell
                prev = get_new_position(bp, (bd + 2) % 4)
            f = self._trace(handle, bp, bd, prev, H)
            v = dists[b]
            f[1] = min(1.0, (v - dmin) / 10.0) if np.isfinite(v) else 1.0
            f[2] = 1.0 if np.isfinite(v) else 0.0
            out[SELF_DIM + b * BRANCH_DIM: SELF_DIM + (b + 1) * BRANCH_DIM] = f
            mask[N_WAIT + b] = 1.0
        return out


MyObservationBuilder = DecisionObsBuilder
