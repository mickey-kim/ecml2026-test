"""Decision-point observation builder for ECML2026 Flatland (RL track), flatland-rl 4.3.

Design (driven by the ECML2026 reward as implemented in flatland-rl 4.3, verified empirically):
  * A *voluntary* STOP (STOP_MOVING while movement is allowed) is free. Only env-forced stops
    (blocked by another train / invalid action) cost -250. So stopping before a conflict is cheap,
    being blocked is expensive.
  * Serving an intermediate stop needs a STOPPED state at one of its (position, direction) alternatives;
    with free voluntary stops this costs only time, skipping costs -50. Timetables are built for the
    route *via* the stops (~2x the direct distance), so trains route to the next unserved stop, then on.
  * Agents only need a decision when off-map ready to depart, stopped, on/one cell before a switch,
    at their next stop, or when the cell ahead is occupied. Everywhere else the observation says
    "no decision" and the policy keeps moving. Cost ~O(#deciding agents * horizon), 500+ agents OK on 4 CPUs.

Deadlocks: trains cannot reverse, so a set of trains whose every exit is blocked by trains of the same set
can never move again (head-on pairs on single track and everything queued behind them). The builder finds
this set each step (greatest fixpoint, broken-down trains excluded as they recover) and the "root" cycle
each stuck train waits on. Stuck trains get no decisions; the training potential charges their loss
immediately and blames part of the trapped followers' loss on the trains forming the root cycle.

Per-agent stop progress (next stop index, served/skipped) is tracked here from the observed states,
and route distances come from reinforcement_learning.ppo.routing.RailRouter (BFS maps cached per stop).

Ready-to-depart agents scan further ahead (HORIZON_READY); with macro WAIT actions (model.HoldTracker) they
decide only every few steps.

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

from reinforcement_learning.ppo.routing import RailRouter, waypoint_configs

HORIZON = 48          # scan length for agents on the map
HORIZON_READY = 120   # scan length for agents about to depart
DIST_NORM = float(HORIZON_READY)  # distances are normalised by a fixed constant, independent of the scan length
SELF_DIM = 30
BRANCH_DIM = 24
N_BRANCH = 3
OBS_DIM = SELF_DIM + N_BRANCH * BRANCH_DIM  # 102
N_WAIT = 2            # WAIT_SHORT, WAIT_LONG
N_POLICY_ACTIONS = N_WAIT + N_BRANCH  # WAIT_SHORT, WAIT_LONG, LEFT, FORWARD, RIGHT
DEFAULT_IDX = OBS_DIM + N_POLICY_ACTIONS
TIME_IDX = DEFAULT_IDX + 1
OBS_TOTAL = TIME_IDX + 1

ON_MAP = (TrainState.MOVING, TrainState.STOPPED, TrainState.MALFUNCTION)
STOP_PENALTY = 50.0  # intermediate stop not served


# flatland 4.3 replaced agent.position/direction and initial_position/direction by (position, direction)
# "configurations"; these helpers work with both 4.2 and 4.3.
def agent_initial(a):
    c = getattr(a, "initial_configuration", None)
    return (c[0], c[1]) if c is not None else (a.initial_position, a.initial_direction)


def agent_current(a):
    if hasattr(a, "current_configuration"):
        c = a.current_configuration
        return (c[0], c[1]) if c is not None else (None, None)
    return a.position, a.direction


class DecisionObsBuilder(ObservationBuilder):
    def __init__(self, horizon: int = HORIZON, horizon_ready: int = HORIZON_READY):
        super().__init__()
        self.horizon = horizon
        self.horizon_ready = horizon_ready
        self._trans = {}
        self._stopped_since = {}
        self._router = None
        self._plan = None
        self._last_t = -1
        self._level_free = set()

    # ------------------------------------------------------------------ setup
    def reset(self, env=None):
        # flatland >= 4.3 passes the env here (set_env was removed); 4.2 calls set_env() then reset()
        if env is not None:
            self.env = env
        self._trans = {}
        self._stopped_since = {}
        self._router = None  # rebuilt lazily: the rail may have been regenerated
        self._plan = None
        self._last_t = -1

    def _init_plan(self):
        """Per agent: stop legs (alternatives), their time windows, leg lengths, progress counters."""
        env = self.env
        if self._router is None:
            self._router = RailRouter(env.rail, env.height, env.width)
        R = self._router
        n = len(env.agents)
        self._legs, self._eds, self._las, self._tail = [], [], [], []
        for a in env.agents:
            legs = [waypoint_configs(w) for w in a.waypoints[1:]]
            eds = list(a.waypoints_earliest_departure[1:])
            las = list(a.waypoints_latest_arrival[1:])
            # tail[i] = route length from stop i to the target via the later stops
            tail = [0.0] * len(legs)
            for i in range(len(legs) - 2, -1, -1):
                m = R.dist_map(legs[i + 1])
                v = min(m[p[0], p[1], d] if d is not None else m[p[0], p[1]].min() for p, d in legs[i])
                tail[i] = (v if np.isfinite(v) else 300.0) + tail[i + 1]
            self._legs.append(legs)
            self._eds.append(eds)
            self._las.append(las)
            self._tail.append(tail)
        self._leg = [0] * n            # index of the current goal in legs (last = target)
        self._skipped = [0] * n
        self._at_goal_prev = [False] * n
        self._served_ed = [None] * n   # earliest departure of the stop the train is standing at
        self._served_cfg = [None] * n
        self._stuck = {}
        self._plan = True

    def _goal_map(self, h):
        return self._router.dist_map(self._legs[h][self._leg[h]])

    def _in_goal(self, h, pos, d):
        for p, gd in self._legs[h][self._leg[h]]:
            if p == pos and (gd is None or gd == d):
                return True
        return False

    def _update_progress(self, a, pos, d):
        """Advance the stop pointer: served = STOPPED at the stop, skipped = left it without stopping
        or it became unreachable."""
        h = a.handle
        last = len(self._legs[h]) - 1
        if self._served_cfg[h] is not None and (pos, d) != self._served_cfg[h]:
            self._served_cfg[h] = None
            self._served_ed[h] = None
        while self._leg[h] < last:
            k = self._leg[h]
            at = pos is not None and self._in_goal(h, pos, d)
            if at and a.state == TrainState.STOPPED:
                self._served_ed[h] = self._eds[h][k]
                self._served_cfg[h] = (pos, d)
                self._leg[h] += 1
                self._at_goal_prev[h] = False
                continue
            if self._at_goal_prev[h] and not at:
                self._skipped[h] += 1
                self._leg[h] += 1
                self._at_goal_prev[h] = False
                continue
            self._at_goal_prev[h] = at
            if pos is not None and not at and not np.isfinite(self._goal_map(h)[pos[0], pos[1], d]):
                self._skipped[h] += 1
                self._leg[h] += 1
                continue
            break

    def route_info(self, h):
        """(remaining route length via the remaining stops, #remaining intermediate stops, #skipped).
        Used by the observation and by the training potential."""
        a = self.env.agents[h]
        if a.state == TrainState.DONE:
            return 0.0, 0, self._skipped[h]
        pos, d = self._cur[h], self._dirs[h]
        off = pos is None or a.state not in ON_MAP
        if off:
            pos, d = self._init[h]
        v = self._goal_map(h)[pos[0], pos[1], d]
        k = self._leg[h]
        route = (v if np.isfinite(v) else 300.0) + self._tail[h][k] + (1.0 if off else 0.0)
        return route, len(self._legs[h]) - 1 - k, self._skipped[h]

    def _res(self, pos, d):
        """flatland resource of a train at (pos, d): trains crossing at right angles on a level-free
        crossing (bridge) do not conflict."""
        return (pos, d % 2) if pos in self._level_free else pos

    def _occ_at(self, pos, d):
        return self._occ.get(self._res(pos, d))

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
        if self._plan is None or self._t < self._last_t:
            self._init_plan()
            rm = getattr(env, "resource_map", None)
            self._level_free = set(getattr(rm, "level_free_positions", ()) or ())
        self._last_t = self._t
        occ = {}
        ready_at = {}
        n_on = n_done = 0
        self._cur = cur = [None] * len(env.agents)
        self._dirs = dirs = [None] * len(env.agents)
        self._init = init = [agent_initial(a) for a in env.agents]
        for a in env.agents:
            st = a.state
            pos, d = agent_current(a)
            cur[a.handle] = pos
            dirs[a.handle] = d
            if st in ON_MAP and pos is not None:
                occ[self._res(pos, d)] = a.handle
                n_on += 1
                self._update_progress(a, pos, d)
            elif st == TrainState.READY_TO_DEPART or st == TrainState.MALFUNCTION_OFF_MAP:
                ready_at.setdefault(init[a.handle][0], []).append(a.handle)
            elif st == TrainState.DONE:
                n_done += 1
            # time since the agent last moved (helps breaking waits)
            if st == TrainState.MOVING:
                self._stopped_since[a.handle] = self._t
            else:
                self._stopped_since.setdefault(a.handle, self._t)
        self._occ = occ  # keyed by flatland resource: the cell, or (cell, axis) on level-free crossings
        self._ready_at = ready_at
        n = max(1, len(env.agents))
        self._frac_on = n_on / n
        self._frac_done = n_done / n
        self._detect_deadlocks()
        n_stopped = sum(1 for h in occ.values() if env.agents[h].state == TrainState.STOPPED)
        self._frac_doomed = len(self._doomed) / n
        self._frac_stopped = n_stopped / max(1, n_on)
        self._frac_ready = sum(len(v) for v in ready_at.values()) / n
        return {h: self.get(h) for h in handles}

    # ------------------------------------------------------------ branch scan
    def _trace(self, h, pos, d, prev, H):
        """Follow the track from (pos, d) along the agent's shortest path for H cells.
        `prev` is the cell the train comes from (used to tell opposing trains from crossing ones)."""
        agents = self.env.agents
        leg = self._leg[h]
        legs = self._legs[h]
        gm = self._router.dist_map(legs[leg])
        f = np.zeros(BRANCH_DIM, dtype=np.float32)
        goal_k = -1
        first_switch = -1
        onc_h = -1
        first_doomed = -1
        n_doomed = 0
        first_onc = first_same = first_any = spawn_first = -1
        n_onc = seg_onc = n_switch = n_spawn = n_cross = 0
        same_stopped = same_malf = onc_stopped = 0.0
        seg_len = -1
        k = 0
        p, dd, q = pos, d, prev  # k=0 is the first cell the train would occupy on this branch
        while k < H:
            if gm[p[0], p[1], dd] == 0 and leg < len(legs) - 1:
                if goal_k < 0:
                    goal_k = k
                leg += 1  # next stop reached on this path, continue towards the following one
                gm = self._router.dist_map(legs[leg])
            o = self._occ_at(p, dd)
            if o is not None and o != h:
                oa = agents[o]
                od = self._dirs[o]
                if first_any < 0:
                    first_any = k
                if o in self._doomed:
                    n_doomed += 1
                    if first_doomed < 0:
                        first_doomed = k
                if od == dd:
                    if first_same < 0:
                        first_same = k
                        if oa.state == TrainState.MALFUNCTION:
                            same_malf = min(1.0, oa.malfunction_handler.malfunction_down_counter / 50.0)
                            same_stopped = 1.0
                        elif oa.state == TrainState.STOPPED:
                            same_stopped = 1.0
                elif q is not None and any(get_new_position(p, e) == q for e in self._exits(p, od)):
                    # heading into the cell we come from -> opposing train on our track
                    n_onc += 1
                    if first_onc < 0:
                        first_onc = k
                        onc_h = o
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
                if first_switch < 0:
                    first_switch = k
                best, nd = np.inf, exits[0]
                for e in exits:
                    r = get_new_position(p, e)
                    v = gm[r[0], r[1], e]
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
        f[17] = prox(goal_k)  # next stop lies on this branch, this close
        f[18] = prox(first_doomed)  # path runs into a deadlock (trains that will never move again)
        f[19] = min(1.0, n_doomed / 5.0)
        # ---- standoff with the first oncoming train: who should give way?
        if onc_h >= 0:
            oa = agents[onc_h]
            o_route, _, _ = self.route_info(onc_h)
            o_la = oa.latest_arrival if oa.latest_arrival is not None else self._T
            o_slack = o_la - self._t - o_route
            f[20] = np.clip((self._my_slack - o_slack) / 100.0, -3.0, 3.0)  # > 0: I have more time, I should yield
            f[21] = 1.0 if h < onc_h else -1.0  # fixed tie-break between two otherwise symmetric trains
            if oa.state == TrainState.STOPPED:
                f[23] = np.log1p(self._t - self._stopped_since.get(onc_h, self._t)) / np.log1p(self._T)  # it waits too
        f[22] = prox(first_switch)  # nearest place where I could take another branch
        return f

    def _ahead_blocking(self, h, nxt, heading):
        o = self._occ_at(nxt, heading)
        if o is None or o == h:
            return False
        return self.env.agents[o].state != TrainState.MOVING or self._dirs[o] != heading

    def _detect_deadlocks(self):
        """_doomed: trains that can never move again. _root[h]: id of the cycle a doomed train waits on,
        _cycles[id]: its members, _followers[id]: doomed trains that are not cycle members."""
        agents = self.env.agents
        occ = self._occ
        cand = {}
        for h in occ.values():
            pos = self._cur[h]
            if agents[h].state == TrainState.MALFUNCTION:
                continue  # temporary: whatever waits on it is not stuck for good
            ex = self._exits(pos, self._dirs[h])
            if not ex:
                continue
            blockers = []
            for e in ex:
                o = self._occ_at(get_new_position(pos, e), e)
                if o is None or o == h:
                    blockers = None
                    break
                blockers.append(o)
            if blockers:
                cand[h] = blockers
        # distant deadlocks: trains facing each other on a stretch of track without any switch (in either
        # direction) between them can never pass each other, however far apart they are; trains behind them on
        # such a stretch are stuck too. These are fixed seeds of the fixpoint below.
        seeds = {}
        walks = {}
        for h in occ.values():
            w = self._pure_walk(h)
            if w is not None:
                walks[h] = w
                o, kind = w
                if kind == "opposing":
                    seeds[h] = [o]
                    seeds[o] = [h]
        changed = True
        while changed:
            changed = False
            for h, (o, kind) in walks.items():
                if kind == "same" and h not in seeds and o in seeds:
                    seeds[h] = [o]
                    changed = True
        # deadlocks are permanent (no reversing; a later breakdown of a stuck train frees nothing):
        # once stuck, a train stays stuck for the rest of the episode
        for h, bl in self._stuck.items():
            seeds.setdefault(h, bl)
        for h, bl in seeds.items():
            cand[h] = bl
        changed = True
        while changed:  # greatest fixpoint: keep trains blocked only by trains that are themselves stuck
            changed = False
            for h in list(cand):
                if h not in seeds and any(b not in cand for b in cand[h]):
                    del cand[h]
                    changed = True
        self._doomed = cand
        self._stuck.update(cand)
        self._root, self._cycles, self._followers = {}, {}, {}
        cyc_of = {}
        for h in cand:
            if h in self._root:
                continue
            path, seen, x = [], {}, h
            while x not in seen and x not in self._root:
                seen[x] = len(path)
                path.append(x)
                x = cand[x][0]
            if x in self._root:
                cid = self._root[x]  # reached an already resolved train
            else:
                cid = len(self._cycles)
                members = path[seen[x]:]
                self._cycles[cid] = members
                self._followers[cid] = []
                for m in members:
                    cyc_of[m] = cid
            for y in path:
                if y not in cyc_of:
                    self._root[y] = cid
                    self._followers[cid].append(y)
                else:
                    self._root[y] = cyc_of[y]

    def _pure_walk(self, h, max_k=60):
        """Walk ahead of train h while there is no way to pass (no choice for us, none for a train coming the
        other way, no dead-end turnaround). Returns (first train met, "opposing"|"same") or None."""
        p, d = self._cur[h], self._dirs[h]
        if p is None:
            return None
        cells = []
        for _ in range(max_k):
            ex = self._exits(p, d)
            if len(ex) != 1 or ex[0] == (d + 2) % 4:
                return None
            nd = ex[0]
            # a train coming the other way through p (entering heading (nd+2)%4) must not be able to divert
            if len(self._exits(p, (nd + 2) % 4)) != 1:
                return None
            q = get_new_position(p, nd)
            cells.append(p)
            o = self._occ_at(q, nd)
            if o is not None and o != h:
                od = self._dirs[o]
                oex = self._exits(q, od)
                if len(oex) == 1 and get_new_position(q, oex[0]) == p:
                    # a train whose final target lies in between could still arrive and leave the track
                    span = set(cells)
                    span.add(q)
                    for x in (h, o):
                        if any(tp in span for tp, _ in self._legs[x][-1]):
                            return None
                    return o, "opposing"
                if od == nd:
                    if any(tp in cells or tp == q for tp, _ in self._legs[h][-1]):
                        return None  # it reaches its own target before the train ahead
                    return o, "same"
                return None
            p, d = q, nd
        return None

    def blame_followers(self, h):
        """Doomed followers whose deadlock train h is (one of) the root cause(s) of, and the share of blame."""
        cid = self._root.get(h)
        if cid is None or h not in self._cycles[cid]:
            return [], 0.0
        return self._followers[cid], 1.0 / len(self._cycles[cid])

    def _at_stop(self, h, pos, d):
        return self._leg[h] < len(self._legs[h]) - 1 and pos is not None and self._in_goal(h, pos, d)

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
            o = self._occ_at(p, back)
            if o is not None and self._dirs[o] == (back + 2) % 4:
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
            pos, d = self._init[handle]
            decision = True
        elif st == TrainState.STOPPED:
            pos, d = self._cur[handle], self._dirs[handle]
            decision = True
        elif st == TrainState.MOVING:
            pos, d = self._cur[handle], self._dirs[handle]
            default = 2
            if self._is_choice(pos, d) or self._at_stop(handle, pos, d):
                decision = True
            else:
                ex = self._exits(pos, d)
                if len(ex) == 1:
                    nxt = get_new_position(pos, ex[0])
                    # before a switch, or the cell ahead holds a train that will not clear it this step
                    # (stopped / broken down / oncoming): a voluntary stop is free, being blocked costs -250.
                    decision = self._is_choice(nxt, ex[0]) or self._ahead_blocking(handle, nxt, ex[0])
        elif st == TrainState.MALFUNCTION:
            default = 2
        out[DEFAULT_IDX] = default
        out[TIME_IDX] = self._t
        if handle in self._doomed:
            decision = False  # stuck for good: nothing left to decide
        if not decision:
            return out

        t, T = self._t, self._T
        dmh = self._dm[handle]
        route, n_rem, n_skip = self.route_info(handle)
        k = self._leg[handle]
        last = len(self._legs[handle]) - 1
        d_goal = self._goal_map(handle)[pos[0], pos[1], d]
        if not np.isfinite(d_goal):
            d_goal = 300.0
        la = a.latest_arrival if a.latest_arrival is not None else T
        self._my_slack = la - t - route
        at_stop = self._at_stop(handle, pos, d)
        ex = self._exits(pos, d)

        s = out[:SELF_DIM]
        s[0] = 1.0
        s[1] = st == TrainState.READY_TO_DEPART
        s[2] = st == TrainState.MOVING
        s[3] = st == TrainState.STOPPED
        s[4] = self._is_choice(pos, d)
        s[5] = len(ex) == 1 and self._is_choice(get_new_position(pos, ex[0]), ex[0])
        s[6] = min(1.0, route / 300.0)
        s[7] = np.clip((la - t - route) / 100.0, -3.0, 3.0)   # slack at the target via the remaining stops
        s[8] = t / T
        s[9] = np.clip((T - t - route) / 300.0, -1.0, 1.0)
        s[10] = 0.0 if st == TrainState.READY_TO_DEPART else min(1.0, self._count_behind(handle, pos, d) / 3.0)
        s[11] = min(1.0, (len(self._ready_at.get(pos, [])) - 1) / 5.0) if st == TrainState.READY_TO_DEPART else 0.0
        s[12] = self._frac_on
        s[13] = self._frac_done
        logT = np.log1p(T)
        s[14] = np.log1p(t - self._stopped_since.get(handle, t)) / logT
        s[15] = np.log1p(max(0, t - a.earliest_departure)) / logT
        s[16] = float(t + route <= T)  # can still reach the target (via the stops) before the episode ends
        # what never departing would cost: cancellation = 5 x shortest travel time + unserved stops
        ip, idr = self._init[handle]
        sp = dmh[ip[0], ip[1], idr]
        s[17] = min(1.0, (5.0 * (sp if np.isfinite(sp) else 300.0) + STOP_PENALTY * last) / T)
        # ---- stops
        s[18] = at_stop  # at the next stop, not yet served: stopping here serves it
        ed_here = self._eds[handle][k] if at_stop else self._served_ed[handle]
        s[19] = np.clip((ed_here - t) / 50.0, -1.0, 3.0) if ed_here is not None else 0.0  # wait until departure
        s[20] = min(1.0, n_rem / 4.0)
        if k < last:
            la_k = self._las[handle][k]
            s[21] = np.clip(((la_k if la_k is not None else la) - t - d_goal) / 100.0, -3.0, 3.0)
        else:
            s[21] = s[7]
        s[24] = min(1.0, n_skip / 4.0)
        s[25] = min(1.0, d_goal / 200.0)
        # global congestion state (lets the shared critic anticipate network-wide outcomes)
        s[26] = self._frac_doomed
        s[27] = self._frac_stopped
        s[28] = self._frac_ready
        s[29] = float(len(ex) > 1 or s[5] > 0)  # this decision commits the train to a branch / segment
        # ---- cell ahead (single exit): occupied, and by a train that is not moving / coming towards us
        if st != TrainState.READY_TO_DEPART and len(ex) == 1:
            nxt = get_new_position(pos, ex[0])
            o = self._occ_at(nxt, ex[0])
            if o is not None and o != handle:
                s[22] = 1.0
                s[23] = float(self._ahead_blocking(handle, nxt, ex[0]))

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
        gm = self._goal_map(handle)
        dists, tdists = {}, {}
        for b, (bp, bd, _) in branches.items():
            v = gm[bp[0], bp[1], bd]
            dists[b] = v if np.isfinite(v) else np.inf
            v = dmh[bp[0], bp[1], bd]
            tdists[b] = v if np.isfinite(v) else np.inf
        finite = [v for v in dists.values() if np.isfinite(v)]
        dmin = min(finite) if finite else 0.0
        tfin = [v for v in tdists.values() if np.isfinite(v)]
        tmin = min(tfin) if tfin else 0.0
        # entering a branch / single-track segment: look as far ahead as a departing train does
        H = self.horizon_ready if (st == TrainState.READY_TO_DEPART or s[4] > 0 or s[5] > 0) else self.horizon
        for b, (bp, bd, prev) in branches.items():
            if prev is None:  # off-map: the "previous" cell is the one behind the start cell
                prev = get_new_position(bp, (bd + 2) % 4)
            f = self._trace(handle, bp, bd, prev, H)
            v = dists[b]
            f[1] = min(1.0, (v - dmin) / 10.0) if np.isfinite(v) else 1.0
            f[2] = 1.0 if np.isfinite(v) else 0.0
            tv = tdists[b]
            f[16] = min(1.0, (tv - tmin) / 10.0) if np.isfinite(tv) else 1.0  # detour w.r.t. the final target
            out[SELF_DIM + b * BRANCH_DIM: SELF_DIM + (b + 1) * BRANCH_DIM] = f
            mask[N_WAIT + b] = 1.0
        return out


MyObservationBuilder = DecisionObsBuilder
