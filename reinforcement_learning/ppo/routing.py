"""Distance maps to arbitrary target configurations (position, direction) on a Flatland rail grid.

env.distance_map only gives distances to each agent's final target. To serve intermediate stops we need
distances to the stop cells too. Stations are shared by many trains, so maps are cached per set of target
configurations (a few dozen per env, each a BFS over the rail cells only).

State convention (same as flatland's distance map): (row, col, d) = train at (row, col) heading d, i.e. it
entered the cell moving in direction d. A train in state (p, d) is "at" configuration (p, d).
"""
from collections import deque

import numpy as np

from flatland.core.grid.grid4_utils import get_new_position


class RailRouter:
    def __init__(self, rail, height, width):
        self.H, self.W = height, width
        self.exits = {}   # (r, c, d) -> tuple of exit directions
        self.preds = {}   # (r, c, d) -> list of predecessor states
        for r in range(height):
            for c in range(width):
                if rail.grid[r, c] == 0:
                    continue
                for d in range(4):
                    t = rail.get_transitions(((r, c), d))
                    ex = tuple(nd for nd in range(4) if t[nd])
                    if not ex:
                        continue
                    self.exits[(r, c, d)] = ex
                    for nd in ex:
                        q = get_new_position((r, c), nd)
                        if 0 <= q[0] < height and 0 <= q[1] < width:
                            self.preds.setdefault((q[0], q[1], nd), []).append((r, c, d))
        self._cache = {}

    def dist_map(self, targets):
        """targets: iterable of ((row, col), direction) (direction None = any). Returns float32 (H, W, 4),
        steps until the train is at one of the targets (0 when it already is), inf if unreachable."""
        key = frozenset((tuple(p), d) for p, d in targets)
        m = self._cache.get(key)
        if m is not None:
            return m
        m = np.full((self.H, self.W, 4), np.inf, dtype=np.float32)
        dq = deque()
        for (p, d) in key:
            for dd in (range(4) if d is None else (d,)):
                if np.isinf(m[p[0], p[1], dd]):
                    m[p[0], p[1], dd] = 0.0
                    dq.append((p[0], p[1], dd))
        while dq:
            s = dq.popleft()
            nd = m[s] + 1.0
            for pr in self.preds.get(s, ()):
                if nd < m[pr]:
                    m[pr] = nd
                    dq.append(pr)
        self._cache[key] = m
        return m


def waypoint_configs(wps):
    """List[Waypoint] (alternatives of one stop) -> list of ((row, col), direction)."""
    out = []
    for w in wps:
        if hasattr(w, "position"):
            out.append((tuple(w.position), w.direction))
        else:
            out.append((tuple(w[0]), w[1]))
    return out
