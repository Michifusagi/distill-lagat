import numpy as np


def heuristic_order(positions, moves, distances, scores=None):
    """Rank by BFS distance, optional descending policy score, then random ties."""
    targets = np.asarray(positions)[:, None, :] + np.asarray(moves)
    rows, cols = targets[..., 0], targets[..., 1]
    _, height, width = distances.shape
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    costs = np.full(rows.shape, np.inf)
    agents, actions = np.nonzero(valid)
    costs[agents, actions] = distances[agents, rows[valid], cols[valid]]
    noise = np.random.random(costs.shape)
    keys = (noise, costs) if scores is None else (noise, -scores, costs)
    return np.lexsort(keys, axis=-1)


class CSPIBT:
    def __init__(self, grid, moves):
        self.grid = grid
        self.moves = moves

        # cache
        self.NIL = -1  # meaning \bot
        self.NIL_COORD = self.grid.shape  # meaning \bot
        self.occupied_now = np.full(grid.shape, self.NIL, dtype=int)
        self.occupied_nxt = np.full(grid.shape, self.NIL, dtype=int)

    def funcPIBT(self, Q_from, Q_to, i, actions, action_order, prefixes=None):
        for action in action_order[i]:
            dx, dy = self.moves[action]
            v = (Q_from[i][0] + dx, Q_from[i][1] + dy)
            # avoid out of bounds or wall
            if not (
                0 <= v[0] < self.grid.shape[0] 
                and 0 <= v[1] < self.grid.shape[1]
            ):
                continue

            if self.grid[v] == 1:
                continue

            # Record legal candidates even when PIBT later rejects them.
            if prefixes is not None:
                prefixes[i].append(int(action))

            # avoid vertex collision
            if self.occupied_nxt[v] != self.NIL:
                continue

            j = self.occupied_now[v]

            # avoid edge collision
            if j != self.NIL and Q_to[j] == Q_from[i]:
                continue
            
            # reserve next location
            Q_to[i] = v
            actions[i] = action
            self.occupied_nxt[v] = i

            # priority inheritance (j != i due to the second condition)
            if (
                j != self.NIL
                and (Q_to[j] == self.NIL_COORD)
                and not self.funcPIBT(Q_from, Q_to, j, actions, action_order, prefixes)
            ):
                continue

            return True

        # failed to secure node
        Q_to[i] = Q_from[i]
        actions[i] = 0  # wait
        self.occupied_nxt[Q_from[i]] = i
        return False

    def step(self, positions, priorities, action_order, *, return_prefixes=False):
        """Return actions, optionally paired with each agent's examined legal actions."""
        N = len(positions)
        actions = [None] * N
        prefixes = [[] for _ in range(N)] if return_prefixes else None
        Q_from = positions
        Q_to = []
        for i, v in enumerate(Q_from):
            Q_to.append(self.NIL_COORD)
            self.occupied_now[v] = i
        
        # perform PIBT
        A = sorted(list(range(N)), key=lambda i: priorities[i], reverse=True)
        for i in A:
            if Q_to[i] == self.NIL_COORD:
                self.funcPIBT(Q_from, Q_to, i, actions, action_order, prefixes)

        # cleanup
        for q_from, q_to in zip(Q_from, Q_to):
            self.occupied_now[q_from] = self.NIL
            self.occupied_nxt[q_to] = self.NIL

        if return_prefixes:
            return actions, prefixes
        return actions
