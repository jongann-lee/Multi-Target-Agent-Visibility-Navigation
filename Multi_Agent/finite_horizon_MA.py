import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from Single_Agent.repeated_topk import calculate_path_reward


UNREACHABLE_REWARD = -1e9


class Agent:
    def __init__(self, position):
        self.position = position
        self.total_traversal_cost = 0.0
        self.trajectory = [position]
        self.planned_path: list = []

    def move(self, from_node, to_node, cost: float):
        if from_node != self.position:
            raise ValueError(
                f"Agent is at {self.position} but move() was called with from_node={from_node}"
            )
        self.position = to_node
        self.total_traversal_cost += cost
        self.trajectory.append(to_node)
        if self.planned_path and self.planned_path[0] == from_node:
            self.planned_path = self.planned_path[1:]


def finite_horizon_assignment(env_map: nx.Graph, agents, reward_ratio: float) -> dict:
    """
    One-step bipartite assignment of agents to targets via the Hungarian algorithm.

    For each (agent, target) pair, computes the shortest path on env_map and
    scores it with calculate_path_reward (the same path reward used by
    RepeatedTopK). Returns the assignment that maximizes total reward.

    Targets are nodes in env_map with attribute type == 'target_unreached'.
    Pairs with no path get a large negative reward so the solver still runs.

    Returns:
        dict mapping agent index (in the input list) to target node.
        Empty if there are no targets.
    """
    targets = [
        n for n, d in env_map.nodes(data=True) if d.get("type") == "target_unreached"
    ]
    if not targets:
        return {}

    n_agents = len(agents)
    n_targets = len(targets)
    reward = np.full((n_agents, n_targets), UNREACHABLE_REWARD, dtype=float)

    for i, agent in enumerate(agents):
        for j, target in enumerate(targets):
            try:
                path = nx.shortest_path(
                    env_map, agent.position, target, weight="distance"
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            reward[i, j] = calculate_path_reward(path, env_map.copy(), reward_ratio)

    row_ind, col_ind = linear_sum_assignment(reward, maximize=True)
    return {int(r): targets[c] for r, c in zip(row_ind, col_ind)}
