import numpy as np

class BaselineVRPAgent:
    """
    Greedy heuristic vehicle router evaluating localized shortest path distances
    with simple sequencing and capacity bounds checking.
    """
    def __init__(self, num_nodes, num_pairs, max_capacity=10):
        self.num_nodes = num_nodes
        self.num_pairs = num_pairs
        self.max_capacity = max_capacity
        self.last_action = None
        self.stagnation_count = 0

    def act(self, obs):
        """Determines next closest feasible spatial action."""
        current_node = obs["current_node"]
        visited = obs["visited"]
        current_load = obs["current_load"][0]
        current_time = obs["current_time"][0]
        coords = obs["node_coords"]
        demands = obs["demands"]
        time_windows = obs["time_windows"]

        all_visited = np.all(visited[1:] == 1.0)

        valid_actions = []
        for next_node in range(self.num_nodes):
            if next_node != 0 and visited[next_node] == 1.0:
                continue
            if next_node == 0 and not all_visited:
                continue
            if next_node > self.num_pairs:
                pickup_node = next_node - self.num_pairs
                if visited[pickup_node] == 0.0:
                    continue
            new_load = current_load + demands[next_node]
            if new_load > self.max_capacity or new_load < 0:
                continue
            dist = np.linalg.norm(coords[current_node] - coords[next_node])
            arrival_time = max(current_time + dist, time_windows[next_node, 0])
            if arrival_time > time_windows[next_node, 1]:
                continue

            valid_actions.append((next_node, dist))

        if not valid_actions:
            if self.last_action == 0:
                self.stagnation_count += 1
            else:
                self.stagnation_count = 0
            self.last_action = 0
            return 0

        valid_actions.sort(key=lambda x: x[1])
        chosen_action = valid_actions[0][0]

        if chosen_action == self.last_action:
            self.stagnation_count += 1
        else:
            self.stagnation_count = 0

        self.last_action = chosen_action
        return chosen_action


def clarke_wright_savings_vrppdtw(env):
    """
    Classic Clarke-Wright Savings heuristic customized for complex VRP-PDTW tasks.
    Generates independent direct sub-routes and iteratively attempts optimal mergers
    by sorting potential distance savings and validating constraints at each step.
    """
    num_nodes = env.num_nodes
    num_pairs = env.num_pairs
    coords = env.node_coords
    demands = env.demands
    time_windows = env.time_windows
    max_capacity = env.max_capacity
    max_time = env.max_time

    # Generate baseline discrete single delivery paths
    routes = [[0, i, i + num_pairs, 0] for i in range(1, num_pairs + 1)]

    def get_dist(n1, n2):
        return np.linalg.norm(coords[n1] - coords[n2])

    # Compute cost difference coefficients (savings matrix)
    savings = []
    for i in range(1, num_nodes):
        for j in range(1, num_nodes):
            if i != j:
                val = get_dist(i, 0) + get_dist(0, j) - get_dist(i, j)
                savings.append((val, i, j))

    savings.sort(key=lambda x: x[0], reverse=True)

    def check_feasibility(route):
        """Verifies temporal, pickup-delivery precedence, and load capacity safety."""
        current_time = 0.0
        current_load = 0.0
        visited = set()

        for idx in range(1, len(route) - 1):
            node = route[idx]
            if node > num_pairs:
                pickup_node = node - num_pairs
                if pickup_node not in visited:
                    return False

            current_load += demands[node]
            if current_load > max_capacity or current_load < 0:
                return False

            prev_node = route[idx - 1]
            travel_time = get_dist(prev_node, node)
            arrival_time = max(current_time + travel_time, time_windows[node, 0])
            if arrival_time > time_windows[node, 1]:
                return False

            current_time = arrival_time
            visited.add(node)

        travel_to_depot = get_dist(route[-2], 0)
        arrival_at_depot = current_time + travel_to_depot
        if arrival_at_depot > max_time:
            return False

        return True

    # Iterate through potential savings mergers and update consolidated routes list
    for s_val, i, j in savings:
        r_i_idx, r_j_idx = -1, -1
        for idx, r in enumerate(routes):
            if r[-2] == i:
                r_i_idx = idx
            if r[1] == j:
                r_j_idx = idx

        if r_i_idx != -1 and r_j_idx != -1 and r_i_idx != r_j_idx:
            merged_route = routes[r_i_idx][:-1] + routes[r_j_idx][1:]
            if check_feasibility(merged_route):
                routes[r_i_idx] = merged_route
                routes.pop(r_j_idx)

    return routes
