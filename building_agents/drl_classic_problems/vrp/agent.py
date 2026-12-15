import numpy as np

class BaselineVRPAgent:
    """
    A baseline heuristic routing agent that picks valid next moves based on a simple distance heuristic,
    incorporating pickup-before-delivery constraints, capacity/time window lookahead,
    and stagnation detection.
    """
    def __init__(self, num_nodes, num_pairs, max_capacity=10, max_stagnation=3):
        self.num_nodes = num_nodes
        self.num_pairs = num_pairs
        self.max_capacity = max_capacity
        self.max_stagnation = max_stagnation
        self.last_action = None
        self.stagnation_count = 0

    def act(self, obs):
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
            # Check visited
            if next_node != 0 and visited[next_node] == 1.0:
                continue
            # Check depot return
            if next_node == 0 and not all_visited:
                continue
            # Check pickup before delivery
            if next_node > self.num_pairs:
                pickup_node = next_node - self.num_pairs
                if visited[pickup_node] == 0.0:
                    continue
            # Check capacity
            new_load = current_load + demands[next_node]
            if new_load > self.max_capacity or new_load < 0:
                continue
            # Check time window
            dist = np.linalg.norm(coords[current_node] - coords[next_node])
            arrival_time = max(current_time + dist, time_windows[next_node, 0])
            if arrival_time > time_windows[next_node, 1]:
                continue

            valid_actions.append((next_node, dist))

        if not valid_actions:
            # Stagnation detection: if we are repeatedly forced to return to the depot
            if self.last_action == 0:
                self.stagnation_count += 1
            else:
                self.stagnation_count = 0
            
            self.last_action = 0
            return 0  

        # Choose action with the minimum distance
        valid_actions.sort(key=lambda x: x[1])
        chosen_action = valid_actions[0][0]
        
        if chosen_action == self.last_action:
            self.stagnation_count += 1
        else:
            self.stagnation_count = 0
            
        self.last_action = chosen_action
        return chosen_action
