import gymnasium as gym
from gymnasium import spaces
import numpy as np

class VRPPDTWEnv(gym.Env):
    """
    Custom Gymnasium Environment for the Vehicle Routing Problem with Pickup, 
    Delivery, and Time Windows (VRP-PDTW).

    Attributes:
        num_pairs (int): Number of pickup and delivery pairs.
        map_size (float): The length and width of the 2D plane hosting the nodes.
        max_capacity (float): Maximum load weight the routing vehicle can hold.
        max_time (float): Strict terminal horizon time window threshold.
        num_nodes (int): Total coordinate locations (Depot + Pickups + Deliveries).
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, num_pairs=5, map_size=100.0, max_capacity=10, max_time=300.0):
        super(VRPPDTWEnv, self).__init__()
        self.num_pairs = num_pairs
        self.num_nodes = 2 * num_pairs + 1  # 0 is depot, 1..n are pickups, n+1..2n are deliveries
        self.map_size = map_size
        self.max_capacity = max_capacity
        self.max_time = max_time

        self.action_space = spaces.Discrete(self.num_nodes)

        # Standardize state space representing vehicle dynamic attributes and node states
        self.observation_space = spaces.Dict({
            "current_node": spaces.Discrete(self.num_nodes),
            "current_time": spaces.Box(low=0.0, high=self.max_time, shape=(1,), dtype=np.float32),
            "current_load": spaces.Box(low=0.0, high=self.max_capacity, shape=(1,), dtype=np.float32),
            "node_coords": spaces.Box(low=0.0, high=self.map_size, shape=(self.num_nodes, 2), dtype=np.float32),
            "demands": spaces.Box(low=-self.max_capacity, high=self.max_capacity, shape=(self.num_nodes,), dtype=np.float32),
            "time_windows": spaces.Box(low=0.0, high=self.max_time, shape=(self.num_nodes, 2), dtype=np.float32),
            "visited": spaces.Box(low=0.0, high=1.0, shape=(self.num_nodes,), dtype=np.float32)
        })

        self.reset()

    def generate_instance(self):
        """
        Generates coordinates, pickup loads, delivery offsets, and time window frames 
        stochastically for a new unique VRP instance.
        """
        # Depot placed at the exact center of the map
        self.node_coords = np.random.uniform(0.0, self.map_size, size=(self.num_nodes, 2))
        self.node_coords[0] = [self.map_size / 2.0, self.map_size / 2.0]

        # Assign demands: Pickups demand positive cargo (+), Deliveries empty cargo (-)
        self.demands = np.zeros(self.num_nodes, dtype=np.float32)
        for i in range(1, self.num_pairs + 1):
            demand = np.random.randint(1, 4)
            self.demands[i] = demand
            self.demands[i + self.num_pairs] = -demand

        # Setup time windows: depot open throughout
        self.time_windows = np.zeros((self.num_nodes, 2), dtype=np.float32)
        self.time_windows[0] = [0.0, self.max_time]

        # Generate staggered feasible operational ranges for pickups and corresponding deliveries
        for i in range(1, self.num_pairs + 1):
            p_start = np.random.uniform(0.0, self.max_time * 0.4)
            p_end = p_start + np.random.uniform(20.0, 50.0)
            self.time_windows[i] = [p_start, p_end]

            d_start = p_start + np.random.uniform(10.0, 40.0)
            d_end = d_start + np.random.uniform(20.0, 50.0)
            self.time_windows[i + self.num_pairs] = [d_start, d_end]

    def reset(self, seed=None, options=None):
        """
        Resets the state of the environment to initial conditions.

        Args:
            seed (int, optional): Random seed.
        Returns:
            tuple: Observation dict, auxiliary information dict.
        """
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.generate_instance()
        self.current_node = 0
        self.current_time = 0.0
        self.current_load = 0.0
        self.visited = np.zeros(self.num_nodes, dtype=np.float32)
        self.visited[0] = 1.0
        self.route = [0]

        return self._get_obs(), {}

    def _get_obs(self):
        """Helper function formatting internal variables to match Gymnasium's state spaces."""
        return {
            "current_node": self.current_node,
            "current_time": np.array([self.current_time], dtype=np.float32),
            "current_load": np.array([self.current_load], dtype=np.float32),
            "node_coords": self.node_coords.astype(np.float32),
            "demands": self.demands.astype(np.float32),
            "time_windows": self.time_windows.astype(np.float32),
            "visited": self.visited.copy()
        }

    def step(self, action):
        """
        Applies environment transition dynamics for a chosen destination node action.

        Args:
            action (int): Destination node index to transition to.
        Returns:
            tuple: Next observation, scalar reward, terminated boolean, truncated boolean, diagnostic info.
        """
        reward = 0.0
        terminated = False
        truncated = False
        info = {"status": "ok"}

        all_visited = np.all(self.visited[1:] == 1.0)

        # Rule 1: Premature return to Depot
        if action == 0 and not all_visited:
            reward -= 50.0
            terminated = True
            info["status"] = "early_termination_depot_return"
            return self._get_obs(), reward, terminated, truncated, info

        # Rule 2: Re-visitation penalty
        if action != 0 and self.visited[action] == 1.0:
            reward -= 10.0
            info["status"] = "already_visited"
            return self._get_obs(), reward, terminated, truncated, info

        # Rule 3: Sequential pickup precedence check
        if action > self.num_pairs:
            pickup_node = action - self.num_pairs
            if self.visited[pickup_node] == 0.0:
                reward -= 15.0
                info["status"] = "delivery_before_pickup"
                return self._get_obs(), reward, terminated, truncated, info

        # Transit computations
        dist = np.linalg.norm(self.node_coords[self.current_node] - self.node_coords[action])
        travel_time = dist
        arrival_time = max(self.current_time + travel_time, self.time_windows[action, 0])

        # Rule 4: Time window enforcement
        if arrival_time > self.time_windows[action, 1]:
            time_penalty = (arrival_time - self.time_windows[action, 1]) * 2.0
            reward -= (20.0 + time_penalty)
            info["status"] = "time_window_violation"

        # Rule 5: Vehicle capacity bounds verification
        new_load = self.current_load + self.demands[action]
        if new_load > self.max_capacity or new_load < 0:
            reward -= 20.0
            info["status"] = "capacity_violation"
            return self._get_obs(), reward, terminated, truncated, info

        # Confirm action transition update
        self.current_node = action
        self.current_time = arrival_time
        self.current_load = new_load
        if action != 0:
            self.visited[action] = 1.0
        self.route.append(action)

        # Scale reward proportional to negative distance travelled
        reward -= dist

        # Termination verification
        all_visited = np.all(self.visited[1:] == 1.0)
        if all_visited and action == 0:
            reward += 100.0
            terminated = True
            info["status"] = "completed"

        if self.current_time > self.max_time:
            truncated = True
            reward -= 50.0
            info["status"] = "time_limit_exceeded"

        return self._get_obs(), reward, terminated, truncated, info
