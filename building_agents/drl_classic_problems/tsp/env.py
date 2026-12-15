import gym
from gym import spaces
import numpy as np

class TSPEnv(gym.Env):
    """
    A custom Gymnasium-like environment for the Traveling Salesperson Problem (TSP).
    
    State Representation:
      - current_node: Index of the city the agent is currently located at.
      - visited_mask: A binary array of size `num_cities` where 1 indicates the city 
                      has been visited and 0 indicates it is unvisited.
                      
    Transition Dynamics:
      - The agent chooses a city index to visit next.
      - Moving to an unvisited city yields a negative reward equal to the Euclidean distance.
      - Selecting an already-visited city returns a large negative penalty (-200).
      - When all cities are visited, the environment automatically adds the return distance 
        back to the starting city (city 0), yields the final reward, and terminates.
    """
    def __init__(self, num_cities=15, coords=None):
        super(TSPEnv, self).__init__()
        self.num_cities = num_cities
        
        # Initialize or generate 2D coordinates for the cities
        if coords is not None:
            self.coords = coords
        else: 
            self.coords = np.random.rand(num_cities, 2) * 100

        # Precompute symmetric distance matrix to optimize step calculations
        self.dist_matrix = np.zeros((num_cities, num_cities))
        for i in range(num_cities):
            for j in range(num_cities):
                self.dist_matrix[i, j] = np.linalg.norm(self.coords[i] - self.coords[j])

        # Define standard Gym action and observation space boundaries
        self.action_space = spaces.Discrete(num_cities)
        self.observation_space = spaces.Dict({
            'current_node': spaces.Discrete(num_cities),
            'visited_mask': spaces.MultiBinary(num_cities)
        })
        self.reset()

    def reset(self):
        """
        Resets the environment state to begin a new TSP tour starting at city 0.
        """
        self.current_node = 0
        self.visited = np.zeros(self.num_cities, dtype=np.int8)
        self.visited[self.current_node] = 1
        self.tour = [self.current_node]
        self.steps_taken = 0
        return self._get_obs()

    def _get_obs(self):
        """
        Helper function to package the current observation dict.
        """
        return {
            'current_node': self.current_node,
            'visited_mask': self.visited.copy()
        }

    def step(self, action):
        """
        Executes one step in the TSP environment.
        
        Parameters:
          action (int): Index of the next city to visit.
          
        Returns:
          obs (dict), reward (float), done (bool), info (dict)
        """
        # Check for illegal move (city already visited)
        if self.visited[action] == 1:
            return self._get_obs(), -200.0, False, {"status": "invalid_action"}

        # Calculate reward as negative transition distance
        travel_dist = self.dist_matrix[self.current_node, action]
        self.visited[action] = 1
        self.current_node = action
        self.tour.append(action)
        self.steps_taken += 1
        reward = -travel_dist
        done = False
        info = {"status": "valid_move"}

        # Check termination condition: all cities have been visited
        if np.sum(self.visited) == self.num_cities:
            # Append return trip cost to close the TSP loop
            return_dist = self.dist_matrix[self.current_node, self.tour[0]]
            reward -= return_dist
            self.tour.append(self.tour[0])
            done = True
            info["status"] = "tour_completed"
            info["total_tour_distance"] = sum(
                self.dist_matrix[self.tour[i], self.tour[i+1]] for i in range(len(self.tour)-1)
            )
        return self._get_obs(), reward, done, info
