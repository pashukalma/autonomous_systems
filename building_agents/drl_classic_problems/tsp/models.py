import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

class QNetwork(nn.Module):
    """
    Deep Q-Network (Multi-Layer Perceptron) that maps state representations 
    to continuous state-action value (Q-value) approximations.
    """
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class ReplayBuffer:
    """
    Experience Replay container that breaks temporal correlation in reinforcement learning 
    by sampling random transitions from past steps.
    """
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (np.array(state, dtype=np.float32),
                np.array(action, dtype=np.int64),
                np.array(reward, dtype=np.float32),
                np.array(next_state, dtype=np.float32),
                np.array(done, dtype=np.float32))
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    """
    Action-masked Deep Q-Network Agent tailored to solve the TSP.
    
    Core features:
      - State Vector Preprocessing: Flattens observation current node one-hot and the visited city mask.
      - Action-Masking layer: Disallows picking visited nodes by forcing invalid actions to -infinity.
      - Target Network stabilization: Synchronizes weights to decouple target updates from active gradients.
    """
    def __init__(self, num_cities, lr=1e-3, gamma=0.99, buffer_capacity=10000, batch_size=64):
        self.num_cities = num_cities
        self.gamma = gamma
        self.batch_size = batch_size
        self.state_dim = num_cities * 2
        self.action_dim = num_cities
        self.update_counter = 0

        # Initialize main and target neural models
        self.q_net = QNetwork(self.state_dim, self.action_dim)
        self.target_net = QNetwork(self.state_dim, self.action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # Epsilon-greedy parameters
        self.epsilon = 1.0
        self.epsilon_decay = 0.992
        self.epsilon_min = 0.05

    def preprocess_state(self, obs):
        """
        Converts standard observation dictionary into a single concatenated flat state vector.
        """
        one_hot = np.zeros(self.num_cities)
        one_hot[obs['current_node']] = 1.0
        return np.concatenate([one_hot, obs['visited_mask'].astype(np.float32)])

    def act(self, obs, evaluate=False):
        """
        Selects the next action using action-masked epsilon-greedy exploration.
        """
        state_vec = self.preprocess_state(obs)
        unvisited_cities = np.where(obs['visited_mask'] == 0)[0]
        if len(unvisited_cities) == 0:
            unvisited_cities = np.arange(self.num_cities)

        # Exploration phase
        if not evaluate and random.random() < self.epsilon:
            return int(random.choice(unvisited_cities))

        # Exploitation / Evaluation phase with Action-Masking
        state_tensor = torch.FloatTensor(state_vec).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_tensor).squeeze(0).numpy()

        # Action masking: set visited nodes to -infinity to force selection of valid unvisited cities
        masked = np.full_like(q_values, -np.inf)
        masked[unvisited_cities] = q_values[unvisited_cities]
        return int(np.argmax(masked))
