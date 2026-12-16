import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from models import QNetwork, Actor, Critic, device

class DiscretizedQLearningAgent:
    """
    Tabular Q-Learning Agent operating on discretized states.
    Maps raw physical inventories into specific state indices.
    """
    def __init__(self, num_echelons=4, state_bins=5, action_bins=3, lr=0.1, discount=0.95, epsilon=1.0, epsilon_decay=0.995):
        self.num_echelons = num_echelons
        self.state_bins = state_bins
        self.action_bins = action_bins
        self.lr = lr
        self.discount = discount
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.action_choices = np.linspace(0, 50, self.action_bins, dtype=np.int32)
        self.num_actions = self.action_bins ** self.num_echelons
        self.q_table = np.zeros(tuple([self.state_bins] * self.num_echelons) + (self.num_actions,))

    def discretize_state(self, obs):
        """Quantizes continuous inventory levels into separate discrete bins."""
        inventory = obs[:self.num_echelons]
        return tuple([int(np.clip(inv / 60, 0, self.state_bins - 1)) for inv in inventory])

    def get_action_vector(self, action_idx):
        """Decodes flat discrete action indices back into structural multi-echelon vectors."""
        decoded = []
        temp = action_idx
        for _ in range(self.num_echelons):
            decoded.append(self.action_choices[temp % self.action_bins])
            temp //= self.action_bins
        return np.array(decoded, dtype=np.int32)

    def choose_action(self, state_tuple):
        """Epsilon-Greedy choice over tabular indices."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        return np.argmax(self.q_table[state_tuple])

class DQNAgent:
    """
    Deep Q-Network Agent processing raw observation configurations natively.
    """
    def __init__(self, state_dim, num_echelons=4, action_bins=3, lr=1e-3, gamma=0.95):
        self.state_dim = state_dim
        self.num_echelons = num_echelons
        self.action_bins = action_bins
        self.gamma = gamma
        self.action_choices = np.linspace(0, 50, self.action_bins, dtype=np.int32)
        self.num_actions = self.action_bins ** self.num_echelons
        self.policy_net = QNetwork(state_dim, self.num_actions).to(device)
        self.target_net = QNetwork(state_dim, self.num_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05

    def get_action_vector(self, action_idx):
        """Translates network index parameters to tangible operation actions."""
        decoded = []
        temp = action_idx
        for _ in range(self.num_echelons):
            decoded.append(self.action_choices[temp % self.action_bins])
            temp //= self.action_bins
        return np.array(decoded, dtype=np.int32)

    def choose_action(self, state):
        """Uses PyTorch model inference to return optimized structural actions."""
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            return self.policy_net(state_t).argmax(dim=1).item()

class DDPGAgent:
    """
    Continuous-action Actor-Critic Deep Deterministic Policy Gradient agent.
    """
    def __init__(self, state_dim, action_dim, lr_actor=1e-3, lr_critic=2e-3, gamma=0.99, tau=0.005):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.actor = Actor(state_dim, action_dim).to(device)
        self.actor_target = Actor(state_dim, action_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.memory = deque(maxlen=20000)
        self.noise_std = 0.1

    def choose_action(self, state, eval_mode=False):
        """Outputs continuous decision allocations with Dirichlet noise perturbation."""
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state_t).cpu().numpy()[0]
        self.actor.train()
        if not eval_mode:
            noise = np.random.dirichlet(np.ones(self.action_dim)) * self.noise_std
            action = action * (1.0 - self.noise_std) + noise
            action = action / np.sum(action)
        return action
