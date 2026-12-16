import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class QNetwork(nn.Module):
    """
    Deep Q-Network (DQN) Approximator.
    Maps states/observations to expected Q-values for all discrete actions.
    """
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
    def forward(self, state):
        return self.network(state)

class Actor(nn.Module):
    """
    Continuous Actor network (Policy function) used in Actor-Critic methods.
    Outputs continuous action simplex vectors using Softmax activation.
    """
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )
    def forward(self, state):
        return self.net(state)

class Critic(nn.Module):
    """
    Continuous Critic network (Q-Value function) evaluating action performance.
    Maps combined state-action vectors to scalar performance scores.
    """
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.state_layer = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU())
        self.action_layer = nn.Sequential(nn.Linear(action_dim, 64), nn.ReLU())
        self.joint_layer = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, state, action):
        s1 = self.state_layer(state)
        a1 = self.action_layer(action)
        x = torch.cat([s1, a1], dim=1)
        return self.joint_layer(x)
