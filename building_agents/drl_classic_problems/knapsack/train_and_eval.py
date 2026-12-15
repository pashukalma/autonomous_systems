import numpy as np
import random
from collections import defaultdict, deque
from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

class ChoiceKnapsackQLearner:
    """
    A Tabular Q-Learning Agent tailored for discrete decision making over a choice set
    where previously chosen indices must be masked dynamically.
    """
    def __init__(self, num_items: int, learning_rate: float = 0.1, discount_factor: float = 0.99, epsilon: float = 1.0, epsilon_decay: float = 0.998, min_epsilon: float = 0.01):
        self.num_items = num_items
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        # State defined by: (current_weight, selected_mask_tuple)
        self.q_table = defaultdict(lambda: np.zeros(self.num_items))

    def get_state_key(self, current_weight: float, selected_mask: list) -> tuple:
        """Discretizes the state components to construct hashable dictionary keys."""
        return (int(round(current_weight)), tuple(selected_mask))

    def choose_action(self, current_weight: float, selected_mask: list) -> int:
        """Selects an action employing epsilon-greedy exploration and valid action masking."""
        state_key = self.get_state_key(current_weight, selected_mask)
        available_actions = [i for i, selected in enumerate(selected_mask) if not selected]
        if not available_actions:
            return 0
        
        if random.random() < self.epsilon:
            return random.choice(available_actions)
        else:
            q_vals = self.q_table[state_key]
            # Mask selected items with heavy negative value to prevent selection
            masked_q = np.array([q_vals[i] if not selected else -999999.0 for i, selected in enumerate(selected_mask)])
            return int(np.argmax(masked_q))

    def learn(self, current_weight: float, selected_mask: list, action: int, reward: float, next_weight: float, next_selected_mask: list, done: bool):
        """Updates the tabular state-action Q-values based on experience transitions."""
        state_key = self.get_state_key(current_weight, selected_mask)
        next_state_key = self.get_state_key(next_weight, next_selected_mask)
        if done:
            best_next_q = 0.0
        else:
            next_q_vals = self.q_table[next_state_key]
            next_masked_q = [next_q_vals[i] if not selected else -999999.0 for i, selected in enumerate(next_selected_mask)]
            best_next_q = max(next_masked_q)
            
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.q_table[state_key][action]
        self.q_table[state_key][action] += self.lr * td_error

    def decay_exploration(self):
        """Decays the exploration probability factor after each complete episode."""
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay

class DQNAgent:
    """
    A Deep Q-Network Agent leveraging neural networks for state abstraction.
    Designed for high-performance training runs on CPU environments via optimized direct-callable tensors.
    """
    def __init__(self, num_items: int, state_size: int):
        self.num_items = num_items
        self.state_size = state_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
        self.learning_rate = 0.005
        self.model = self._build_model()

    def _build_model(self) -> models.Sequential:
        """Builds and compiles a Dense Deep Q-Network using Keras."""
        model = models.Sequential([
            layers.Input(shape=(self.state_size,)),
            layers.Dense(24, activation='relu'),
            layers.Dense(24, activation='relu'),
            layers.Dense(self.num_items, activation='linear')
        ])
        model.compile(optimizer=optimizers.Adam(learning_rate=self.learning_rate), loss='mse')
        return model

    def get_flat_state(self, current_weight: float, max_capacity: float, selected_mask: list) -> np.ndarray:
        """Creates a flattened numpy array representation of the state for neural network ingestion."""
        remaining_ratio = (max_capacity - current_weight) / max_capacity
        state_vector = [remaining_ratio] + [float(val) for val in selected_mask]
        return np.array(state_vector, dtype=np.float32).reshape(1, -1)

    def remember(self, state, action, reward, next_state, done):
        """Saves experience transition to local replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def choose_action(self, current_weight: float, max_capacity: float, selected_mask: list) -> int:
        """Chooses action index. Masks selected items dynamically using fast model forward execution."""
        available_actions = [i for i, selected in enumerate(selected_mask) if not selected]
        if not available_actions:
            return 0
        if np.random.rand() <= self.epsilon:
            return random.choice(available_actions)
        
        state_vec = self.get_flat_state(current_weight, max_capacity, selected_mask)
        # Performance Optimization: Invoke model as callable object to avoid CPU processing lag from predict()
        act_values = self.model(state_vec, training=False).numpy()[0]
        masked_act_values = np.array([act_values[i] if not selected else -999999.0 for i, selected in enumerate(selected_mask)])
        return int(np.argmax(masked_act_values))

    def replay(self, batch_size: int):
        """Executes mini-batch experience replay to optimize network parameters."""
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        states = np.zeros((batch_size, self.state_size))
        targets = np.zeros((batch_size, self.num_items))

        for i, (state, action, reward, next_state, done) in enumerate(minibatch):
            states[i] = state
            target = self.model(state, training=False).numpy()[0]
            if done:
                target[action] = reward
            else:
                next_q = self.model(next_state, training=False).numpy()[0]
                target[action] = reward + self.gamma * np.amax(next_q)
            targets[i] = target
            
        self.model.fit(states, targets, epochs=1, verbose=0)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
