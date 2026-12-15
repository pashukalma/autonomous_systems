import numpy as np
from typing import NamedTuple, List, Tuple, Dict, Any

class Item(NamedTuple):
    """
    A NamedTuple representation of a knapsack item.

    Attributes:
        name (str): Identifier name for the item.
        weight (float): Physical weight of the item.
        value (float): Economic value of the item.
    """
    name: str
    weight: float
    value: float

def knapsack(items: List[Item], max_capacity: int) -> List[Item]:
    """
    Solves the standard 0-1 Knapsack problem using classical Dynamic Programming.
    Each item can be selected at most once.

    Args:
        items (List[Item]): Collection of available candidate items.
        max_capacity (int): The maximum weight limit of the knapsack.

    Returns:
        List[Item]: The subset of items that maximizes total value without exceeding capacity.
    """
    dp_table = [[0 for _ in range(max_capacity + 1)] for _ in range(len(items) + 1)]
    for i, item in enumerate(items):
        for w in range(1, max_capacity + 1):
            previous_items_value: float = dp_table[i][w]
            if w >= item.weight:
                dp_table[i + 1][w] = max(dp_table[i][w], dp_table[i][w - int(item.weight)] + item.value)
            else:
                dp_table[i + 1][w] = previous_items_value
    
    # Reconstruction of chosen items
    solution: List[Item] = []
    w = max_capacity
    for i in range(len(items), 0, -1):
        if dp_table[i][w] != dp_table[i - 1][w]:
            solution.append(items[i - 1])
            w -= int(items[i - 1].weight)
    return solution

def unbounded_knapsack(items: List[Item], max_capacity: int) -> Tuple[float, List[Tuple[Item, int]]]:
    """
    Solves the Unbounded Knapsack problem where items can be selected infinitely many times.

    Args:
        items (List[Item]): Available item candidates.
        max_capacity (int): Maximum load capacity of the knapsack.

    Returns:
        Tuple[float, List[Tuple[Item, int]]]: Maximum achieved value and a list of paired chosen items with counts.
    """
    dp = [0.0] * (max_capacity + 1)
    parent = [-1] * (max_capacity + 1)
    for w in range(1, max_capacity + 1):
        for idx, item in enumerate(items):
            weight_int = int(item.weight)
            if weight_int <= w:
                if dp[w - weight_int] + item.value > dp[w]:
                    dp[w] = dp[w - weight_int] + item.value
                    parent[w] = idx
    
    # Reconstruct chosen counts
    item_counts = {}
    w = max_capacity
    while w > 0 and parent[w] != -1:
        idx = parent[w]
        item = items[idx]
        item_counts[item] = item_counts.get(item, 0) + 1
        w -= int(item.weight)
    
    solution = [(item, count) for item, count in item_counts.items()]
    return dp[max_capacity], solution

class BinaryKnapsackChoiceEnv:
    """
    A customized discrete reinforcement learning environment representing a choice-based knapsack task.
    
    Instead of accepting/rejecting sequentially arriving items, the agent makes sequential choices
    to select from a static list of available items. Selected items are masked out of future decisions.
    """
    def __init__(self, item_weights: List[float], item_values: List[float], max_capacity: float):
        self.initial_weights = list(item_weights)
        self.initial_values = list(item_values)
        self.max_capacity = max_capacity
        self.reset()

    def reset(self) -> Tuple[List[float], List[float], float, float]:
        """
        Resets the knapsack environment state.
        
        Returns:
            Tuple[List[float], List[float], float, float]: Initial state consisting of 
            (initial_weights, initial_values, max_capacity, current_weight).
        """
        self.current_weight = 0.0
        self.current_value = 0.0
        self.selected_mask = [False] * len(self.initial_weights)
        return self._get_obs()

    def _get_obs(self) -> Tuple[List[float], List[float], float, float]:
        return (self.initial_weights, self.initial_values, self.max_capacity, self.current_weight)

    def step(self, action: int) -> Tuple[Tuple[List[float], List[float], float, float], float, bool, dict]:
        """
        Executes an action choosing a specific item index to pack in the knapsack.

        Args:
            action (int): Index of the selected item.

        Returns:
            Tuple containing:
                - observation (tuple): Current knapsack environment details.
                - reward (float): Packed item value if successful, 0.0 otherwise.
                - done (bool): Whether the episode has terminated.
                - info (dict): Diagnostic metadata.
        """
        # Safeguard against out of bounds or double selections
        if action < 0 or action >= len(self.initial_weights) or self.selected_mask[action]:
            return self._get_obs(), 0.0, True, {"info": "Invalid or already chosen choice. Terminating."}
        
        chosen_weight = self.initial_weights[action]
        chosen_value = self.initial_values[action]
        
        # Verify capacity constraint
        if self.current_weight + chosen_weight <= self.max_capacity:
            self.current_weight += chosen_weight
            self.current_value += chosen_value
            self.selected_mask[action] = True
            reward = float(chosen_value)
            
            all_selected = all(self.selected_mask)
            capacity_reached = (self.current_weight == self.max_capacity)
            done = all_selected or capacity_reached
            return self._get_obs(), reward, done, {"total_value": self.current_value}
        else:
            # Invalid over-capacity selection terminates episode with zero penalty/reward
            reward = 0.0
            done = True
            return self._get_obs(), reward, done, {"total_value": self.current_value, "reason": "Exceeded capacity limit"}
