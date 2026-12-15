import random
from typing import List

class BaselineKnapsackAgent:
    """
    A baseline heuristic agent that makes uniform random actions over available items.
    Acts as a base benchmark to evaluate RL training performance gains.
    """
    def __init__(self, num_items: int):
        self.num_items = num_items

    def choose_action(self, selected_mask: List[bool]) -> int:
        """
        Picks a random item index from the set of items that have not yet been selected.

        Args:
            selected_mask (List[bool]): Mask signaling whether each item has been chosen.

        Returns:
            int: Random chosen unselected item index.
        """
        available_indices = [i for i, selected in enumerate(selected_mask) if not selected]
        if not available_indices:
            return 0
        return random.choice(available_indices)
