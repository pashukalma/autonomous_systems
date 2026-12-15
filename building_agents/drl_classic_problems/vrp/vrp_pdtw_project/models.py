import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class VRPPDTW_ActorCritic(nn.Module):
    """
    Deep Actor-Critic Network incorporating state embeddings and basic constraint-based action masking.
    """
    def __init__(self, num_nodes, map_size=100.0, max_capacity=10, max_time=300.0):
        super(VRPPDTW_ActorCritic, self).__init__()
        self.num_nodes = num_nodes
        self.max_capacity = max_capacity
        self.max_time = max_time

        # Extract 6 raw features from nodes: coordinates (2), demands (1), time windows (2), visitation flag (1)
        self.node_feature_dim = 6
        self.node_embed = nn.Sequential(
            nn.Linear(self.node_feature_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )

        # Combine dynamic current node indices, state clock, and remaining cargo limits
        self.state_feature_dim = num_nodes + 2
        self.state_embed = nn.Sequential(
            nn.Linear(self.state_feature_dim, 32),
            nn.ReLU()
        )

        self.combined_dim = (num_nodes * 32) + 32

        self.actor = nn.Sequential(
            nn.Linear(self.combined_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_nodes)
        )

        self.critic = nn.Sequential(
            nn.Linear(self.combined_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def get_action_mask(self, obs):
        """
        Generates boolean indicators of legal destination nodes.
        """
        batch_size = obs["visited"].shape[0]
        mask = torch.ones((batch_size, self.num_nodes), dtype=torch.float32, device=obs["visited"].device)
        num_pairs = (self.num_nodes - 1) // 2

        for b in range(batch_size):
            visited = obs["visited"][b]
            current_load = obs["current_load"][b].item()
            demands = obs["demands"][b]

            # Rule 1: Do not re-visit already completed stops
            for i in range(1, self.num_nodes):
                if visited[i] == 1.0:
                    mask[b, i] = 0.0

            # Rule 2: Cannot deliver packages before picking them up
            for i in range(1, num_pairs + 1):
                pickup_node = i
                delivery_node = i + num_pairs
                if visited[pickup_node] == 0.0:
                    mask[b, delivery_node] = 0.0

            # Rule 3: Filter physical capacity infractions
            for i in range(self.num_nodes):
                new_load = current_load + demands[i].item()
                if new_load > self.max_capacity or new_load < 0:
                    mask[b, i] = 0.0

            # Rule 4: Return to Depot only after all nodes visited
            all_visited = torch.all(visited[1:] == 1.0).item()
            if not all_visited:
                mask[b, 0] = 0.0

            # Fallback if no valid action exists
            if torch.sum(mask[b]) == 0:
                mask[b, 0] = 1.0

        return mask

    def forward(self, obs):
        """Process observations and return action probability logits alongside value estimation."""
        current_node = obs["current_node"]
        current_time = obs["current_time"]
        current_load = obs["current_load"]
        node_coords = obs["node_coords"]
        demands = obs["demands"].unsqueeze(-1)
        time_windows = obs["time_windows"]
        visited = obs["visited"].unsqueeze(-1)

        batch_size = current_node.shape[0]

        # Encode spatio-temporal properties
        node_features = torch.cat([node_coords, demands, time_windows, visited], dim=-1)
        node_embeddings = self.node_embed(node_features)
        flat_nodes = node_embeddings.view(batch_size, -1)

        current_node_onehot = F.one_hot(current_node.long(), num_classes=self.num_nodes).float()
        state_features = torch.cat([current_node_onehot, current_time, current_load], dim=-1)
        state_embedding = self.state_embed(state_features)

        combined = torch.cat([flat_nodes, state_embedding], dim=-1)

        logits = self.actor(combined)
        value = self.critic(combined)

        # Apply generated policy masks over decision spaces
        mask = self.get_action_mask(obs)
        masked_logits = logits.masked_fill(mask == 0.0, -1e9)

        return masked_logits, value

    def act(self, obs):
        """Sample a concrete action from the policy probability distribution."""
        masked_logits, value = self.forward(obs)
        probs = F.softmax(masked_logits, dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        return action, dist.log_prob(action), value


class HybridMasked_VRPPDTW_ActorCritic(VRPPDTW_ActorCritic):
    """
    Upgraded Actor-Critic Agent using robust predictive spatial and temporal constraint validation (Hybrid Masking).
    """
    def __init__(self, num_nodes, map_size=100.0, max_capacity=10, max_time=300.0):
        super(HybridMasked_VRPPDTW_ActorCritic, self).__init__(
            num_nodes, map_size, max_capacity, max_time
        )

    def get_action_mask(self, obs):
        """
        Evaluates active multi-step temporal and loading feasibility before filtering output logit scores.
        """
        batch_size = obs["visited"].shape[0]
        mask = torch.ones((batch_size, self.num_nodes), dtype=torch.float32, device=obs["visited"].device)
        num_pairs = (self.num_nodes - 1) // 2

        for b in range(batch_size):
            visited = obs["visited"][b]
            current_load = obs["current_load"][b].item()
            current_time = obs["current_time"][b].item()
            current_node = int(obs["current_node"][b].item())
            coords = obs["node_coords"][b]
            demands = obs["demands"][b]
            time_windows = obs["time_windows"][b]

            all_visited = torch.all(visited[1:] == 1.0).item()

            for next_node in range(self.num_nodes):
                # Verify visit flags
                if next_node != 0 and visited[next_node] == 1.0:
                    mask[b, next_node] = 0.0
                    continue
                if next_node == 0 and not all_visited:
                    mask[b, next_node] = 0.0
                    continue
                # Verify precedence constraints
                if next_node > num_pairs:
                    pickup_node = next_node - num_pairs
                    if visited[pickup_node] == 0.0:
                        mask[b, next_node] = 0.0
                        continue
                # Verify capacities
                new_load = current_load + demands[next_node].item()
                if new_load > self.max_capacity or new_load < 0:
                    mask[b, next_node] = 0.0
                    continue
                # Check strict future arrival deadlines
                dist = torch.norm(coords[current_node] - coords[next_node]).item()
                arrival_time = max(current_time + dist, time_windows[next_node, 0].item())
                if arrival_time > time_windows[next_node, 1].item():
                    mask[b, next_node] = 0.0
                    continue
                # Predict if return leg path to Depot is achievable within temporal horizon bounds
                dist_to_depot = torch.norm(coords[next_node] - coords[0]).item()
                arrival_at_depot = arrival_time + dist_to_depot
                if arrival_at_depot > self.max_time:
                    mask[b, next_node] = 0.0
                    continue
            if torch.sum(mask[b]) == 0:
                mask[b, 0] = 1.0
        return mask
