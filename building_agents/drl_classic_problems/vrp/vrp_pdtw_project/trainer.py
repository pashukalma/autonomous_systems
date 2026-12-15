import torch
import torch.nn as nn
import numpy as np

def prepare_obs_batch(obs, device):
    """
    Prepares a standard dict observation into a batch of PyTorch tensors mapped
    on the correct target device for execution.
    """
    return {
        "current_node": torch.tensor([obs["current_node"]], dtype=torch.float32, device=device),
        "current_time": torch.tensor(obs["current_time"], dtype=torch.float32, device=device).unsqueeze(0),
        "current_load": torch.tensor(obs["current_load"], dtype=torch.float32, device=device).unsqueeze(0),
        "node_coords": torch.tensor(obs["node_coords"], dtype=torch.float32, device=device).unsqueeze(0),
        "demands": torch.tensor(obs["demands"], dtype=torch.float32, device=device).unsqueeze(0),
        "time_windows": torch.tensor(obs["time_windows"], dtype=torch.float32, device=device).unsqueeze(0),
        "visited": torch.tensor(obs["visited"], dtype=torch.float32, device=device).unsqueeze(0)
    }

def train_actor_critic(env, model, optimizer, device, num_episodes=500):
    """
    Standard REINFORCE Policy Gradient training orchestrator optimized for VRP environments.

    Args:
        env (VRPPDTWEnv): Target Gym Environment.
        model (VRPPDTW_ActorCritic): Underlying target policy net.
        optimizer (torch.optim.Optimizer): Optimizers mapping models parameters.
        device (torch.device): PyTorch compute hardware destination target.
        num_episodes (int): Cumulative operational loops executed during learning optimization.
    """
    episode_rewards = []
    episode_lengths = []
    actor_losses = []
    critic_losses = []

    for episode in range(1, num_episodes + 1):
        obs, info = env.reset()
        done = False

        log_probs = []
        values = []
        rewards = []

        steps = 0
        while not done and steps < 100:
            batched_obs = prepare_obs_batch(obs, device)
            action, log_prob, value = model.act(batched_obs)

            action_val = action.item()
            next_obs, reward, terminated, truncated, info = env.step(action_val)

            log_probs.append(log_prob)
            values.append(value)
            rewards.append(reward)

            obs = next_obs
            done = terminated or truncated
            steps += 1

        # Compute discounted returns manually
        discounted_rewards = []
        cumulative_reward = 0
        for r in reversed(rewards):
            cumulative_reward = r + 0.99 * cumulative_reward
            discounted_rewards.insert(0, cumulative_reward)

        discounted_rewards = torch.tensor(discounted_rewards, dtype=torch.float32, device=device)
        values = torch.cat(values).squeeze(-1)
        log_probs = torch.cat(log_probs)

        # Standard Actor-Critic baseline update formula
        advantages = discounted_rewards - values.detach()

        actor_loss = -(log_probs * advantages).mean()
        critic_loss = nn.MSELoss()(values, discounted_rewards)
        loss = actor_loss + 0.5 * critic_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        episode_rewards.append(sum(rewards))
        episode_lengths.append(steps)
        actor_losses.append(actor_loss.item())
        critic_losses.append(critic_loss.item())

        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Episode {episode}/{num_episodes} | Avg Reward (last 100): {avg_reward:.2f}")

    return episode_rewards, episode_lengths, actor_losses, critic_losses
