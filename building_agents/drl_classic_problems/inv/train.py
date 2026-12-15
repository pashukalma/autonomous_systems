import numpy as np
import torch
import torch.nn as nn
import random
from models import device

def train_tabular_agent(env, agent, episodes=100):
    """
    Decoupled execution training loop for classical Tabular Q-learning Agents.
    """
    rewards_history = []
    for ep in range(episodes):
        obs, _ = env.reset()
        state_tuple = agent.discretize_state(obs)
        total_reward = 0
        done = False
        while not done:
            action_idx = agent.choose_action(state_tuple)
            action_vec = agent.get_action_vector(action_idx)
            next_obs, reward, terminated, truncated, _ = env.step(action_vec)
            done = terminated or truncated
            next_state_tuple = agent.discretize_state(next_obs)
            best_next_q = np.max(agent.q_table[next_state_tuple])

            # Classical temporal-difference update step
            agent.q_table[state_tuple][action_idx] += agent.lr * ( 
                reward + agent.discount * best_next_q - agent.q_table[state_tuple][action_idx]
            )
            state_tuple = next_state_tuple
            total_reward += reward
        agent.epsilon *= agent.epsilon_decay
        rewards_history.append(total_reward)
    return rewards_history

def train_dqn_agent(env, agent, episodes=50, batch_size=64):
    """
    Deep Q-Network learning transition loop with Replay Experience Buffer updates.
    """
    rewards_history = []
    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        while not done:
            action_idx = agent.choose_action(state)
            action_vec = agent.get_action_vector(action_idx)
            next_state, reward, terminated, truncated, _ = env.step(action_vec)
            done = terminated or truncated
            agent.memory.append((state, action_idx, reward, next_state, done))
            state = next_state
            total_reward += reward

            # Update parameters on sample batches
            if len(agent.memory) >= batch_size:
                batch = random.sample(agent.memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)
                states_t = torch.FloatTensor(np.array(states)).to(device)
                actions_t = torch.LongTensor(actions).to(device)
                rewards_t = torch.FloatTensor(rewards).to(device)
                next_states_t = torch.FloatTensor(np.array(next_states)).to(device)
                dones_t = torch.FloatTensor(dones).to(device)

                current_q = agent.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    max_next_q = agent.target_net(next_states_t).max(dim=1)[0]
                    target_q = rewards_t + (agent.gamma * max_next_q * (1 - dones_t))

                loss = nn.MSELoss()(current_q, target_q)
                agent.optimizer.zero_grad()
                loss.backward()
                agent.optimizer.step()
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
        if (ep + 1) % 5 == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
        rewards_history.append(total_reward)
    return rewards_history
