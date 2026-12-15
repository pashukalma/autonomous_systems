import torch
import torch.nn as nn
import numpy as np

def train_dqn_episode(env, agent):
    """
    Performs a single, complete episodic optimization sequence using the DQN agent on the TSP environment.
    
    Core Operations:
      1. Samples transitions and steps the agent through the active episode.
      2. Appends transitions to the replay buffer.
      3. Samples mini-batches to perform backpropagation on the active model network.
      4. Calculates the target loss with temporal-difference updates (Q-target value computations).
      5. Periodically synchronizes target network parameters and decays exploration epsilon.
    """
    obs = env.reset()
    done = False
    episode_reward = 0.0

    while not done:
        action = agent.act(obs)
        next_obs, reward, done, info = env.step(action)

        state_vec = agent.preprocess_state(obs)
        next_state_vec = agent.preprocess_state(next_obs)

        # Store state transitions
        agent.replay_buffer.push(state_vec, action, reward, next_state_vec, done)

        # Run optimization step if sufficient samples exist
        if len(agent.replay_buffer) >= agent.batch_size:
            states, actions, rewards, next_states, dones = agent.replay_buffer.sample(agent.batch_size)

            states_t = torch.FloatTensor(states)
            actions_t = torch.LongTensor(actions).unsqueeze(1)
            rewards_t = torch.FloatTensor(rewards).unsqueeze(1)
            next_states_t = torch.FloatTensor(next_states)
            dones_t = torch.FloatTensor(dones).unsqueeze(1)

            # Map predicted state-action Q-values
            current_q = agent.q_net(states_t).gather(1, actions_t)
            with torch.no_grad():
                max_next_q = agent.target_net(next_states_t).max(1)[0].unsqueeze(1)
                target_q = rewards_t + (1 - dones_t) * agent.gamma * max_next_q

            # Backpropagate TD loss
            loss = nn.MSELoss()(current_q, target_q)
            agent.optimizer.zero_grad()
            loss.backward()
            agent.optimizer.step()

            # Update target model parameters occasionally to lock performance stability
            agent.update_counter += 1
            if agent.update_counter % 10 == 0:
                agent.target_net.load_state_dict(agent.q_net.state_dict())

            # Decay greedy exploratory risk factors
            if agent.epsilon > agent.epsilon_min:
                agent.epsilon *= agent.epsilon_decay

        obs = next_obs
        episode_reward += reward

    return episode_reward
