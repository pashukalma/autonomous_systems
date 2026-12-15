import numpy as np
from knapsack_models import Item, knapsack, BinaryKnapsackChoiceEnv
from train_and_eval import ChoiceKnapsackQLearner, DQNAgent
from agent import BaselineKnapsackAgent

def run_pipeline():
    print("=========================================================")
    print("   CHOICE-BASED BINARY KNAPSACK ORCHESTRATOR (MAIN.PY)   ")
    print("=========================================================\n")

    weights = [2, 4, 3, 5, 1]
    values = [15, 30, 20, 25, 10]
    max_cap = 8
    items = [Item(f"item_{i}", w, v) for i, (w, v) in enumerate(zip(weights, values))]

    print(" 1. Classical Solvers ")
    dp_sol = knapsack(items, max_cap)
    print(f"Optimal DP Sol Value: {sum(item.value for item in dp_sol)} (Selected: {[item.name for item in dp_sol]})\n")

    print(" 2. Random Baseline Simulation ")
    env = BinaryKnapsackChoiceEnv(weights, values, max_cap)
    baseline_agent = BaselineKnapsackAgent(num_items=len(weights))
    baseline_rewards = []
    for _ in range(50):
        env.reset()
        done = False
        total_r = 0.0
        while not done:
            mask = list(env.selected_mask)
            action = baseline_agent.choose_action(mask)
            _, reward, done, info = env.step(action)
            total_r += reward
        baseline_rewards.append(total_r)
    print(f"Baseline Average Reward (50 episodes): {np.mean(baseline_rewards):.2f}\n")

    print(" 3. Tabular Q-Learning Agent ")
    q_agent = ChoiceKnapsackQLearner(num_items=len(weights))
    for ep in range(300):
        state = env.reset()
        curr_w = state[3]
        done = False
        while not done:
            mask = list(env.selected_mask)
            action = q_agent.choose_action(curr_w, mask)
            next_state, reward, done, _ = env.step(action)
            q_agent.learn(curr_w, mask, action, reward, next_state[3], list(env.selected_mask), done)
            curr_w = next_state[3]
        q_agent.decay_exploration()

    env.reset()
    curr_w = 0.0
    q_agent.epsilon = 0.0
    done = False
    while not done:
        mask = list(env.selected_mask)
        action = q_agent.choose_action(curr_w, mask)
        next_state, reward, done, info = env.step(action)
        curr_w = next_state[3]
    print(f"Evaluated Q-Learning Agent Score: {info.get('total_value', 0.0)}\n")

    print(" 4. Deep Q-Network Agent ")
    state_size = 1 + len(weights)
    dqn_agent = DQNAgent(num_items=len(weights), state_size=state_size)
    for ep in range(80):
        state = env.reset()
        curr_w = state[3]
        done = False
        while not done:
            mask = list(env.selected_mask)
            state_vec = dqn_agent.get_flat_state(curr_w, max_cap, mask)
            action = dqn_agent.choose_action(curr_w, max_cap, mask)
            next_state, reward, done, _ = env.step(action)
            next_state_vec = dqn_agent.get_flat_state(next_state[3], max_cap, list(env.selected_mask))
            dqn_agent.remember(state_vec, action, reward, next_state_vec, done)
            curr_w = next_state[3]
        dqn_agent.replay(32)

    env.reset()
    curr_w = 0.0
    dqn_agent.epsilon = 0.0
    done = False
    while not done:
        mask = list(env.selected_mask)
        action = dqn_agent.choose_action(curr_w, max_cap, mask)
        next_state, reward, done, info = env.step(action)
        curr_w = next_state[3]
    print(f"Evaluated DQN Agent Score: {info.get('total_value', 0.0)}\n")
    print("=========================================================")
    print("               Pipeline Run Complete                    ")
    print("=========================================================")

if __name__ == '__main__':
    run_pipeline()
