import numpy as np
from env import TSPEnv
from models import DQNAgent
from training import train_dqn_episode
from heuristics import nearest_neighbor_tsp, two_opt_tsp

def main():
    """
    Central Orchestration Pipeline:
      1. Builds a 10-city Traveling Salesperson Problem configuration.
      2. Executes classical baseline heuristics (Nearest Neighbor and 2-opt) for performance scaling.
      3. Trains the action-masked DQNAgent over 250 reinforcement learning episodes.
      4. Runs a pure evaluation tour of the trained agent and outputs comparison metrics.
    """
    np.random.seed(42)
    print("Initializing Modular TSP Environment with 10 cities...")
    env = TSPEnv(num_cities=10)

    # 1. Classical Heuristic Benchmarks
    nn_path, nn_cost = nearest_neighbor_tsp(0, env.dist_matrix)
    two_opt_path, two_opt_cost = two_opt_tsp(nn_path, env.dist_matrix)
    print(f"[Heuristics] Nearest Neighbor Distance: {nn_cost:.2f}")
    print(f"[Heuristics] 2-opt Refined Distance: {two_opt_cost:.2f}")

    # 2. Reinforcement Learning Optimization
    agent = DQNAgent(num_cities=10)
    num_episodes = 250
    print(f"Training DQN Agent for {num_episodes} episodes...")

    for ep in range(num_episodes):
        reward = train_dqn_episode(env, agent)
        if (ep + 1) % 50 == 0:
            print(f"  Episode {ep+1:03d}/{num_episodes} completed.")

    # 3. Final Agent Evaluation
    obs = env.reset()
    done = False
    while not done:
        action = agent.act(obs, evaluate=True)
        obs, _, done, info = env.step(action)
     print(f"[DQN Agent] Completed Tour Distance: {info.get(total_tour_distance, -1.0)}")
if __name__ == "__main__":
    main()       

