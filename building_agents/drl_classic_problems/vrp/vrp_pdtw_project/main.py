import sys
import os
# Add the module path to python systems directories to handle imports properly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.optim as optim
from environment import VRPPDTWEnv
from models import VRPPDTW_ActorCritic, HybridMasked_VRPPDTW_ActorCritic
from trainer import train_actor_critic
from benchmark import run_evaluation_benchmark, plot_dashboard

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Orchestrating VRP-PDTW pipeline on: {device}")

    # 1. Initialize environment
    num_pairs = 3
    env = VRPPDTWEnv(num_pairs=num_pairs)
    num_nodes = 2 * num_pairs + 1

    # 2. Train baseline Actor-Critic Agent
    print("--- Training Base Actor-Critic Model (100 episodes for speed) ---")
    model = VRPPDTW_ActorCritic(num_nodes=num_nodes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    _ = train_actor_critic(env, model, optimizer, device, num_episodes=100)

    # 3. Instantiate Hybrid Masked Model (sharing trained weights)
    print("\n--- Instantiating Hybrid Masked Agent ---")
    hybrid_model = HybridMasked_VRPPDTW_ActorCritic(num_nodes=num_nodes).to(device)
    hybrid_model.load_state_dict(model.state_dict())

    # 4. Run Benchmark on test instances
    print("\n--- Running comparative benchmark (30 seeds for fast verification) ---")
    seeds = list(range(1000, 1030))
    rl, hyb, cw = run_evaluation_benchmark(env, model, hybrid_model, device, seeds)

    # 5. Plot comparisons
    print("\n--- Generating Dashboard Plots ---")
    plot_dashboard(rl, hyb, cw)

if __name__ == "__main__":
    main()
