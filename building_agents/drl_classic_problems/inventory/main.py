import numpy as np
from environments import MultiEchelonSupplyChainEnv, PortfolioManagementEnv
from agents import DiscretizedQLearningAgent, DQNAgent
from train import train_tabular_agent, train_dqn_agent

def main():
    """
    Central pipeline execution orchestrator that initiates supply chain optimization setups.
    """
    print("Initializing Pipeline and Environments with complete docstrings...")
    supply_chain_env = MultiEchelonSupplyChainEnv()

    print("\n Running Tabular Q-Learning ")
    tabular_agent = DiscretizedQLearningAgent()
    tab_rewards = train_tabular_agent(supply_chain_env, tabular_agent, episodes=50)
    print(f"Tabular training run finished. Last 10 Average Reward: {np.mean(tab_rewards[-10:]):.2f}")

    print("\n Running Continuous DQN ")
    dqn_agent = DQNAgent(state_dim=8)
    dqn_rewards = train_dqn_agent(supply_chain_env, dqn_agent, episodes=30)
    print(f"DQN training run finished. Last 10 Average Reward: {np.mean(dqn_rewards[-10:]):.2f}")

    print("\nPipeline execution successfully complete!")

if __name__ == '__main__':
    main()
