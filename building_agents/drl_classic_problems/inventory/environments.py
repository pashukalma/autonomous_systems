import numpy as np
import gymnasium as gym
from gymnasium import spaces

class MultiEchelonSupplyChainEnv(gym.Env):
    """
    A multi-echelon supply chain environment with backlogs.

    Dynamics:
    --------
    Contains 4 echelons (Retailer, Wholesaler, Distributor, Factory).
    At each timestep:
    1. Customer demand is sampled at the Retailer level.
    2. Unmet demand is backlogged, adding a penalty cost of $2.0 per unit.
    3. Echelon-to-echelon shipments are simulated based on orders and available inventory.
    4. Holding costs of $0.5 per unit are charged for remaining inventory.
    """
    def __init__(self, periods=30):
        super(MultiEchelonSupplyChainEnv, self).__init__()
        self.periods = periods
        self.current_period = 0
        self.num_echelons = 4
        # Actions correspond to reorder quantities for each echelon
        self.action_space = spaces.Box(low=0, high=100, shape=(self.num_echelons,), dtype=np.int32)
        # Observations correspond to [inventories, backlogs] for each echelon
        self.observation_space = spaces.Box(low=-1000, high=1000, shape=(self.num_echelons * 2,), dtype=np.int32)
        self.reset()

    def reset(self, seed=None, options=None):
        """Resets the state to default initial conditions."""
        super().reset(seed=seed)
        self.current_period = 0
        self.inventory = np.array([100, 150, 200, 250], dtype=np.int32)
        self.backlog = np.array([0, 0, 0, 0], dtype=np.int32)
        return np.concatenate([self.inventory, self.backlog]), {}

    def step(self, action):
        """Executes one transition step under ordering actions."""
        self.current_period += 1
        action = np.clip(action, 0, 100).astype(np.int32)
        demand = np.random.randint(10, 50)

        # Retailing logistics step
        total_demand = demand + self.backlog[0]
        if self.inventory[0] >= total_demand:
            self.inventory[0] -= total_demand
            self.backlog[0] = 0
        else:
            self.backlog[0] = total_demand - self.inventory[0]
            self.inventory[0] = 0

        # Upstream material flow simulation
        for i in range(1, self.num_echelons):
            shipment = min(self.inventory[i], action[i-1])
            self.inventory[i-1] += shipment
            self.inventory[i] -= shipment

        # Penalties calculation
        holding_cost = np.sum(self.inventory * 0.5)
        backlog_cost = np.sum(self.backlog * 2.0)
        reward = -(holding_cost + backlog_cost)
        terminated = self.current_period >= self.periods
        truncated = False
        return np.concatenate([self.inventory, self.backlog]), reward, terminated, truncated, {}

class MultiEchelonSupplyChainNoBacklogEnv(gym.Env):
    """
    A multi-echelon supply chain environment without backlogs (Lost Sales mode).

    Dynamics:
    --------
    Similar to MultiEchelonSupplyChainEnv, but unmet customer demand is permanently lost
    instead of backlogged. Lost sales incur a higher holding/penalty cost ($5.0 per unit).
    """
    def __init__(self, periods=30):
        super(MultiEchelonSupplyChainNoBacklogEnv, self).__init__()
        self.periods = periods
        self.current_period = 0
        self.num_echelons = 4
        self.action_space = spaces.Box(low=0, high=100, shape=(self.num_echelons,), dtype=np.int32)
        self.observation_space = spaces.Box(low=0, high=1000, shape=(self.num_echelons * 2,), dtype=np.int32)
        self.reset()

    def reset(self, seed=None, options=None):
        """Resets the state to default initial conditions."""
        super().reset(seed=seed)
        self.current_period = 0
        self.inventory = np.array([100, 150, 200, 250], dtype=np.int32)
        self.lost_sales = np.array([0, 0, 0, 0], dtype=np.int32)
        return np.concatenate([self.inventory, self.lost_sales]), {}

    def step(self, action):
        """Executes one transition step under ordering actions without backlogs."""
        self.current_period += 1
        action = np.clip(action, 0, 100).astype(np.int32)
        demand = np.random.randint(10, 50)
        self.lost_sales.fill(0)

        if self.inventory[0] >= demand:
            self.inventory[0] -= demand
        else:
            self.lost_sales[0] = demand - self.inventory[0]
            self.inventory[0] = 0

        for i in range(1, self.num_echelons):
            shipment = min(self.inventory[i], action[i-1])
            self.inventory[i-1] += shipment
            self.inventory[i] -= shipment

        holding_cost = np.sum(self.inventory * 0.5)
        lost_sales_cost = np.sum(self.lost_sales * 5.0)
        reward = -(holding_cost + lost_sales_cost)
        terminated = self.current_period >= self.periods
        truncated = False
        return np.concatenate([self.inventory, self.lost_sales]), reward, terminated, truncated, {}

class PortfolioManagementEnv(gym.Env):
    """
    A multi-period asset allocation/portfolio management environment.

    Dynamics:
    --------
    Determines optimal trading actions across multiple correlated or independent assets.
    Actions define target weights for assets. Rebalancing triggers transaction fees.
    """
    def __init__(self, num_assets=5, periods=30, transaction_cost_rate=0.001):
        super(PortfolioManagementEnv, self).__init__()
        self.num_assets = num_assets
        self.periods = periods
        self.transaction_cost_rate = transaction_cost_rate
        self.current_period = 0
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_assets,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=10000.0, shape=(self.num_assets * 2,), dtype=np.float32)
        self.reset()

    def reset(self, seed=None, options=None):
        """Resets the portfolio state."""
        super().reset(seed=seed)
        self.current_period = 0
        self.asset_prices = np.ones(self.num_assets, dtype=np.float32) * 100.0
        self.holdings = np.ones(self.num_assets, dtype=np.float32) * (1000.0 / self.num_assets)
        return np.concatenate([self.asset_prices, self.holdings]), {}

    def step(self, action):
        """Executes a sequential rebalancing and price calculation turn."""
        self.current_period += 1
        action = np.clip(action, 0.0, 1.0)
        action_sum = np.sum(action)
        target_weights = action / action_sum if action_sum > 0 else np.ones(self.num_assets) / self.num_assets

        total_value = np.sum(self.holdings)
        target_holdings = target_weights * total_value
        trades = np.abs(target_holdings - self.holdings)
        transaction_costs = np.sum(trades) * self.transaction_cost_rate

        self.holdings = target_holdings - (target_weights * transaction_costs)
        returns = np.random.normal(loc=0.0005, scale=0.02, size=self.num_assets)
        self.asset_prices *= (1.0 + returns)
        self.holdings *= (1.0 + returns)

        new_total_value = np.sum(self.holdings)
        reward = np.log(new_total_value / total_value) if total_value > 0 else 0.0
        terminated = self.current_period >= self.periods
        truncated = False
        return np.concatenate([self.asset_prices, self.holdings]), reward, terminated, truncated, {}
