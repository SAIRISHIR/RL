import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


class TradingEnv(gym.Env):
    """Multi-agent stock trading environment"""
    metadata = {'render_modes': ['human']}
    
    def __init__(self, data, initial_balance=10000, max_steps=252):
        super().__init__()
        self.data = data
        self.n_stocks = len(data)
        self.initial_balance = initial_balance
        self.max_steps = max_steps

        # Action space:
        # - Single stock (DQN): Discrete(3) -> {0: hold, 1: buy, 2: sell}
        # - Multi stock (PPO/A2C): MultiDiscrete([3]*N)
        if self.n_stocks == 1:
            self.action_space = spaces.Discrete(3)
        else:
            self.action_space = spaces.MultiDiscrete([3] * self.n_stocks)
        
        # Observation space: (n_stocks * 7 features) + n_stocks holdings + 1 balance
        obs_dim = self.n_stocks * 7 + self.n_stocks + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Internal state
        self._precompute_data_list()
        self.reset()
    
    def _precompute_data_list(self):
        """Cache list view of self.data values for indexing speed and determinism."""
        # Maintain deterministic stock order across runs
        self._stocks = list(self.data.keys())
        self._data_list = [self.data[k] for k in self._stocks]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = float(self.initial_balance)
        self.holdings = np.zeros(self.n_stocks, dtype=np.float32)
        self.net_worth = float(self.initial_balance)
        self.trades = []
        return self._get_observation(), {}

    def _get_observation(self):
        """Get current state vector."""
        market_features = []
        for stock_df in self._data_list:
            # handle boundary just in case
            idx = min(self.current_step, len(stock_df) - 1)
            row = stock_df.iloc[idx]
            features = [
                float(row['Close']) / 1000.0,
                float(row['Volume']) / 1e9,
                float(row.get('volume_adi', 0.0)) / 1e6,
                float(row.get('momentum_rsi', 50.0)) / 100.0,
                float(row.get('trend_macd', 0.0)),
                float(row.get('volatility_bbh', 0.0)) / 1000.0,
                float(row.get('volatility_bbl', 0.0)) / 1000.0,
            ]
            market_features.extend(features)

        portfolio = list(self.holdings.astype(np.float32)) + [self.balance / float(self.initial_balance)]
        obs = np.array(market_features + portfolio, dtype=np.float32)
        return obs

    def _normalize_action(self, action):
        """
        Normalize incoming action into a list for unified handling:
        - If single stock and action is scalar/0-d array -> [int(action)]
        - If already iterable, flatten to 1-D list
        """
        if self.n_stocks == 1:
            # DQN/single-stock may pass numpy scalar or python int
            if np.isscalar(action):
                return [int(action)]
            arr = np.array(action)
            if arr.ndim == 0:
                return [int(arr)]
            return arr.reshape(-1).astype(int).tolist()
        else:
            # Multi-stock: expect array-like of shape (n_stocks,)
            arr = np.array(action)
            if arr.ndim == 0:
                # Unexpected, but protect against it
                arr = np.repeat(int(arr), self.n_stocks)
            return arr.reshape(-1).astype(int).tolist()

    def step(self, action):
        """Execute action and return next state."""
        # Normalize action
        action_list = self._normalize_action(action)

        current_prices = self._get_current_prices()

        for i, act in enumerate(action_list):
            if act == 1:  # Buy
                # Buy with 10% of current balance
                if current_prices[i] > 0:
                    spend = self.balance * 0.1
                    shares_to_buy = spend / current_prices[i]
                    if spend <= self.balance and shares_to_buy > 0:
                        self.holdings[i] += shares_to_buy
                        self.balance -= spend
                        self.trades.append(('buy', i, float(shares_to_buy), float(current_prices[i])))

            elif act == 2:  # Sell
                if self.holdings[i] > 0:
                    shares_to_sell = self.holdings[i] * 0.5  # Sell 50% of current holdings
                    revenue = shares_to_sell * current_prices[i]
                    self.holdings[i] -= shares_to_sell
                    self.balance += revenue
                    self.trades.append(('sell', i, float(shares_to_sell), float(current_prices[i])))

        # Recompute net worth and reward
        portfolio_value = float(np.sum(self.holdings * current_prices))
        new_net_worth = self.balance + portfolio_value
        reward = (new_net_worth - self.net_worth) / float(self.initial_balance)
        self.net_worth = new_net_worth

        # Advance time
        self.current_step += 1
        terminated = self.current_step >= min(self.max_steps, self._max_available_steps())
        truncated = False

        return self._get_observation(), float(reward), bool(terminated), bool(truncated), {}

    def _max_available_steps(self):
        """Maximum steps allowed by shortest stock dataframe length."""
        return min(len(df) for df in self._data_list) - 1

    def _get_current_prices(self):
        """Get current stock prices as float array."""
        prices = []
        for stock_df in self._data_list:
            idx = min(self.current_step, len(stock_df) - 1)
            prices.append(float(stock_df.iloc[idx]['Close']))
        return np.array(prices, dtype=np.float32)

    def render(self):
        print(f"Step: {self.current_step}, Net Worth: ${self.net_worth:.2f}")
