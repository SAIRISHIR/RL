import numpy as np
import pandas as pd

class MarketSimulator:
    """Advanced market simulation with realistic dynamics"""
    
    def __init__(self, initial_price=100, volatility=0.02):
        self.initial_price = initial_price
        self.volatility = volatility
        self.current_price = initial_price
    
    def simulate_price_movement(self, steps=252):
        """Simulate realistic stock price movements using Geometric Brownian Motion"""
        prices = [self.initial_price]
        
        for _ in range(steps):
            drift = 0.0005
            shock = np.random.normal(0, self.volatility)
            price_change = prices[-1] * (drift + shock)
            new_price = max(prices[-1] + price_change, 1)
            prices.append(new_price)
        
        return np.array(prices)
    
    def add_volume(self, prices):
        """Generate realistic volume based on price movements"""
        price_changes = np.diff(prices, prepend=prices)
        base_volume = 1e6
        volume = base_volume * (1 + np.abs(price_changes) * 10)
        return volume
