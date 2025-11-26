from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

class DQNTradingAgent:
    """DQN agent - alternative strategy"""
    
    def __init__(self, env, name="DQN_Trader"):
        self.name = name
        self.env = DummyVecEnv([lambda: env])
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        policy_kwargs = dict(net_arch=[128, 128])
        
        self.model = DQN(
            "MlpPolicy",
            self.env,
            learning_rate=1e-4,
            buffer_size=50000,
            learning_starts=1000,
            batch_size=32,
            tau=0.005,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=1000,
            policy_kwargs=policy_kwargs,
            device=device,
            verbose=1
        )
    
    def train(self, total_timesteps=50000):
        print(f"🚀 Training {self.name}...")
        self.model.learn(total_timesteps=total_timesteps)
        return self
    
    def predict(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return action
    
    def save(self, path):
        self.model.save(path)
    
    def load(self, path):
        self.model = DQN.load(path, env=self.env)
