from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

class PPOTradingAgent:
    """PPO agent for trading - GPU accelerated"""
    
    def __init__(self, env, name="PPO_Trader"):
        self.name = name
        self.env = DummyVecEnv([lambda: env])
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"🎮 Using device: {device}")
        
        policy_kwargs = dict(
            net_arch=[dict(pi=[128, 128], vf=[128, 128])]
        )
        
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs=policy_kwargs,
            device=device,
            verbose=1
        )
    
    def train(self, total_timesteps=50000):
        """Train the agent"""
        print(f"🚀 Training {self.name}...")
        self.model.learn(total_timesteps=total_timesteps)
        return self
    
    def predict(self, observation):
        """Make trading decision"""
        action, _ = self.model.predict(observation, deterministic=True)
        return action
    
    def save(self, path):
        self.model.save(path)
    
    def load(self, path):
        self.model = PPO.load(path, env=self.env)
