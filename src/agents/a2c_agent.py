from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

class A2CTradingAgent:
    """A2C agent - fast training"""
    
    def __init__(self, env, name="A2C_Trader"):
        self.name = name
        self.env = DummyVecEnv([lambda: env])
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        policy_kwargs = dict(net_arch=[128, 128])
        
        self.model = A2C(
            "MlpPolicy",
            self.env,
            learning_rate=7e-4,
            n_steps=5,
            gamma=0.99,
            gae_lambda=1.0,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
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
        self.model = A2C.load(path, env=self.env)
