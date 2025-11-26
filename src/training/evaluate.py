import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from utils.data_loader import MarketDataLoader
from environments.trading_env import TradingEnv
from agents.ppo_agent import PPOTradingAgent
from agents.dqn_agent import DQNTradingAgent
from agents.a2c_agent import A2CTradingAgent

def evaluate_agent(agent, env, num_episodes=5):
    """Evaluate agent performance over multiple episodes"""
    
    results = {
        'net_worths': [],
        'rois': [],
        'trades': [],
        'rewards': []
    }
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        net_worths = [env.net_worth]
        
        while not done:
            action = agent.predict(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            net_worths.append(env.net_worth)
        
        roi = ((env.net_worth - env.initial_balance) / env.initial_balance) * 100
        
        results['net_worths'].append(net_worths)
        results['rois'].append(roi)
        results['trades'].append(len(env.trades))
        results['rewards'].append(episode_reward)
    
    return results

def plot_comparison(results_dict):
    """Plot comparison of all agents"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    agents = list(results_dict.keys())
    rois = [np.mean(results_dict[agent]['rois']) for agent in agents]
    
    axes[0, 0].bar(agents, rois, color=['blue', 'green', 'red'])
    axes[0, 0].set_title('Average ROI by Agent')
    axes[0, 0].set_ylabel('ROI (%)')
    axes[0, 0].grid(True, alpha=0.3)
    
    for agent in agents:
        net_worths = results_dict[agent]['net_worths']
        axes[0, 1].plot(net_worths, label=agent, linewidth=2)
    
    axes[0, 1].set_title('Net Worth Evolution')
    axes[0, 1].set_xlabel('Step')
    axes[0, 1].set_ylabel('Net Worth ($)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    trades = [np.mean(results_dict[agent]['trades']) for agent in agents]
    axes[1, 0].bar(agents, trades, color=['blue', 'green', 'red'])
    axes[1, 0].set_title('Average Number of Trades')
    axes[1, 0].set_ylabel('Trades')
    axes[1, 0].grid(True, alpha=0.3)
    
    rewards = [np.mean(results_dict[agent]['rewards']) for agent in agents]
    axes[1, 1].bar(agents, rewards, color=['blue', 'green', 'red'])
    axes[1, 1].set_title('Average Total Reward')
    axes[1, 1].set_ylabel('Reward')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('evaluation_results.png', dpi=150)
    print("\n✅ Evaluation plots saved to evaluation_results.png")

if __name__ == "__main__":
    loader = MarketDataLoader()
    market_data = loader.download_data()
    env = TradingEnv(market_data)
    
    results = {}
    
    for agent_class, name in [(PPOTradingAgent, "PPO_Trader"),
                               (DQNTradingAgent, "DQN_Trader"),
                               (A2CTradingAgent, "A2C_Trader")]:
        agent = agent_class(env, name)
        agent.load(f"models/{name}.zip")
        results[name] = evaluate_agent(agent, env)
        print(f"✅ Evaluated {name}")
    
    plot_comparison(results)
