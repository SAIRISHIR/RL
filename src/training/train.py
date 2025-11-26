import mlflow
import numpy as np
from pathlib import Path
import sys
import os
sys.path.append(str(Path(__file__).parent.parent))

from utils.data_loader import MarketDataLoader
from environments.trading_env import TradingEnv
from agents.ppo_agent import PPOTradingAgent
from agents.dqn_agent import DQNTradingAgent
from agents.a2c_agent import A2CTradingAgent

def train_all_agents():
    """Train all three agents and compare"""

    os.makedirs('models', exist_ok=True)
    os.makedirs('mlruns', exist_ok=True)

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("multiagent-trading")

    print("\n" + "="*80)
    print("STARTING MULTI-AGENT RL TRAINING")
    print("="*80 + "\n")

    loader = MarketDataLoader()
    market_data = loader.download_data()

    # Multi-stock env for PPO/A2C
    env_multi = TradingEnv(market_data)
    # Single-stock env for DQN
    single_stock = list(market_data.keys())[0]
    dqn_data = {single_stock: market_data[single_stock]}
    env_dqn = TradingEnv(dqn_data)

    agents = [
        PPOTradingAgent(env_multi, "PPO_Trader"),
        DQNTradingAgent(env_dqn, "DQN_Trader"),
        A2CTradingAgent(env_multi, "A2C_Trader")
    ]

    results = {}

    for agent in agents:
        with mlflow.start_run(run_name=agent.name):
            mlflow.log_param("agent_type", agent.name)
            mlflow.log_param("initial_balance", agent.env.envs[0].initial_balance)
            mlflow.log_param("n_stocks", agent.env.envs[0].n_stocks)

            print(f"\n{'='*50}")
            print(f"Training {agent.name}")
            print(f"{'='*50}\n")

            agent.train(total_timesteps=50000)

            # Evaluate
            obs = agent.env.reset()
            total_reward = 0
            done = False

            while not done:
                action = agent.predict(obs)
                obs, reward, done, info = agent.env.step(action)
                total_reward += reward

            final_worth = agent.env.envs[0].net_worth
            roi = ((final_worth - agent.env.envs[0].initial_balance) / agent.env.envs[0].initial_balance) * 100

            mlflow.log_metric("final_net_worth", final_worth)
            mlflow.log_metric("roi_percent", roi)
            mlflow.log_metric("total_reward", total_reward)
            mlflow.log_metric("num_trades", len(agent.env.envs[0].trades))

            model_path = f"models/{agent.name}.zip"
            agent.save(model_path)
            mlflow.log_artifact(model_path)

            results[agent.name] = {
                'final_worth': final_worth,
                'roi': roi,
                'reward': total_reward
            }

            print(f"\n✅ {agent.name} Results:")
            print(f"   Final Net Worth: ${final_worth:.2f}")
            print(f"   ROI: {roi:.2f}%")
            print(f"   Total Reward: {float(total_reward):.4f}")


    print(f"\n{'='*50}")
    print("AGENT COMPARISON")
    print(f"{'='*50}")
    for name, metrics in results.items():
        print(f"{name:15} | ROI: {metrics['roi']:7.2f}% | Worth: ${metrics['final_worth']:10,.2f}")

    return results

if __name__ == "__main__":
    train_all_agents()
