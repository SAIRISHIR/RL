import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sys
from pathlib import Path
import os

# Ensure src/ is in the path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from utils.data_loader import MarketDataLoader
from environments.trading_env import TradingEnv
from agents.ppo_agent import PPOTradingAgent
from agents.dqn_agent import DQNTradingAgent
from agents.a2c_agent import A2CTradingAgent

st.set_page_config(page_title="RL Trading Dashboard", layout="wide")

st.title("🤖 Multi-Agent RL Trading System")
st.markdown("*Reinforcement Learning agents competing in stock market simulation*")

# Sidebar
st.sidebar.header("Controls")
agent_choice = st.sidebar.selectbox(
    "Select Agent",
    ["PPO_Trader", "DQN_Trader", "A2C_Trader"]
)

# Check models exist
models_exist = all([
    os.path.exists("models/PPO_Trader.zip"),
    os.path.exists("models/DQN_Trader.zip"),
    os.path.exists("models/A2C_Trader.zip")
])

if not models_exist:
    st.warning("⚠️ Models not found! Please train the agents first by running: `make train`")
    st.stop()

if st.sidebar.button("🚀 Run Simulation"):
    with st.spinner("Loading data and agent..."):
        # 1) Load data
        loader = MarketDataLoader()
        market_data = loader.download_data()

        # 2) Build environments
        # Multi-stock env (PPO, A2C)
        env_multi = TradingEnv(market_data)

        # Single-stock env (DQN)
        single_stock = list(market_data.keys())[0]
        dqn_data = {single_stock: market_data[single_stock]}
        env_dqn = TradingEnv(dqn_data)

        # 3) Choose agent and bind to the correct env for reset/step
        if agent_choice == "PPO_Trader":
            agent = PPOTradingAgent(env_multi, "PPO_Trader")
            agent.load("models/PPO_Trader.zip")
            current_env = env_multi

        elif agent_choice == "DQN_Trader":
            agent = DQNTradingAgent(env_dqn, "DQN_Trader")
            agent.load("models/DQN_Trader.zip")
            current_env = env_dqn

        else:  # A2C
            agent = A2CTradingAgent(env_multi, "A2C_Trader")
            agent.load("models/A2C_Trader.zip")
            current_env = env_multi

        # 4) Reset the correct env
        obs, _ = current_env.reset()
        net_worths = [current_env.net_worth]
        balances = [current_env.balance]
        actions_taken = []

        progress_bar = st.progress(0)

        done = False
        step = 0
        max_steps = current_env.max_steps

        # 5) Simulate
        while not done:
            action = agent.predict(obs)
            obs, reward, terminated, truncated, _ = current_env.step(action)
            done = terminated or truncated

            net_worths.append(current_env.net_worth)
            balances.append(current_env.balance)
            actions_taken.append(action)

            step += 1
            progress_bar.progress(step / max_steps)

        # 6) Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Initial Balance", f"${current_env.initial_balance:,.2f}")
        with col2:
            st.metric("Final Net Worth", f"${current_env.net_worth:,.2f}")
        with col3:
            roi = ((current_env.net_worth - current_env.initial_balance) / current_env.initial_balance) * 100
            st.metric("ROI", f"{roi:.2f}%", delta=f"{roi:.2f}%")
        with col4:
            st.metric("Total Trades", len(current_env.trades))

        # 7) Plot Net Worth Performance
        st.subheader("📈 Net Worth Performance")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=net_worths,
            mode='lines',
            name='Net Worth',
            line=dict(color='green', width=2)
        ))
        fig.add_trace(go.Scatter(
            y=balances,
            mode='lines',
            name='Cash Balance',
            line=dict(color='blue', width=1, dash='dash')
        ))
        fig.update_layout(
            title=f"{agent_choice} Performance Over Time",
            xaxis_title="Trading Day",
            yaxis_title="Value ($)",
            height=400,
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)

        # 8) Trades table
        st.subheader("📊 Recent Trades")
        if current_env.trades:
            trades_df = pd.DataFrame(current_env.trades, columns=['Type', 'Stock_ID', 'Shares', 'Price'])
            trades_df['Total_Value'] = trades_df['Shares'] * trades_df['Price']
            st.dataframe(trades_df.tail(20), use_container_width=True)
        else:
            st.info("No trades executed during this simulation")

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info(
    """
    This dashboard visualizes multi-agent RL trading strategies. 
    Agents are trained using:
    - **PPO** (Proximal Policy Optimization)
    - **DQN** (Deep Q-Network)
    - **A2C** (Advantage Actor-Critic)
    
    Each agent learns optimal trading strategies through 
    reinforcement learning on historical stock data.
    """
)

st.sidebar.markdown("### Tech Stack")
st.sidebar.code(
    """
    - PyTorch (GPU accelerated)
    - Stable-Baselines3
    - Gymnasium
    - Yahoo Finance API
    - MLflow
    - Streamlit
    """,
    language="python"
)
