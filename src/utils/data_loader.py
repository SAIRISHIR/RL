import yfinance as yf
import pandas as pd
import numpy as np
from ta import add_all_ta_features
from datetime import datetime, timedelta

class MarketDataLoader:
    """Free stock data from Yahoo Finance"""
    
    def __init__(self, tickers=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']):
        self.tickers = tickers
    
    def download_data(self, start_date=None, end_date=None):
        """Download historical stock data"""
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        print(f"📊 Downloading data for {self.tickers}...")
        data = yf.download(self.tickers, start=start_date, end=end_date, group_by='ticker')
        
        # Add technical indicators
        processed_data = {}
        for ticker in self.tickers:
            df = data[ticker].copy()
            df = add_all_ta_features(
                df, open="Open", high="High", low="Low", 
                close="Close", volume="Volume", fillna=True
            )
            processed_data[ticker] = df
        
        print(f"✅ Downloaded {len(data)} days of data")
        return processed_data
    
    def get_features(self, data, ticker):
        """Extract features for RL"""
        df = data[ticker]
        features = [
            'Close', 'Volume',
            'volume_adi', 'momentum_rsi', 'trend_macd',
            'volatility_bbh', 'volatility_bbl'
        ]
        return df[features].values
