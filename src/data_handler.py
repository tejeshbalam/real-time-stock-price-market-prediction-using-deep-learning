import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def fetch_stock_data(ticker, start, end):
    """Fetches historical OHLCV data."""
    df = yf.download(ticker, start=start, end=end)
    return df

def preprocess_sequences(df, look_back=60):
    """Prepares 3D sequences for CNN-LSTM."""
    data = df[['Close']].values.astype(float)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, 0])
        y.append(scaled_data[i, 0])
        
    X = np.reshape(np.array(X), (len(X), look_back, 1))
    return X, np.array(y), scaler