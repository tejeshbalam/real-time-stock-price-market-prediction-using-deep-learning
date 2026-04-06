# main_demo.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
from src.trader import make_trading_decision
import os

# --- Configuration ---
TICKER = 'AAPL'
LOOK_BACK = 60
MODEL_PATH = os.path.join("models", "stock_predictor_lstm.h5")
DATA_PATH = os.path.join("data", f"{TICKER}_data.csv")

def run_demo():
    """Loads the trained model and demonstrates its prediction capabilities."""
    print("--- Running Stock Prediction Demo ---")
    
    # 1. Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}. Please run train_pipeline.py first.")
        return
    model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
    
    # 2. Load and Prepare Data
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data not found at {DATA_PATH}. Please run train_pipeline.py first.")
        return
    df = pd.read_csv(DATA_PATH, index_col='Date', parse_dates=True)
    data = df.filter(['Close'])
    dataset = data.values
    
    # We need to scale the data using the SAME scaler from training
    # For simplicity in this demo, we'll fit a new scaler to the whole dataset
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)
    
    # Create the test set
    # Let's test on the last 200 days of data
    test_data = scaled_data[-200 - LOOK_BACK:, :]
    X_test, y_test = [], dataset[-200:, :]
    
    for i in range(LOOK_BACK, len(test_data)):
        X_test.append(test_data[i-LOOK_BACK:i, 0])
    X_test = np.array(X_test)
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    
    # 3. Make Predictions
    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions) # Un-scale the predictions
    
    # 4. Simulate Trading Decision for the very last day
    last_actual_price = y_test[-1][0]
    predicted_next_day_price = predictions[-1][0]
    
    decision, reason = make_trading_decision(predicted_next_day_price, last_actual_price)
    print("\n--- Automated Trading Signal ---")
    print(f"Last Closing Price: ${last_actual_price:.2f}")
    print(f"Predicted Price for Next Day: ${predicted_next_day_price:.2f}")
    print(f"Decision: **{decision}**")
    print(f"Reason: {reason}")
    print("---------------------------------")
    
    # 5. Visualize the Results
    train = data[:-200]
    valid = data[-200:]
    valid['Predictions'] = predictions
    
    plt.figure(figsize=(16,8))
    plt.title(f'Model Prediction for {TICKER}')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Close Price USD ($)', fontsize=18)
    plt.plot(train['Close'])
    plt.plot(valid[['Close', 'Predictions']])
    plt.legend(['Train', 'Actual', 'Predictions'], loc='lower right')
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    run_demo()