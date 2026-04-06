from src.data_handler import fetch_stock_data, preprocess_sequences
from src.model_factory import build_hybrid_model
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import numpy as np
import os

# --- Configuration ---
TICKER = 'AAPL' 
START_DATE = '2015-01-01'
END_DATE = '2025-12-31'
LOOK_BACK = 60 

def run_hybrid_training():
    print(f"--- Starting Hybrid CNN-LSTM Training for {TICKER} ---")
    
    # 1. Fetch and Preprocess Numerical Data
    stock_df = fetch_stock_data(TICKER, START_DATE, END_DATE)
    X, y, scaler = preprocess_sequences(stock_df, LOOK_BACK)
    
    # 2. Prepare Training/Test Split (80/20)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    
    sent_train = np.zeros((len(X_train), 1))
    sent_test = np.zeros((len(X_test), 1))

    #model building
    model = build_hybrid_model(LOOK_BACK)
    
    # 5. Train the Model
    print("Fitting Hybrid CNN-LSTM model...")
    model.fit([X_train, sent_train], y_train, batch_size=32, epochs=10, verbose=1)
    
    os.makedirs("models", exist_ok=True)
    model.save("models/hybrid_stock_model.h5")
    print("Model saved to models/hybrid_stock_model.h5")

    print("\n--- Model Evaluation Results ---")
    
 
    predictions_scaled = model.predict([X_test, sent_test])
    

    predictions = scaler.inverse_transform(predictions_scaled)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    # Calculate Metrics
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mape = mean_absolute_percentage_error(actual, predictions)
    r2 = r2_score(actual, predictions)
    accuracy_percentage = 100 - (mape * 100)

    print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.4f}")
    print(f"R2 Score (Trend Accuracy): {r2:.4f}")
    print(f"Calculated 'Accuracy': {accuracy_percentage:.2f}%")

if __name__ == '__main__':
    run_hybrid_training()