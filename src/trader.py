# src/trader.py

def make_trading_decision(predicted_price, current_price):

    if predicted_price > current_price * 1.01: # Predict a rise of more than 1%
        return "BUY", "Predicted significant upward movement."
    elif predicted_price < current_price * 0.99: # Predict a drop of more than 1%
        return "SELL", "Predicted significant downward movement."
    else:
        return "HOLD", "Market expected to be stable."