from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Concatenate

def build_hybrid_model(look_back):
    # Numerical Branch (CNN for feature extraction + LSTM for memory)
    stock_in = Input(shape=(look_back, 1), name="stock_input")
    x = Conv1D(filters=64, kernel_size=3, activation='relu')(stock_in)
    x = MaxPooling1D(pool_size=2)(x)
    x = LSTM(50, return_sequences=True)(x)
    x = LSTM(50)(x)
    x = Dropout(0.2)(x)

    # Sentiment Branch
    sent_in = Input(shape=(1,), name="sentiment_input")
    y = Dense(16, activation='relu')(sent_in)

    # model  merging
    merged = Concatenate()([x, y])
    z = Dense(32, activation='relu')(merged)
    out = Dense(1)(z)

    model = Model(inputs=[stock_in, sent_in], outputs=out)
    model.compile(optimizer='adam', loss='mse')
    return model