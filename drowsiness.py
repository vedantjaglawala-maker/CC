# train_model.py
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("DATA_DROWSINESS - data.csv")

# Data Preprocessing
def preprocess_data(df):
    df.fillna(df.mean(), inplace=True)  # Handle missing values
    X = df.drop(columns=['is_fatigued'])  # Features (EEG signals)
    y = df['is_fatigued']  # Target (0 = Alert, 1 = Drowsy)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, "scaler.pkl")  # Save the scaler for later use
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)

X_train, X_test, y_train, y_test = preprocess_data(df)

# Build LSTM Model
def build_model(input_shape):
    model = keras.Sequential([
        layers.LSTM(64, return_sequences=True, input_shape=input_shape),
        layers.LSTM(32, return_sequences=False),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Train model
model = build_model((X_train.shape[1], 1))
model.fit(np.expand_dims(X_train, axis=-1), y_train, epochs=10,
          validation_data=(np.expand_dims(X_test, axis=-1), y_test))
model.save("drowsiness_model.h5")  # Save the trained model
