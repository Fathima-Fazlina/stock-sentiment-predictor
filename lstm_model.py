import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# ─────────────────────────────────────────
# 1. Load Preprocessed Data
# ─────────────────────────────────────────

def load_data():
    X_train = np.load("data/X_train.npy")
    X_test  = np.load("data/X_test.npy")
    y_train = np.load("data/y_train.npy")
    y_test  = np.load("data/y_test.npy")
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────
# 2. Build the LSTM Model
# ─────────────────────────────────────────

def build_model(input_shape):
    """
    Stacked LSTM:
      - 2 LSTM layers to capture short & long-term patterns
      - Dropout layers to prevent overfitting
      - Dense output layer for price prediction
    """
    model = Sequential([
        Input(shape=input_shape),

        # First LSTM layer — learns broad patterns
        LSTM(128, return_sequences=True),
        Dropout(0.2),

        # Second LSTM layer — learns finer patterns
        LSTM(64, return_sequences=False),
        Dropout(0.2),

        # Fully connected layers
        Dense(32, activation="relu"),
        Dense(1)   # single output: next day's Close price (normalized)
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mean_squared_error",
        metrics=["mae"]
    )

    model.summary()
    return model


# ─────────────────────────────────────────
# 3. Callbacks
# ─────────────────────────────────────────

def get_callbacks():
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,           # stop if no improvement for 10 epochs
        restore_best_weights=True,
        verbose=1
    )

    checkpoint = ModelCheckpoint(
        filepath="models/best_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,            # halve the learning rate when stuck
        patience=5,
        min_lr=1e-6,
        verbose=1
    )

    return [early_stop, checkpoint, reduce_lr]


# ─────────────────────────────────────────
# 4. Train
# ─────────────────────────────────────────

def train_model(model, X_train, y_train, epochs=100, batch_size=32):
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,   # 10% of training data used for validation
        callbacks=get_callbacks(),
        verbose=1
    )
    print("Training complete.")
    return history


# ─────────────────────────────────────────
# 5. Plot Training History
# ─────────────────────────────────────────

def plot_training(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Loss
    axes[0].plot(history.history["loss"],     label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Model Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # MAE
    axes[1].plot(history.history["mae"],     label="Train MAE")
    axes[1].plot(history.history["val_mae"], label="Val MAE")
    axes[1].set_title("Model MAE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("models/training_history.png", dpi=150)
    plt.show()
    print("Training plot saved to models/training_history.png")


# ─────────────────────────────────────────
# 6. Predict & Inverse Transform
# ─────────────────────────────────────────

def predict(model, X_test, scaler):
    """
    Run predictions and convert normalized values
    back to real stock prices using the saved scaler.
    """
    y_pred_scaled = model.predict(X_test)

    # Scaler was fit on 3 features: [Close, Volume, Sentiment]
    # We only need to inverse-transform the Close column (index 0)
    dummy = np.zeros((len(y_pred_scaled), 3))
    dummy[:, 0] = y_pred_scaled.flatten()
    y_pred_real = scaler.inverse_transform(dummy)[:, 0]

    return y_pred_real


def inverse_transform_actual(y_test, scaler):
    dummy = np.zeros((len(y_test), 3))
    dummy[:, 0] = y_test
    return scaler.inverse_transform(dummy)[:, 0]


# ─────────────────────────────────────────
# 7. Run it
# ─────────────────────────────────────────

if __name__ == "__main__":
    # Load data
    X_train, X_test, y_train, y_test = load_data()

    # input_shape = (timesteps, features) = (60, 3)
    input_shape = (X_train.shape[1], X_train.shape[2])

    # Build & train
    model = build_model(input_shape)
    history = train_model(model, X_train, y_train, epochs=100, batch_size=32)

    # Plot training curves
    plot_training(history)

    # Load best saved model
    best_model = load_model("models/best_model.keras")
    print("Best model loaded.")

    # Load scaler
    scaler = joblib.load("models/scaler.pkl")

    # Predict on test set
    y_pred_real   = predict(best_model, X_test, scaler)
    y_actual_real = inverse_transform_actual(y_test, scaler)

    # Save predictions for evaluation in Phase 6
    results_df = pd.DataFrame({
        "Actual":    y_actual_real,
        "Predicted": y_pred_real
    })
    results_df.to_csv("data/predictions.csv", index=False)
    print("Predictions saved to data/predictions.csv")
    print(results_df.tail(10))