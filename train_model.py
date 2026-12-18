import numpy as np
import joblib
from pathlib import Path

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Project folders
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Load processed data
data = np.load(MODEL_DIR / "processed_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

# Build GRU model
model = Sequential([
    GRU(64, return_sequences=True,
        input_shape=(X_train.shape[1], X_train.shape[2])),

    Dropout(0.2),

    GRU(32),

    Dropout(0.2),

    Dense(16, activation="relu"),

    Dense(1)
])

# Compile model
model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

# Early stopping
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# Save best model
checkpoint = ModelCheckpoint(
    MODEL_DIR / "best_model.keras",
    monitor="val_loss",
    save_best_only=True
)

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

# Save final model
model.save(MODEL_DIR / "air_quality_model.keras")

# Evaluate model
test_loss, test_mae = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nModel training completed!")
print("Test Loss:", test_loss)
print("Test MAE:", test_mae)

# Save training history
joblib.dump(
    history.history,
    MODEL_DIR / "training_history.pkl"
)

print("Model saved successfully!")