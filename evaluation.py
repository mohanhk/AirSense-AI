
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
GRAPH_DIR = BASE_DIR / "graphs"

GRAPH_DIR.mkdir(exist_ok=True)

# Load processed data
data = np.load(MODEL_DIR / "processed_data.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# Load trained model
model = load_model(
    MODEL_DIR / "air_quality_model.keras"
)

# Load target scaler
y_scaler = joblib.load(
    MODEL_DIR / "y_scaler.pkl"
)

# Predict AQI
predictions = model.predict(X_test, verbose=1)

# Convert to original AQI values
actual = y_scaler.inverse_transform(
    y_test.reshape(-1, 1)
)

predicted = y_scaler.inverse_transform(
    predictions.reshape(-1, 1)
)

# Evaluation metrics
mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = np.sqrt(mse)
r2 = r2_score(actual, predicted)

print("\nMODEL EVALUATION RESULTS")
print("-----------------------------")
print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Graph 1: Actual vs Predicted AQI
plt.figure(figsize=(12, 6))

plt.plot(actual[:200], label="Actual AQI")
plt.plot(predicted[:200], label="Predicted AQI")

plt.title("Actual vs Predicted AQI")
plt.xlabel("Test Samples")
plt.ylabel("AQI")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()

# Load training history
history = joblib.load(
    MODEL_DIR / "training_history.pkl"
)

# Graph 2: Training and Validation Loss
plt.figure(figsize=(10, 6))

plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.title("GRU Model Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "training_loss.png",
    dpi=300
)

plt.close()

# Graph 3: Actual vs Predicted Scatter Plot
plt.figure(figsize=(8, 6))

plt.scatter(actual, predicted, alpha=0.3)

minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--"
)

plt.title("Actual vs Predicted AQI Scatter Plot")
plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "prediction_scatter.png",
    dpi=300
)

plt.close()

print("\nEvaluation completed successfully!")
print("All graphs saved in the graphs folder.")
