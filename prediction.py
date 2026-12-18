import numpy as np
import joblib
from pathlib import Path
from tensorflow.keras.models import load_model

# Project folders
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Load trained GRU model
model = load_model(MODEL_DIR / "air_quality_model.keras")

# Load feature and target scalers
X_scaler = joblib.load(MODEL_DIR / "X_scaler.pkl")
y_scaler = joblib.load(MODEL_DIR / "y_scaler.pkl")


def predict_aqi(pm25, pm10, temperature, humidity):

    # Prepare input data
    input_data = np.array([[
        pm25,
        pm10,
        temperature,
        humidity
    ]], dtype=float)

    # Scale input
    scaled_input = X_scaler.transform(input_data)

    # Repeat input for 7 time steps
    sequence = np.repeat(
        scaled_input.reshape(1, 1, 4),
        7,
        axis=1
    )

    # Predict AQI
    prediction = model.predict(sequence, verbose=0)

    # Convert prediction to original AQI scale
    predicted_aqi = y_scaler.inverse_transform(prediction)

    return float(predicted_aqi[0][0])


if __name__ == "__main__":

    print("AIR QUALITY PREDICTION SYSTEM")
    print("-----------------------------")

    pm25 = float(input("Enter PM2.5: "))
    pm10 = float(input("Enter PM10: "))
    temperature = float(input("Enter Temperature: "))
    humidity = float(input("Enter Humidity: "))

    result = predict_aqi(
        pm25,
        pm10,
        temperature,
        humidity
    )

    print("\nPredicted AQI:", round(result, 2))