import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "air_quality.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH, sep="\t")
df.columns = df.columns.str.strip()

# Required columns
features = ["PM2.5", "PM10", "Temperature", "Humidity"]
target = "AQI"

# Clean data
df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["date", "city"] + features + [target])
df = df.sort_values(["city", "date"])

# Create scalers
X_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

# Fit scalers only on training data
train_parts = []

for city, group in df.groupby("city"):
    split = int(len(group) * 0.8)
    if split > 7 and len(group) - split > 0:
        train_parts.append(group.iloc[:split])

if not train_parts:
    raise ValueError("Not enough data to create training sequences.")

train_data = pd.concat(train_parts)

X_scaler.fit(train_data[features])
y_scaler.fit(train_data[[target]])

X_train, y_train = [], []
X_test, y_test = [], []

# Create sequences separately for each city
SEQ_LENGTH = 7

for city, group in df.groupby("city"):

    split = int(len(group) * 0.8)

    if split <= SEQ_LENGTH or len(group) <= split:
        continue

    train = group.iloc[:split]
    test = group.iloc[split:]

    train_x = X_scaler.transform(train[features])
    train_y = y_scaler.transform(train[[target]])

    test_x = X_scaler.transform(test[features])
    test_y = y_scaler.transform(test[[target]])

    # Training sequences
    for i in range(SEQ_LENGTH, len(train)):
        X_train.append(train_x[i-SEQ_LENGTH:i])
        y_train.append(train_y[i])

    # Testing sequences
    combined_x = np.concatenate(
        [train_x[-SEQ_LENGTH:], test_x]
    )

    for i in range(SEQ_LENGTH, len(combined_x)):
        X_test.append(combined_x[i-SEQ_LENGTH:i])
        y_test.append(test_y[i-SEQ_LENGTH])

# Convert to NumPy arrays
X_train = np.array(X_train, dtype=np.float32)
X_test = np.array(X_test, dtype=np.float32)
y_train = np.array(y_train, dtype=np.float32)
y_test = np.array(y_test, dtype=np.float32)

# Save processed data and scalers
np.savez(
    MODEL_DIR / "processed_data.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

joblib.dump(X_scaler, MODEL_DIR / "X_scaler.pkl")
joblib.dump(y_scaler, MODEL_DIR / "y_scaler.pkl")

print("Data preprocessing completed!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training targets:", y_train.shape)
print("Testing targets:", y_test.shape)