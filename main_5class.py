import pandas as pd
import numpy as np

from src.feature_engineering import create_features
from src.train_model import train_model
from src.evaluate_model import evaluate

print("=" * 60)
print("  IoMT 3-Class Anomaly Classification")
print("=" * 60)

# LOAD DATA
data = pd.read_csv("data/expanded_dataset.csv")
print("Dataset shape:", data.shape)

# FEATURES
data = create_features(data)

# TRAIN
model, X_test, y_test, X_train = train_model(data)

# PREDICT
y_pred = model.predict(X_test)

# EVALUATE
acc, f1 = evaluate(y_test, y_pred)

print("\n FINAL RESULTS")
print(f"Accuracy: {acc:.4f}")
print(f"F1 Score: {f1:.4f}")