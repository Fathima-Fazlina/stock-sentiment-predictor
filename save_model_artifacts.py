# Run this ONCE locally to verify your model files exist
import os

files = [
    "models/best_model.keras",
    "models/scaler.pkl",
    "data/predictions.csv"
]

for f in files:
    exists = os.path.exists(f)
    size   = os.path.getsize(f) / 1024 if exists else 0
    print(f"{'✅' if exists else '❌'} {f}  ({size:.1f} KB)")