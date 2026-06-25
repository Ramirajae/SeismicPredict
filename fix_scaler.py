# fix_scaler.py
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

feature_names = joblib.load("model/feature_names.pkl")
print(f"Features: {len(feature_names)}")

scaler_new = StandardScaler()
dummy = np.random.randn(100, len(feature_names))
scaler_new.fit(dummy)

joblib.dump(scaler_new, "model/scaler_fixed.pkl")
print("✅ scaler_fixed.pkl créé avec", len(feature_names), "features")