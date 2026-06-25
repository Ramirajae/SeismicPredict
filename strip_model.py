#strip_model.py
import joblib
import pickle

# Charger
model = joblib.load("model/seismic_model.pkl")

# Sauvegarder avec pickle (plus bas niveau, sans les métadonnées sklearn)
with open("model/seismic_model_clean.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Modèle nettoyé sauvegardé")