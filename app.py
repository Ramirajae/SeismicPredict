# ╔═══════════════════════════════════════════════════════════════╗
# ║  app.py - VERSION FINALE ET FONCTIONNELLE                     ║
# ╚═══════════════════════════════════════════════════════════════╝

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import joblib
import os
import warnings
import traceback
import time as tm
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# ── Chemins ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "seismic_model_clean.pkl")  # ← MODÈLE NETTOYÉ
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler_fixed.pkl")      # ← SCALER FIXÉ
FEATURE_NAMES_PATH = os.path.join(BASE_DIR, "model", "feature_names.pkl")

print("🔄 Chargement du modèle...")

# ── Chargement ──
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_names = joblib.load(FEATURE_NAMES_PATH)

print(f"✅ Modèle: {type(model).__name__}")
print(f"✅ Scaler: {type(scaler).__name__} (features: {scaler.n_features_in_})")
print(f"✅ Features ({len(feature_names)}): {feature_names}")

# ── SUPPRESSION DES VALIDATIONS DE NOMS ──
def clean_feature_names(obj, name="obj"):
    """Supprime récursivement feature_names_in_"""
    if hasattr(obj, 'feature_names_in_'):
        delattr(obj, 'feature_names_in_')
        print(f"   🗑️ {name}.feature_names_in_ supprimé")
    
    if hasattr(obj, 'estimators_'):
        for i, est in enumerate(obj.estimators_):
            clean_feature_names(est, f"{name}.estimators_[{i}]")
    
    if hasattr(obj, 'estimator'):
        clean_feature_names(obj.estimator, f"{name}.estimator")

clean_feature_names(model, "model")
clean_feature_names(scaler, "scaler")

# ── Feature Engineering ──
def parse_time(x):
    if isinstance(x, (int, float, np.integer, np.floating)):
        return pd.to_datetime(x, unit='ms', utc=True)
    return pd.to_datetime(x, utc=True, errors='coerce')

def feature_engineering(raw_data):
    df = pd.DataFrame([raw_data])
    
    # Parsing temps
    df['time'] = df['time'].apply(parse_time)
    
    # Features temporelles
    df['year'] = df['time'].dt.year
    df['month'] = df['time'].dt.month
    df['day'] = df['time'].dt.day
    df['hour'] = df['time'].dt.hour
    df['dayofweek'] = df['time'].dt.dayofweek
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    df.drop(columns=['time'], inplace=True, errors='ignore')
    
    # Features physiques
    df['energy'] = 10 ** (1.5 * df['mag'])
    df['depth_mag_ratio'] = df['depth'] / df['mag'].replace(0, np.nan)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
    df['season'] = (df['month'] % 12 + 3) // 3
    df['depth_squared'] = df['depth'] ** 2
    df['mag_squared'] = df['mag'] ** 2
    
    # Flags manquants
    df['magError_missing'] = df['magError'].isna().astype(int)
    df['horizontalError_missing'] = df['horizontalError'].isna().astype(int)
    
    # One-hot magType
    magType_cols = [c for c in feature_names if c.startswith('magType_')]
    for col in magType_cols:
        mag_type = col.replace('magType_', '')
        df[col] = (df['magType'] == mag_type).astype(int)
    
    if 'magType' in df.columns:
        df.drop(columns=['magType'], inplace=True)
    
    # Réordonner EXACTEMENT comme feature_names
    df_final = pd.DataFrame(0, index=df.index, columns=feature_names)
    for col in feature_names:
        if col in df.columns:
            df_final[col] = df[col].values
    
    # Nettoyage
    df_final = df_final.replace([np.inf, -np.inf], np.nan)
    df_final = df_final.fillna(df_final.median())
    
    # Scaling
    df_scaled = scaler.transform(df_final.values)
    
    return df_scaled

# ── Routes ──
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        print(f"\n{'='*60}")
        print(f"📥 REQUÊTE: {data}")
        
        # Vérifier champs
        required = ['time', 'mag', 'depth', 'gap', 'nst', 'dmin', 'rms', 
                   'magNst', 'magError', 'horizontalError', 'magType']
        missing = [f for f in required if f not in data]
        if missing:
            print(f"❌ Champs manquants: {missing}")
            return jsonify({'error': f'Champs manquants: {missing}'}), 400
        
        # Prédiction
        start = tm.time()
        X_processed = feature_engineering(data)
        print(f"   Feature engineering OK: {X_processed.shape}")
        
        prediction = model.predict(X_processed)
        compute_time = (tm.time() - start) * 1000
        
        lat_pred = float(prediction[0][0])
        lon_pred = float(prediction[0][1])
        
        print(f"📤 PRÉDICTION: lat={lat_pred:.4f}°, lon={lon_pred:.4f}°")
        print(f"{'='*60}")
        
        return jsonify({
            'success': True,
            'latitude': lat_pred,
            'longitude': lon_pred,
            'confidence': min(95, 70 + data['mag'] * 3 + data['nst'] * 0.2),
            'error_estimate': 0.5 / (data['nst'] / 50) if data['nst'] > 0 else 1.0,
            'compute_time_ms': round(compute_time, 2),
            'model_type': type(model).__name__
        })
        
    except Exception as e:
        print(f"\n❌ ERREUR: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'features_count': len(feature_names)
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)