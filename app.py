from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from tensorflow import keras
from PIL import Image
from werkzeug.utils import secure_filename

PROJECT_ROOT = r'C:\Users\user\Videos\MLproject'
MODELS_DIR = Path(PROJECT_ROOT) / 'models'
CSV_PATH = Path(r"C:\Users\user\Videos\MLproject\dataset\crop_yield_new.csv")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Load Models ---
soil_model = keras.models.load_model(str(MODELS_DIR / 'soil_model.keras'), compile=False)
with open(MODELS_DIR / 'soil_classes.pkl', 'rb') as f:
    soil_classes = pickle.load(f)

with open(MODELS_DIR / 'crop_xgb_model.pkl', 'rb') as f:
    crop_model = pickle.load(f)
with open(MODELS_DIR / 'crop_scaler.pkl', 'rb') as f:
    crop_scaler = pickle.load(f)
with open(MODELS_DIR / 'crop_label_encoder.pkl', 'rb') as f:
    crop_encoder = pickle.load(f)
with open(MODELS_DIR / 'crop_features.pkl', 'rb') as f:
    crop_features = pickle.load(f)

with open(MODELS_DIR / 'yield_xgb_model.pkl', 'rb') as f:
    yield_model = pickle.load(f)
with open(MODELS_DIR / 'yield_scaler.pkl', 'rb') as f:
    yield_scaler = pickle.load(f)
with open(MODELS_DIR / 'yield_encoders.pkl', 'rb') as f:
    yield_encoders = pickle.load(f)
with open(MODELS_DIR / 'yield_features.pkl', 'rb') as f:
    yield_features = pickle.load(f)

SOIL_NUTRIENTS = {
    'Alluvial soil': {'N': 45, 'P': 30, 'K': 35, 'ph': 6.8},
    'Black Soil':    {'N': 50, 'P': 35, 'K': 40, 'ph': 7.2},
    'Clay soil':     {'N': 40, 'P': 28, 'K': 32, 'ph': 7.0},
    'Red soil':      {'N': 35, 'P': 25, 'K': 30, 'ph': 6.5},
}

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- Extract unique season and state for dynamic form filling ---
yield_df = pd.read_csv(CSV_PATH)
seasons = sorted(list(set(str(x).lower() for x in yield_df['season'].unique())))
states = sorted(list(set(str(x) for x in yield_df['state'].unique())))
crops = sorted(list(set(str(x) for x in yield_df['crop'].unique())))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/get-metadata')
def get_metadata():
    return jsonify({
        'soil_types': soil_classes,
        'crop_types': crops,
        'seasons': seasons,
        'states': states,
    })

@app.route('/api/soil-predict', methods=['POST'])
def predict_soil():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file or missing'}), 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    img_size = 224
    img = Image.open(filepath).convert('RGB').resize((img_size, img_size))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = soil_model.predict(img_array, verbose=0)[0]
    predicted_idx = np.argmax(predictions)
    confidence = float(predictions[predicted_idx])
    soil_type = soil_classes[predicted_idx]
    nutrients = SOIL_NUTRIENTS.get(soil_type, {'N': 40, 'P': 30, 'K': 35, 'ph': 6.8})
    top3_idx = np.argsort(-predictions)[:3]
    top3 = [{'soil': soil_classes[idx], 'confidence': float(predictions[idx])} for idx in top3_idx]
    return jsonify({
        'success': True,
        'soil_type': soil_type,
        'confidence': confidence,
        'nutrients': nutrients,
        'image_path': filepath,
        'top3': top3
    })

@app.route('/api/crop-recommend', methods=['POST'])
def recommend_crop():
    try:
        data = request.get_json()
        N = float(data['N'])
        P = float(data['P'])
        K = float(data['K'])
        temperature = float(data['temperature'])
        humidity = float(data['humidity'])
        ph = float(data['ph'])
        rainfall = float(data['rainfall'])
        x = np.array([
            N, P, K, temperature, humidity, ph, rainfall,
            N+P+K, temperature*humidity, (N+P+K)/3
        ]).reshape(1, -1)
        x_scaled = crop_scaler.transform(x)
        import xgboost as xgb
        dtest = xgb.DMatrix(x_scaled, feature_names=crop_features)
        probs = crop_model.predict(dtest)
        idx = np.argmax(probs, axis=1)[0]
        crop_type = crop_encoder.inverse_transform([idx])[0]
        confidence = float(np.max(probs))
        top5_idx = np.argsort(-probs, axis=1)[0][:5]
        top5 = [{'crop': crop_encoder.inverse_transform([t])[0], 'confidence': float(probs[0][t])} for t in top5_idx]
        return jsonify({
            'success': True,
            'recommended_crop': crop_type,
            'confidence': confidence,
            'top5': top5,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/yield-predict', methods=['POST'])
def predict_yield():
    try:
        data = request.get_json()
        crop_name = data['crop_name']
        year = int(data['year'])
        season = str(data['season']).lower()
        state = str(data['state'])
        area = float(data['area'])
        production = float(data['production'])
        annual_rainfall = float(data['annual_rainfall'])
        fertilizer = float(data['fertilizer'])
        pesticide = float(data['pesticide'])
        enc = yield_encoders
        # Check for unseen labels
        if season not in enc['season'].classes_:
            return jsonify({'error': f"Season '{season}' was not in training data! Valid seasons: {list(enc['season'].classes_)}"}), 400
        if state not in enc['state'].classes_:
            return jsonify({'error': f"State '{state}' was not in training data! Valid states: {list(enc['state'].classes_)}"}), 400
        if crop_name not in enc['crop'].classes_:
            return jsonify({'error': f"Crop '{crop_name}' was not in training data! Valid crops: {list(enc['crop'].classes_)}"}), 400

        crop_enc = enc['crop'].transform([crop_name])[0]
        season_enc = enc['season'].transform([season])[0]
        state_enc = enc['state'].transform([state])[0]
        x = np.array([
            crop_enc, year, season_enc, state_enc,
            area, production, annual_rainfall, fertilizer, pesticide,
            production / (area + 1),
            annual_rainfall / (area + 1),
            fertilizer / (area + 1),
            pesticide / (area + 1),
            fertilizer + pesticide
        ]).reshape(1, -1)
        x_scaled = yield_scaler.transform(x)
        pred_yield = yield_model.predict(x_scaled)[0]
        pred_yield = float(pred_yield)  # <--- convert!
        total_production = float(round(pred_yield * area, 2))
        return jsonify({
            'success': True,
            'predicted_yield': round(pred_yield, 2),
            'total_production': total_production,
            'unit': 'tons/ha'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
