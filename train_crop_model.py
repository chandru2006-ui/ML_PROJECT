import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle
import json
from pathlib import Path
from datetime import datetime

np.random.seed(42)
CSV_PATH = Path(r"C:\Users\user\Videos\MLproject\dataset\Crop_recommendation_new.csv")
MODELS_DIR = Path(r"C:\Users\user\Videos\MLproject\models")
MODELS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)
df = df.fillna(df.median(numeric_only=True))

feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
df['NPK_ratio'] = df['N'] + df['P'] + df['K']
df['temp_humidity_interaction'] = df['temperature'] * df['humidity']
df['nutrient_balance'] = (df['N'] + df['P'] + df['K']) / 3

feature_cols_extended = feature_cols + ['NPK_ratio', 'temp_humidity_interaction', 'nutrient_balance']
X = df[feature_cols_extended].values
y_labels = df['label'].astype(str).values

le_crop = LabelEncoder()
y = le_crop.fit_transform(y_labels)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols_extended)
dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols_extended)

num_classes = len(le_crop.classes_)
params = {
    'objective': 'multi:softprob',
    'num_class': num_classes,
    'max_depth': 8,
    'eta': 0.05,
    'min_child_weight': 3,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'gamma': 0.1,
    'lambda': 1,
    'alpha': 0.1,
    'eval_metric': ['mlogloss', 'merror'],
    'seed': 42,
    'tree_method': 'hist',
}
bst = xgb.train(
    params,
    dtrain,
    num_boost_round=1000,
    evals=[(dtrain, 'train'), (dval, 'validation')],
    early_stopping_rounds=50,
    verbose_eval=25
)

with open(MODELS_DIR / 'crop_xgb_model.pkl', 'wb') as f:
    pickle.dump(bst, f)
with open(MODELS_DIR / 'crop_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open(MODELS_DIR / 'crop_label_encoder.pkl', 'wb') as f:
    pickle.dump(le_crop, f)
with open(MODELS_DIR / 'crop_features.pkl', 'wb') as f:
    pickle.dump(feature_cols_extended, f)
print("Crop model and artifacts saved successfully in", MODELS_DIR)
