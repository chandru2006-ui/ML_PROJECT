import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
from pathlib import Path

CSV_PATH = Path(r"C:\Users\user\Videos\MLproject\dataset\crop_yield_new.csv")
MODELS_DIR = Path(r"C:\Users\user\Videos\MLproject\models")
MODELS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)
df.columns = [col.strip().lower() for col in df.columns]

cat_cols = ['crop', 'season', 'state']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

df['productivity'] = df['production'] / (df['area'] + 1)
df['rainfall_per_area'] = df['annual_rainfall'] / (df['area'] + 1)
df['fertilizer_per_area'] = df['fertilizer'] / (df['area'] + 1)
df['pesticide_per_area'] = df['pesticide'] / (df['area'] + 1)
df['total_inputs'] = df['fertilizer'] + df['pesticide']

feature_cols = [
    'crop', 'crop_year', 'season', 'state', 'area', 'production',
    'annual_rainfall', 'fertilizer', 'pesticide',
    'productivity', 'rainfall_per_area', 'fertilizer_per_area',
    'pesticide_per_area', 'total_inputs'
]

X = df[feature_cols].values
y = df['yield'].values

Q1 = np.percentile(y, 25)
Q3 = np.percentile(y, 75)
IQR = Q3 - Q1
outlier_mask = (y >= Q1 - 1.5 * IQR) & (y <= Q3 + 1.5 * IQR)
X = X[outlier_mask]
y = y[outlier_mask]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

reg = XGBRegressor(
    n_estimators=800,
    max_depth=9,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    early_stopping_rounds=50,
    eval_metric='rmse'
)

reg.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=25
)

with open(MODELS_DIR / 'yield_xgb_model.pkl', 'wb') as f:
    pickle.dump(reg, f)
with open(MODELS_DIR / 'yield_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open(MODELS_DIR / 'yield_encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
with open(MODELS_DIR / 'yield_features.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)
print("Yield model and artifacts saved successfully in", MODELS_DIR)
