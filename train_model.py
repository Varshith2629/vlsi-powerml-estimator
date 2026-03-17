import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'power consumption of ISCAS89 benchmark circuits.csv')
MODEL_DIR  = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'power_model.pkl')
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df.columns = df.iloc[0]
df = df.drop(0)

df.columns = [
    "Circuit","GATE","AND","INV","NOR","NAND","OR",
    "DFF","IN","OUT","Power"
]
df = df.reset_index(drop=True)

# Convert to numeric
for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna()

df["Gate_Sum"] = df["AND"] + df["INV"] + df["NOR"] + df["NAND"] + df["OR"]
df["DFF_Gate_Ratio"] = df["DFF"] / df["GATE"]
df["Gate_Complexity"] = df["GATE"] + 8 * df["DFF"]

features = [
    "GATE",
    "Gate_Sum",
    "DFF",
    "IN",
    "OUT",
    "DFF_Gate_Ratio",
    "Gate_Complexity"
]

X = df[features]
y = df["Power"]

model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

loo = LeaveOneOut()
predictions = []
actual = []

for train_index, test_index in loo.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    predictions.append(pred[0])
    actual.append(y_test.values[0])

r2 = r2_score(actual, predictions)
mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))

print(f"R² Score: {r2}")
print(f"MAE: {mae}")
print(f"RMSE: {rmse}")

model.fit(X, y)

payload = {
    'model': model, 
    'features': features,
    'r2': round(r2,4), 
    'mae': round(mae,6), 
    'rmse': round(rmse,6),
    'n_circuits': len(df),
    'feature_importances': dict(zip(features, model.feature_importances_))
}
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(payload, f)

print(f"Model saved to models/power_model.pkl")
