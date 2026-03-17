import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import LeaveOneOut
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. LOAD AND CLEAN DATA
# Note: Ensure your CSV is in the same folder as this script
file_name = 'power consumption of ISCAS89 benchmark circuits.csv'
df = pd.read_csv(file_name, header=1)

# Ensure numeric types and drop NaNs
cols = ['GATE', 'AND', 'INV', 'NOR', 'NAND', 'OR', 'DFF', 'IN', 'OUT', 'Monte Carlo Simulation power in mw.']
for col in cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna()

print(f"Dataset loaded successfully with {len(df)} benchmarks.")

# 2. EDA: OUTLIER ANALYSIS
# Shows the distribution of circuits. Extreme outliers are normal in ISCAS benchmarks 
# because they range from tiny controllers to large processing units.
plt.figure(figsize=(14, 5))
plt.subplot(1, 3, 1)
sns.boxplot(y=df['GATE'], color='skyblue')
plt.title('Outliers: Gate Count')

plt.subplot(1, 3, 2)
sns.boxplot(y=df['DFF'], color='lightgreen')
plt.title('Outliers: D-Flip Flops')

plt.subplot(1, 3, 3)
sns.boxplot(y=df['Monte Carlo Simulation power in mw.'], color='salmon')
plt.title('Outliers: Simulation Power')

plt.tight_layout()
plt.savefig('eda_outliers.png')
print("Generated: eda_outliers.png")

# 3. EDA: CORRELATION ANALYSIS
# This proves which gates have the most influence on Power consumption.
plt.figure(figsize=(10, 8))
corr_matrix = df[cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap: Logic Gates vs. Power')
plt.tight_layout()
plt.savefig('eda_correlation.png')
print("Generated: eda_correlation.png")

# 4. FEATURE ENGINEERING (NOVELTY)
# Adding Domain Knowledge to help the model learn from small data
df['DFF_Gate_Ratio'] = df['DFF'] / df['GATE']
df['Gate_Complexity'] = df['GATE'] + (8 * df['DFF'])

# 5. STATISTICAL PROOF OF SUITABILITY (LOOCV)
# We test every single row against a model trained on the rest.
features = ['GATE', 'AND', 'INV', 'NOR', 'NAND', 'OR', 'DFF', 'DFF_Gate_Ratio', 'Gate_Complexity']
X = df[features]
y = df['Monte Carlo Simulation power in mw.']

loo = LeaveOneOut()
y_true, y_pred = [], []

# Using Gradient Boosting (Optimized for non-linear power trends)
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

for train_index, test_index in loo.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    model.fit(X_train, y_train)
    y_true.append(y_test.values[0])
    y_pred.append(model.predict(X_test)[0])

r2 = r2_score(y_true, y_pred)
print(f"Final Validation Accuracy (R² Score): {r2:.4f}")

# 6. PLOT: PREDICTED VS ACTUAL
plt.figure(figsize=(8, 6))
sns.regplot(x=y_true, y=y_pred, scatter_kws={'alpha':0.6}, line_kws={'color':'red'})
plt.title(f'Suitability Proof: Model Fit\nLOOCV R² Accuracy: {r2:.4f}', fontsize=14)
plt.xlabel('Actual Power (mW)')
plt.ylabel('ML Predicted Power (mW)')
plt.grid(True, alpha=0.3)
plt.savefig('final_prediction_accuracy.png')
print("Generated: final_prediction_accuracy.png")

# 7. PLOT: FEATURE IMPORTANCE
# Proves that your novel features (Complexity/Ratio) are actually being used.
model.fit(X, y)
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
plt.figure(figsize=(8, 6))
importances.plot(kind='barh', color='teal')
plt.title('Novel Feature Validation: Importance Scores')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('final_feature_importance.png')
print("Generated: final_feature_importance.png")