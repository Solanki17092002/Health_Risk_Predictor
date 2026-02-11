import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.multioutput import MultiOutputRegressor
import xgboost as xgb
import shap
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')
# Use seaborn's API to set theme and palette (avoids matplotlib style lookup error)

sns.set_theme(style='darkgrid', palette='husl')

df = pd.read_csv('Data/dirty_v3_path.csv')  # Updated path

print("Dataset Shape:", df.shape)
df = df.drop(['random_notes', 'noise_col', 'LengthOfStay'], axis=1, errors='ignore')

# Handle Medical Condition: if it's the target, move it; else one-hot encode
if 'Medical Condition' in df.columns:
    print("Unique Medical Conditions:", df['Medical Condition'].unique())
    # Assuming multi-label or primary condition — we'll define targets later

print("\nMissing Values:")
print(df.isnull().sum())

# Fill numeric missing with median, categorical with mode
for col in df.select_dtypes(include=['float64', 'int64']).columns:
    df[col].fillna(df[col].median(), inplace=True)

for col in df.select_dtypes(include=['object']).columns:
    df[col].fillna(df[col].mode()[0], inplace=True)
# Compute continuous diabetes risk using sigmoid based on Glucose and HbA1c
df['Diabetes_Risk'] = 1 / (1 + np.exp(-0.02 * (df['Glucose'] - 100) - 3 * (df['HbA1c'] - 5.5)))

# Robust Blood Pressure parsing (handles numeric values or 'systolic/diastolic' strings)
def _parse_bp(val):
    if pd.isnull(val):
        return (np.nan, np.nan)
    if isinstance(val, str):
        parts = val.split('/')
        try:
            s = float(parts[0])
        except:
            s = np.nan
        if len(parts) > 1:
            try:
                d = float(parts[1])
            except:
                d = np.nan
        else:
            d = np.nan
        return (s, d)
    else:
        # numeric value -> treat as systolic only
        try:
            return (float(val), np.nan)
        except:
            return (np.nan, np.nan)

bp_parsed = df['Blood Pressure'].apply(_parse_bp)
systolic = bp_parsed.apply(lambda x: x[0]).fillna(120)
diastolic = bp_parsed.apply(lambda x: x[1]).fillna(80)

# Continuous hypertension risk based on BP levels
df['Hypertension_Risk'] = 1 / (1 + np.exp(-0.05 * (systolic - 120) - 0.1 * (diastolic - 80)))

# Continuous high cholesterol risk based on levels
df['High_Cholesterol_Risk'] = 1 / (1 + np.exp(-0.05 * (df['Cholesterol'] - 200)))

# Select targets (now continuous)
target_cols = ['Diabetes_Risk', 'Hypertension_Risk', 'High_Cholesterol_Risk']
y = df[target_cols]
X = df.drop(target_cols + ['Medical Condition'], axis=1, errors='ignore')

print("Targets defined:", target_cols)
if 'Blood Pressure' in X.columns:
    # robust handling: support numeric, "systolic/diastolic" strings, and mixed values
    s = X['Blood Pressure']

    def _split_bp_series(srs):
        # returns DataFrame with columns Systolic_BP and Diastolic_BP
        if srs.dtype == 'O':
            # string-like series: detect entries with '/'
            contains_slash = srs.astype(str).str.contains('/', na=False)
            systolic = pd.Series(np.nan, index=srs.index)
            diastolic = pd.Series(np.nan, index=srs.index)

            if contains_slash.any():
                parts = srs[contains_slash].astype(str).str.split('/', expand=True)
                systolic[contains_slash] = pd.to_numeric(parts.iloc[:, 0], errors='coerce')
                if parts.shape[1] > 1:
                    diastolic[contains_slash] = pd.to_numeric(parts.iloc[:, 1], errors='coerce')

            # for entries without a slash, try numeric conversion and treat as systolic
            no_slash = ~contains_slash
            if no_slash.any():
                systolic[no_slash] = pd.to_numeric(srs[no_slash], errors='coerce')

            return pd.concat([systolic.rename('Systolic_BP'), diastolic.rename('Diastolic_BP')], axis=1)
        else:
            # numeric dtype: treat as systolic
            systolic = pd.to_numeric(srs, errors='coerce')
            diastolic = pd.Series(np.nan, index=srs.index)
            return pd.concat([systolic.rename('Systolic_BP'), diastolic.rename('Diastolic_BP')], axis=1)

    bp_split = _split_bp_series(s)
    X = pd.concat([X.drop('Blood Pressure', axis=1), bp_split], axis=1)

# Cholesterol Ratio
if all(col in X.columns for col in ['Cholesterol', 'HDL']):
    X['TC_HDL_Ratio'] = X['Cholesterol'] / X['HDL']

# BMI Category
X['BMI_Category'] = pd.cut(X['BMI'], bins=[0, 18.5, 25, 30, 100],
                           labels=['Underweight', 'Normal', 'Overweight', 'Obese'])

# Age Group
X['Age_Group'] = pd.cut(X['Age'], bins=[0, 40, 60, 100], labels=['Young', 'Middle', 'Senior'])

# Smoking: Simplify
if 'Smoking' in X.columns:
    # preserve existing numeric 0/1; map strings if present
    X['Smoking'] = X['Smoking'].replace({'Yes': 1, 'No': 0, 'Former': 1}).fillna(0).astype(int)

# Alcohol
if 'Alcohol' in X.columns:
    X['Alcohol'] = X['Alcohol'].replace({'Yes': 1, 'No': 0, 'Occasional': 1, 'Regular': 1}).fillna(0).astype(int)

X.head()
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ])

# Apply transformation
X_processed = preprocessor.fit_transform(X)
feature_names = (numeric_features +
                 list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)))

print("Processed Shape:", X_processed.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
model = MultiOutputRegressor(xgb.XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_set=[(X_test, y_test)]
))

model.fit(X_train, y_train)

print("Model Training Complete")
y_pred = model.predict(X_test)

for i, target in enumerate(target_cols):
    print(f"\n=== {target} ===")
    r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
    mse = mean_squared_error(y_test.iloc[:, i], y_pred[:, i])
    print(f"R² Score: {r2:.3f}")
    print(f"MSE: {mse:.4f}")

    # For probabilities, clip and show distribution
    pred_clipped = np.clip(y_pred[:, i], 0, 1)
    true_clipped = np.clip(y_test.iloc[:, i], 0, 1)
    corr = np.corrcoef(true_clipped, pred_clipped)[0, 1]
    print(f"Correlation: {corr:.3f}")

    # Scatter plot for regression
    plt.figure(figsize=(6,4))
    plt.scatter(y_test.iloc[:, i], y_pred[:, i], alpha=0.5)
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('True Risk')
    plt.ylabel('Predicted Risk')
    plt.title(f'True vs Predicted - {target}')
    plt.axis([0, 1, 0, 1])
    plt.show()

explainer = shap.TreeExplainer(model.estimators_[0])
shap_values = explainer.shap_values(X_test[:100])
shap.summary_plot(shap_values, X_test[:100], feature_names=feature_names, max_display=15)

import os
import joblib

# Ensure artifacts directory exists before saving
os.makedirs('artifacts', exist_ok=True)

# Save artifacts into artifacts/ directory
joblib.dump(model, 'artifacts/chronic_disease_model.pkl')
joblib.dump(preprocessor, 'artifacts/preprocessor.pkl')
joblib.dump(feature_names, 'artifacts/feature_names.pkl')

print("Model & preprocessor saved!")
