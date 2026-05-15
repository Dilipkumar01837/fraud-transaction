import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# Load data
print("Loading dataset...")
file_path = "AIML Dataset.csv"
if not os.path.exists(file_path):
    raise FileNotFoundError(f"Dataset not found: {file_path}")

df = pd.read_csv(file_path)
print(f"Loaded {len(df):,} rows")

# Drop identifier / irrelevant columns
cols_to_drop = ["nameOrig", "nameDest", "isFlaggedFraud"]
X = df.drop(columns=["isFraud"] + cols_to_drop)
y = df["isFraud"]

del df  # free memory

# Downsample for faster training while keeping all fraud cases
fraud_mask = y == 1
fraud_count = fraud_mask.sum()
print(f"Fraud cases: {fraud_count:,}")

# Use all fraud + 5x fraud non-fraud samples for balanced-ish training
non_fraud_indices = y[~fraud_mask].index
sample_size = min(len(non_fraud_indices), fraud_count * 5)
non_fraud_sample = np.random.choice(non_fraud_indices, size=sample_size, replace=False)

sample_indices = np.concatenate([y[fraud_mask].index, non_fraud_sample])
np.random.shuffle(sample_indices)

X = X.loc[sample_indices]
y = y.loc[sample_indices]

print(f"Training sample size: {len(X):,}")

# Define feature groups
categorical_features = ["type"]
numerical_features = [col for col in X.columns if col not in categorical_features]

print(f"Features: {X.columns.tolist()}")
print(f"Categorical: {categorical_features}")
print(f"Numerical: {numerical_features}")

# Preprocessing
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_features),
    ]
)

# Model pipeline
model = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42)),
    ]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("Training model...")
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "fraud_model.pkl")
print("Model saved as fraud_model.pkl")

