import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report

)# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"


# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Data cleaning
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("\nMissing values after cleaning:")
print(df.isnull().sum().sum())

# Separate features and target
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

# Identify numerical and categorical features
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["str"]
).columns.tolist()

print("\nNumerical features:", numerical_features)
print("Categorical features:", categorical_features)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Preprocessing
numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# Build Logistic Regression pipeline
model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)

print("\nPreprocessing and model pipeline created successfully!")

# Split training data into fitting and validation sets
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Train a temporary model
from sklearn.base import clone

threshold_model = clone(model_pipeline)
threshold_model.fit(X_fit, y_fit)

# Get churn probabilities on validation data
val_proba = threshold_model.predict_proba(X_val)[:, 1]

# Evaluate different thresholds
thresholds = [0.5, 0.4, 0.3]

print("\nValidation threshold comparison:")

for threshold in thresholds:
    val_pred = np.where(val_proba >= threshold, "Yes", "No")

    precision = precision_score(
        y_val, val_pred, pos_label="Yes"
    )
    recall = recall_score(
        y_val, val_pred, pos_label="Yes"
    )
    f1 = f1_score(
        y_val, val_pred, pos_label="Yes"
    )

    print(
        f"Threshold: {threshold} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )
    # Select final threshold
final_threshold = 0.4

# Train final model using the complete training data
final_model = clone(model_pipeline)
final_model.fit(X_train, y_train)

print("\nFinal model trained successfully!")
print("Selected threshold:", final_threshold)

# Evaluate final model on test data
test_proba = final_model.predict_proba(X_test)[:, 1]

y_test_pred = np.where(
    test_proba >= final_threshold,
    "Yes",
    "No"
)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_test_pred)
precision = precision_score(y_test, y_test_pred, pos_label="Yes")
recall = recall_score(y_test, y_test_pred, pos_label="Yes")
f1 = f1_score(y_test, y_test_pred, pos_label="Yes")
auc = roc_auc_score(
    (y_test == "Yes").astype(int),
    test_proba
)

print("\nFinal Test Results")
print("------------------")
print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1-score:  {f1:.3f}")
print(f"ROC-AUC:   {auc:.3f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred, labels=["No", "Yes"]))

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

# Save model and threshold
model_artifact = {
    "model": final_model,
    "threshold": final_threshold
}

joblib.dump(model_artifact, MODEL_PATH)

print("\nModel saved successfully!")
print("Saved location:", MODEL_PATH)