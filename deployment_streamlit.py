import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib
import pickle
import json

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

df = pd.concat([X, pd.Series(y, name='target')], axis=1)

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("\nFeature names:", iris.feature_names)
print("\nTarget names:", iris.target_names.tolist())

print(df.head())

# Scatter Matrix
from pandas.plotting import scatter_matrix

pd.options.display.max_columns = None

axes = scatter_matrix(X, figsize=(10, 10), diagonal='hist')
plt.suptitle("Iris Feature Pairwise Scatter Matrix", y=0.92)
plt.show()

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predict
y_pred = rf.predict(X_test)

# Evaluate
acc = accuracy_score(y_test, y_pred)

print(f"Random Forest Test Accuracy: {acc:.4f}\n")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:\n", cm)

# Plot Confusion Matrix
plt.figure(figsize=(4, 3))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks(range(len(iris.target_names)), iris.target_names, rotation=45)
plt.yticks(range(len(iris.target_names)), iris.target_names)

plt.xlabel("Predicted")
plt.ylabel("True")

plt.tight_layout()
plt.show()

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(rf, "models/iris_model.joblib")

with open("models/iris_model.pickle", "wb") as f:
    pickle.dump(rf, f)

# Save model info
try:
    acc_val = float(accuracy_score(y_test, y_pred))
except Exception:
    acc_val = None

model_info = {
    "model_type": "RandomForestClassifier",
    "accuracy": acc_val,
    "feature_names": iris.feature_names,
    "target_names": iris.target_names.tolist()
}

with open("models/model_info.json", "w") as f:
    json.dump(model_info, f, indent=2)

# Define slider ranges
feature_ranges = {
    "sepal_length": {
        "min": float(X["sepal length (cm)"].min()),
        "max": float(X["sepal length (cm)"].max())
    },
    "sepal_width": {
        "min": float(X["sepal width (cm)"].min()),
        "max": float(X["sepal width (cm)"].max())
    },
    "petal_length": {
        "min": float(X["petal length (cm)"].min()),
        "max": float(X["petal length (cm)"].max())
    },
    "petal_width": {
        "min": float(X["petal width (cm)"].min()),
        "max": float(X["petal width (cm)"].max())
    }
}

with open("models/feature_ranges.json", "w") as f:
    json.dump(feature_ranges, f, indent=2)

print("Saved:")
print("- models/iris_model.joblib")
print("- models/iris_model.pickle")
print("- models/model_info.json")
print("- models/feature_ranges.json")