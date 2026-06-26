"""Reproduces the original breast-cancer notebook pipeline using qkerntoolkit's
switchable QuantumKernelClassifier -- swap feature_map / reducer below to compare.

Requires: pip install kagglehub pandas
"""

import kagglehub
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.metrics import classification_report, roc_auc_score

from qkerntoolkit import QuantumKernelClassifier

# ---------------------------------------------------------------------
# 1. Load and preprocess data (same as the original notebook)
# ---------------------------------------------------------------------
path = kagglehub.dataset_download("uciml/breast-cancer-wisconsin-data")
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
df = pd.read_csv(os.path.join(path, csv_file))
df = df.drop(["Unnamed: 32", "id"], axis=1, errors="ignore")
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=0
)

# NOTE on runtime: quantum-kernel fitting evaluates a full n x n fidelity
# circuit matrix on every optimizer iteration (it's O(n^2 * maxiter) circuit
# evaluations), so it's genuinely slow on a statevector simulator -- a single
# 60x60 kernel matrix with a 5-qubit "qsm" map already takes ~15s on a laptop.
# For a quick run through the whole pipeline, subsample the training set;
# scale n_train / n_components / maxiter up once you're happy with the setup.
N_TRAIN_DEMO = 80
if len(X_train) > N_TRAIN_DEMO:
    X_train = X_train.iloc[:N_TRAIN_DEMO] if hasattr(X_train, "iloc") else X_train[:N_TRAIN_DEMO]
    y_train = y_train.iloc[:N_TRAIN_DEMO] if hasattr(y_train, "iloc") else y_train[:N_TRAIN_DEMO]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

normalizer = Normalizer(norm="l2")
X_train_norm = normalizer.transform(X_train_scaled)
X_test_norm = normalizer.transform(X_test_scaled)

# ---------------------------------------------------------------------
# 2. Build and fit the model -- this single call replaces the whole
#    swap-test / QPE / trainable-kernel script from the original notebook.
#
#    Try swapping these two lines to compare configurations, e.g.:
#      feature_map="zz", reducer="pca"      -> fast, fixed encoding, classical PCA
#      feature_map="qsm", reducer="pca"     -> trained kernel, classical PCA (fast)
#      feature_map="qsm", reducer="qpca"    -> full original pipeline (slow: ~minutes)
# ---------------------------------------------------------------------
model = QuantumKernelClassifier(
    feature_map="qsm",
    reducer="pca",          # use "qpca" to match the original notebook exactly (much slower)
    n_components=3,
    maxiter=15,
    random_state=0,
    verbose=True,
)

print("Fitting model...")
model.fit(X_train_norm, y_train)

# ---------------------------------------------------------------------
# 3. Evaluate
# ---------------------------------------------------------------------
y_pred = model.predict(X_test_norm)
y_score = model.decision_function(X_test_norm)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
print(f"AUC: {roc_auc_score(y_test, y_score):.4f}")
print(f"Train accuracy: {model.score(X_train_norm, y_train):.4f}")
print(f"Test accuracy:  {model.score(X_test_norm, y_test):.4f}")
