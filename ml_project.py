"""Breast Cancer Diagnosis Classifier - scikit-learn project
Dataset: Wisconsin Diagnostic Breast Cancer (built into scikit-learn).
Goal: classify tumours as malignant/benign, comparing models with proper evaluation.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

RS = 42
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target  # target: 0 = malignant, 1 = benign
print("Shape:", X.shape, "| class balance:", y.value_counts().to_dict())

# 1. Stratified train/test split keeps class ratio and avoids leakage
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)

# 2. Pipelines: scaling is fit only on training folds (no data leakage)
models = {
    "Logistic Regression": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
    "Random Forest": Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=RS))]),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
print("\n5-fold CV F1 (train set):")
for n, m in models.items():
    s = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="f1")
    print(f"  {n:20s} {s.mean():.3f} +/- {s.std():.3f}")

# 3. Hyper-parameter tuning on the Random Forest
grid = GridSearchCV(models["Random Forest"],
    {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 3]},
    cv=cv, scoring="f1", n_jobs=-1).fit(X_tr, y_tr)
print("\nBest RF params:", grid.best_params_, "| CV F1:", round(grid.best_score_, 3))

# 4. Final comparison on the untouched test set
models["Random Forest (tuned)"] = grid.best_estimator_
rows = []
for n, m in models.items():
    m.fit(X_tr, y_tr) if n != "Random Forest (tuned)" else None
    p = m.predict(X_te)
    rows.append([n, accuracy_score(y_te, p), precision_score(y_te, p), recall_score(y_te, p), f1_score(y_te, p)])
res = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1"]).round(3)
print("\nTest-set results:\n", res.to_string(index=False))

best = max(models, key=lambda n: f1_score(y_te, models[n].predict(X_te)))
print("\nBest model:", best)
print(classification_report(y_te, models[best].predict(X_te), target_names=["malignant", "benign"]))

# 5. Confusion matrix + feature importance plots
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ConfusionMatrixDisplay(confusion_matrix(y_te, models[best].predict(X_te)),
                       display_labels=["malignant", "benign"]).plot(ax=ax[0], colorbar=False)
ax[0].set_title(f"Confusion matrix - {best}")
rf = grid.best_estimator_.named_steps["clf"]
imp = pd.Series(rf.feature_importances_, index=X.columns).nlargest(8).sort_values()
imp.plot.barh(ax=ax[1]); ax[1].set_title("Top 8 feature importances")
plt.tight_layout(); plt.savefig("results.png", dpi=120)
