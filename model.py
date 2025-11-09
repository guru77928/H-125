# --------------------------------------------------
# ATTEMPT TO RAISE ACCURACY (SVM) — Advanced pipeline
# - Binary target (quality >=7)
# - Log-transform skewed features
# - Add interaction features (PolynomialFeatures interaction-only)
# - Oversample minority with SMOTE
# - Scale features
# - Grid-search SVC (RBF) with cross-validation
# - Final evaluation + plots (confusion matrix + ROC)
# --------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("C:/Users/guru7/Desktop/model/winequality-red.csv")

# -------------------------
# BINARY TARGET
# -------------------------
df["quality_binary"] = (df["quality"] >= 7).astype(int)

# -------------------------
# LOG TRANSFORM SKEWED FEATURES
# -------------------------
skewed = ["sulphates", "residual sugar", "free sulfur dioxide", "total sulfur dioxide"]
for col in skewed:
    if col in df.columns:
        df[col] = np.log1p(df[col])

# -------------------------
# FEATURES & TARGET
# -------------------------
X = df.drop(["quality", "quality_binary"], axis=1)
y = df["quality_binary"]

# -------------------------
# TRAIN-TEST SPLIT (stratified)
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

# -------------------------
# PIPELINE:
# 1) Create interaction features (degree=2 interaction-only)
# 2) SMOTE (oversample minority in training)
# 3) StandardScaler
# 4) SVC (grid-searched)
# Note: we use an imbalanced-learn Pipeline to ensure SMOTE applies only on training folds
# -------------------------
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
scaler = StandardScaler()
svm = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)

pipe = ImbPipeline(steps=[
    ("poly", poly),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("scaler", scaler),
    ("svc", svm)
])

# -------------------------
# GridSearch params (kept constrained to be practical)
# -------------------------
param_grid = {
    "poly__degree": [1, 2],                         # try no interactions and interactions
    "svc__C": [0.1, 1, 10, 50],
    "svc__gamma": ["scale", 0.01, 0.1, 1],
    "svc__class_weight": [None],                    # SMOTE used, so no class_weight
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    return_train_score=False
)

# -------------------------
# FIT GridSearch on training data
# -------------------------
grid.fit(X_train, y_train)

# -------------------------
# BEST PIPELINE + PARAMETERS
# -------------------------
best_pipe = grid.best_estimator_
print("Best params:", grid.best_params_)
print("Best CV accuracy:", grid.best_score_)

# -------------------------
# PREDICTION ON TEST SET
# -------------------------
y_pred = best_pipe.predict(X_test)
acc = accuracy_score(y_test, y_pred)
y_proba = best_pipe.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_proba)

print("Test Accuracy:", acc)
print("Test ROC AUC:", roc_auc)

# -------------------------
# CONFUSION MATRIX PLOT
# -------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f"Confusion Matrix — SVM (acc={acc:.4f})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# -------------------------
# ROC Curve Plot
# -------------------------
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0,1],[0,1],"--", linewidth=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — SVM")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# -------------------------
# FEATURE IMPORTANCE (approx) — use linear SVM coef if desired.
# With RBF kernel we cannot get direct importances; but we can inspect strongest interaction features
# Here we print number of features after poly transform for reference
# -------------------------
X_poly = poly.fit_transform(X)  # note: poly was fit inside pipeline to training set; this is for shape info only
print("Original feature count:", X.shape[1])
print("Feature count after interaction transform:", X_poly.shape[1])

# -------------------------
# SAVE PREDICTIONS
# -------------------------
pred_df = pd.DataFrame({"prediction": y_pred, "probability": y_proba})
pred_df.to_csv("Predictions_SVM_advanced.csv", index=False)
print("Predictions saved to Predictions_SVM_advanced.csv")
