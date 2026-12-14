
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt"

columns = [
    "Area", "Perimeter", "Compactness",
    "Kernel_Length", "Kernel_Width",
    "Asymmetry", "Groove_Length", "Class"
]

df = pd.read_csv(url, sep=r"\s+", header=None, names=columns)

print("\nBIAS-VARIANCE TRADEOFF USING KNN")

print("\n1. Dataset Dimensions:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n2. Missing Values:")
print(df.isnull().sum())
print("Total Missing Values:", df.isnull().sum().sum())

print("\n3. Class Distribution:")
print(df["Class"].value_counts().sort_index())

X = df.drop("Class", axis=1)
y = df["Class"]

sns.countplot(
    data=df, x="Class", hue="Class",
    palette="Set2", legend=False
)

plt.title("Wheat Seed Variety Distribution")
plt.xlabel("Seed Variety")
plt.ylabel("Number of Seeds")
plt.tight_layout()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30,
    random_state=42, stratify=y
)

print("\nTraining Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

model_k1 = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=1))
])

model_k30 = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=30))
])

model_k1.fit(X_train, y_train)

k1_train = model_k1.score(X_train, y_train)
k1_test = model_k1.score(X_test, y_test)

print("\nHIGH VARIANCE MODEL (K=1)")
print("Training Accuracy:", k1_train)
print("Testing Accuracy:", k1_test)

model_k30.fit(X_train, y_train)

k30_train = model_k30.score(X_train, y_train)
k30_test = model_k30.score(X_test, y_test)

print("\nHIGH BIAS MODEL (K=30)")
print("Training Accuracy:", k30_train)
print("Testing Accuracy:", k30_test)

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

param_grid = {
    "knn__n_neighbors": range(1, 41)
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="accuracy",
    return_train_score=True,
    n_jobs=1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
best_k = grid_search.best_params_["knn__n_neighbors"]

optimal_train = best_model.score(X_train, y_train)
optimal_test = best_model.score(X_test, y_test)

print("\nOPTIMAL KNN MODEL")
print("Best K:", best_k)
print("Best CV Accuracy:", grid_search.best_score_)
print("Training Accuracy:", optimal_train)
print("Testing Accuracy:", optimal_test)

comparison = pd.DataFrame({
    "Model": ["High Variance (K=1)", "High Bias (K=30)", "Optimal"],
    "K Value": [1, 30, best_k],
    "Training Accuracy": [k1_train, k30_train, optimal_train],
    "Testing Accuracy": [k1_test, k30_test, optimal_test]
})

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

models = ["K=1", "K=30", "Optimal"]
train_scores = [k1_train, k30_train, optimal_train]
test_scores = [k1_test, k30_test, optimal_test]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, train_scores, width, label="Training Accuracy")
plt.bar(x + width/2, test_scores, width, label="Testing Accuracy")

plt.title("Bias-Variance Tradeoff")
plt.xlabel("KNN Models")
plt.ylabel("Accuracy")
plt.xticks(x, models)
plt.ylim(0, 1.1)
plt.legend()
plt.tight_layout()
plt.show()

cv_results = grid_search.cv_results_
k_values = list(range(1, 41))
cv_scores = cv_results["mean_test_score"]

plt.figure(figsize=(9, 5))
plt.plot(k_values, cv_scores, marker="o")
plt.axvline(best_k, linestyle="--", label="Optimal K")

plt.title("KNN Cross Validation Accuracy")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Mean CV Accuracy")
plt.xticks(range(1, 41, 2))
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

roc_auc = roc_auc_score(
    y_test, y_prob, multi_class="ovr", average="weighted"
)

print("\nOPTIMAL MODEL CLASSIFICATION METRICS")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC-AUC:", roc_auc)

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.show()

classes = np.unique(y)
y_test_binary = label_binarize(y_test, classes=classes)

plt.figure(figsize=(8, 5))

for i, class_name in enumerate(classes):
    fpr, tpr, thresholds = roc_curve(
        y_test_binary[:, i], y_prob[:, i]
    )
    plt.plot(fpr, tpr, label=f"Class {class_name}")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("Multiclass ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
values = [accuracy, precision, recall, f1]

plt.figure(figsize=(7, 5))
plt.bar(metrics, values, color="skyblue")
plt.title("KNN Classification Metrics")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.tight_layout()
plt.show()

print("\nSAMPLE PREDICTION")

sample = X_test.iloc[[0]]
prediction = best_model.predict(sample)

varieties = {
    1: "Kama",
    2: "Rosa",
    3: "Canadian"
}

print("Predicted Variety:", varieties[prediction[0]])
print("Actual Variety:", varieties[y_test.iloc[0]])

print("\nPRACTICAL COMPLETED SUCCESSFULLY")
