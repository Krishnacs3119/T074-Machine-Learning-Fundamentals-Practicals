
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    classification_report, confusion_matrix
)

# 1. Load Dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)

# 1 = Malignant, 0 = Benign
y = (data.target == 0).astype(int)

print("\nBREAST CANCER DATASET")

# 2. Dataset Dimensions
print("\n1. Dataset Dimensions:")
print("Rows:", X.shape[0])
print("Columns:", X.shape[1])

# 3. Missing Values
print("\n2. Missing Values:")
print("Total Missing Values:", X.isnull().sum().sum())

# 4. Class Distribution
print("\n3. Class Distribution:")
print(pd.Series(y).value_counts().rename(
    index={0: "Benign", 1: "Malignant"}
))

# Graph 1: Class Distribution
sns.countplot(
    x=pd.Series(y).map({0: "Benign", 1: "Malignant"}),
    hue=pd.Series(y).map({0: "Benign", 1: "Malignant"}),
    palette="Set2",
    legend=False
)

plt.title("Breast Cancer Class Distribution")
plt.xlabel("Cancer Type")
plt.ylabel("Number of Records")
plt.show()

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

print("\nTraining Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

# 6. Create KNN Model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=24))
])

# 7. Train Model
model.fit(X_train, y_train)

# 8. Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 9. Classification Metrics
print("\nCLASSIFICATION METRICS")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC-AUC:", roc_auc)

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Benign", "Malignant"]
))

# Graph 2: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Breast Cancer Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Graph 3: ROC-AUC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr, label="KNN ROC Curve")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Breast Cancer ROC-AUC Curve")
plt.legend()
plt.show()

# Graph 4: Classification Metrics
metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}

plt.bar(metrics.keys(), metrics.values())
plt.title("KNN Classification Metrics")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.show()

# 10. Five-Fold Cross Validation
cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

results = cross_validate(
    model, X, y, cv=cv, scoring=scoring
)

print("\n5-FOLD CROSS VALIDATION")

for metric in scoring:
    scores = results["test_" + metric]
    print("\n", metric.upper())
    print("Fold Scores:", np.round(scores, 4))
    print("Average Score:", round(scores.mean(), 4))

# Graph 5: Cross Validation Accuracy
cv_scores = results["test_accuracy"]

plt.plot(
    range(1, 6),
    cv_scores,
    marker="o",
    label="Accuracy"
)

plt.axhline(
    cv_scores.mean(),
    linestyle="--",
    label="Average Accuracy"
)

plt.title("5-Fold Cross Validation")
plt.xlabel("Fold Number")
plt.ylabel("Accuracy")
plt.xticks(range(1, 6))
plt.ylim(0, 1.1)
plt.legend()
plt.grid()
plt.show()

# 11. Sample Prediction
print("\nSAMPLE PREDICTION")

sample = X.iloc[[0]]
prediction = model.predict(sample)

if prediction[0] == 1:
    print("Prediction: Malignant")
else:
    print("Prediction: Benign")
