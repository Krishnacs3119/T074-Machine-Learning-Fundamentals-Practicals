
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report
)

df = sns.load_dataset("titanic")

print("\nTITANIC SURVIVAL DATASET")

print("\n1. Dataset Dimensions:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n2. Missing Values:")
print(df.isnull().sum())
print("\nTotal Missing Values:", df.isnull().sum().sum())

print("\n3. Class Distribution:")
print(df["survived"].value_counts().rename(
    index={0: "Not Survived", 1: "Survived"}
))

features = [
    "pclass", "sex", "age", "sibsp",
    "parch", "fare", "embarked"
]

X = df[features]
y = df["survived"]

sns.countplot(
    x=y.map({0: "Not Survived", 1: "Survived"}),
    hue=y.map({0: "Not Survived", 1: "Survived"}),
    palette="Set2",
    legend=False
)

plt.title("Titanic Survival Distribution")
plt.xlabel("Survival Status")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.show()

numeric_features = [
    "pclass", "age", "sibsp", "parch", "fare"
]

categorical_features = ["sex", "embarked"]

numeric_transformer = SimpleImputer(strategy="median")

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

underfit_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        max_depth=1,
        random_state=42
    ))
])

overfit_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        max_depth=10,
        random_state=42
    ))
])

underfit_model.fit(X_train, y_train)

underfit_train = underfit_model.score(X_train, y_train)
underfit_test = underfit_model.score(X_test, y_test)

print("\nUNDERFITTING MODEL (MAX_DEPTH=1)")
print("Training Accuracy:", underfit_train)
print("Testing Accuracy:", underfit_test)

overfit_model.fit(X_train, y_train)

overfit_train = overfit_model.score(X_train, y_train)
overfit_test = overfit_model.score(X_test, y_test)

print("\nOVERFITTING MODEL (MAX_DEPTH=10)")
print("Training Accuracy:", overfit_train)
print("Testing Accuracy:", overfit_test)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

optimal_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

param_grid = {
    "classifier__max_depth": range(1, 16)
}

grid_search = GridSearchCV(
    optimal_pipeline,
    param_grid,
    cv=cv,
    scoring="accuracy",
    return_train_score=True,
    n_jobs=1
)

print("\nSearching for Optimal Model...")
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
best_depth = grid_search.best_params_["classifier__max_depth"]

optimal_train = best_model.score(X_train, y_train)
optimal_test = best_model.score(X_test, y_test)

print("\nOPTIMAL MODEL")
print("Best Depth:", best_depth)
print("Best CV Accuracy:", grid_search.best_score_)
print("Training Accuracy:", optimal_train)
print("Testing Accuracy:", optimal_test)

print("\nMODEL COMPARISON")

comparison = pd.DataFrame({
    "Model": ["Underfitting", "Overfitting", "Optimal"],
    "Max Depth": [1, 10, best_depth],
    "Training Accuracy": [
        underfit_train, overfit_train, optimal_train
    ],
    "Testing Accuracy": [
        underfit_test, overfit_test, optimal_test
    ]
})

print(comparison.to_string(index=False))

models = ["Underfitting", "Overfitting", "Optimal"]

train_scores = [
    underfit_train, overfit_train, optimal_train
]

test_scores = [
    underfit_test, overfit_test, optimal_test
]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, train_scores, width, label="Training Accuracy")
plt.bar(x + width/2, test_scores, width, label="Testing Accuracy")

plt.title("Underfitting vs Overfitting vs Optimal")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.xticks(x, models)
plt.ylim(0, 1.1)
plt.legend()
plt.tight_layout()
plt.show()

cv_results = grid_search.cv_results_

depths = list(range(1, 16))
cv_scores = cv_results["mean_test_score"]

plt.figure(figsize=(8, 5))
plt.plot(depths, cv_scores, marker="o")

plt.axvline(
    best_depth,
    linestyle="--",
    label="Optimal Depth"
)

plt.title("Decision Tree Cross Validation")
plt.xlabel("Maximum Tree Depth")
plt.ylabel("Mean CV Accuracy")
plt.xticks(depths)
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nOPTIMAL MODEL CLASSIFICATION METRICS")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC-AUC:", roc_auc)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Not Survived", "Survived"],
    zero_division=0
))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Titanic Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label="Decision Tree ROC Curve")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Titanic ROC-AUC Curve")
plt.legend()
plt.tight_layout()
plt.show()

feature_names = best_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = best_model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

plt.figure(figsize=(9, 5))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Titanic Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

print("\nSAMPLE PREDICTION")

sample = X_test.iloc[[0]]
prediction = best_model.predict(sample)

if prediction[0] == 1:
    print("Prediction: Passenger Survived")
else:
    print("Prediction: Passenger Did Not Survive")

print("\nPRACTICAL COMPLETED SUCCESSFULLY")
