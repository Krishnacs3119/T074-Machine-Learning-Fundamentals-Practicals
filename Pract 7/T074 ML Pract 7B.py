
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import urllib.request
import zipfile
import io

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    classification_report, confusion_matrix
)

# 1. Download and Load Dataset
url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

response = urllib.request.urlopen(url)
z = zipfile.ZipFile(io.BytesIO(response.read()))

with z.open("SMSSpamCollection") as file:
    df = pd.read_csv(
        file, sep="\t", header=None,
        names=["label", "message"]
    )

print("\nSMS SPAM DATASET")

# 2. Dataset Dimensions
print("\n1. Dataset Dimensions:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 3. Missing Values
print("\n2. Missing Values:")
print(df.isnull().sum())

# 4. Class Distribution
print("\n3. Class Distribution:")
print(df["label"].value_counts())

# 5. Prepare Data
X = df["message"]
y = (df["label"] == "spam").astype(int)

# Graph 1: Class Distribution
sns.countplot(
    x=df["label"],
    hue=df["label"],
    palette="Set2",
    legend=False
)

plt.title("SMS Spam Class Distribution")
plt.xlabel("Message Type")
plt.ylabel("Number of Messages")
plt.show()

# 6. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

print("\nTraining Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

# 7. Create KNN Model (K = 24)
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("knn", KNeighborsClassifier(
        n_neighbors=75,
        metric="cosine",
        algorithm="brute"
    ))
])

# 8. Train Model
model.fit(X_train, y_train)

# 9. Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 10. Classification Metrics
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
    target_names=["Ham", "Spam"]
))

# Graph 2: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Greens")
plt.title("SMS Spam Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Graph 3: ROC-AUC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr, label="KNN ROC Curve")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("SMS Spam ROC-AUC Curve")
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

# 11. Five-Fold Cross Validation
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

# 12. Sample Prediction
print("\nSAMPLE PREDICTION")

sample_message = [
    "Congratulations! You have won a free prize. Claim now!"
]

prediction = model.predict(sample_message)

if prediction[0] == 1:
    print("Prediction: Spam")
else:
    print("Prediction: Ham")

print("\nProgram Completed Successfully!")
