
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, roc_curve, auc
)


# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(url, names=columns, na_values="?")
df.dropna(inplace=True)

X = df.drop("target", axis=1)
y = (df["target"] > 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# SVM with Grid Search
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf"))
])

params = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": [0.001, 0.01, 0.1, 1]
}

grid = GridSearchCV(
    pipeline,
    params,
    cv=5,
    scoring="accuracy"
)

grid.fit(X_train, y_train)

model = grid.best_estimator_

pred = model.predict(X_test)
score = model.decision_function(X_test)

accuracy = accuracy_score(y_test, pred)
cm = confusion_matrix(y_test, pred)

fpr, tpr, _ = roc_curve(y_test, score)
roc_auc = auc(fpr, tpr)


# GUI
root = tk.Tk()
root.title("SVM Heart Disease Classification")
root.geometry("1100x720")
root.configure(bg="#F3F6FB")

BG = "#F3F6FB"
WHITE = "#FFFFFF"
BLUE = "#2563EB"
DARK = "#172554"

style = ttk.Style()
style.theme_use("clam")
style.configure("TNotebook", background=BG, borderwidth=0)
style.configure("TNotebook.Tab", padding=12, font=("Arial", 10, "bold"))

# Sidebar
sidebar = tk.Frame(root, bg=DARK, width=210)
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

tk.Label(
    sidebar, text="SVM PROJECT",
    font=("Arial", 19, "bold"),
    bg=DARK, fg="white"
).pack(pady=35)

tk.Label(
    sidebar,
    text="HEART DISEASE\nCLASSIFICATION",
    font=("Arial", 12, "bold"),
    bg=DARK, fg="white"
).pack(pady=15)

tk.Label(
    sidebar,
    text="Algorithm\nSVM - RBF Kernel\n\nOptimization\nGrid Search\n\nDataset\nHeart Disease",
    font=("Arial", 11),
    bg=DARK, fg="#CBD5E1",
    justify="left"
).pack(anchor="w", padx=20, pady=20)

tk.Label(
    sidebar, text="PRACTICAL 12",
    bg=DARK, fg="#93C5FD",
    font=("Arial", 10, "bold")
).pack(side="bottom", pady=25)


# Main area
main = tk.Frame(root, bg=BG)
main.pack(side="left", fill="both", expand=True)

tk.Label(
    main, text="Heart Disease Analysis",
    font=("Arial", 23, "bold"),
    bg=BG, fg="#1E293B"
).pack(anchor="w", padx=25, pady=(20, 5))

tk.Label(
    main, text="SVM with RBF Kernel and Grid Search",
    font=("Arial", 11),
    bg=BG, fg="#64748B"
).pack(anchor="w", padx=25)


# Dashboard cards
cards = tk.Frame(main, bg=BG)
cards.pack(fill="x", padx=20, pady=20)

def card(title, value):
    box = tk.Frame(cards, bg=WHITE, padx=20, pady=15)
    box.pack(side="left", fill="both", expand=True, padx=5)

    tk.Label(
        box, text=title,
        bg=WHITE, fg="#64748B"
    ).pack(anchor="w")

    tk.Label(
        box, text=value,
        bg=WHITE, fg=BLUE,
        font=("Arial", 19, "bold")
    ).pack(anchor="w", pady=5)


card("Total Records", str(len(df)))
card("Best Accuracy", f"{accuracy*100:.2f}%")
card("Best C", str(grid.best_params_["svm__C"]))
card("Best Gamma", str(grid.best_params_["svm__gamma"]))


# Tabs
notebook = ttk.Notebook(main)
notebook.pack(fill="both", expand=True, padx=20, pady=10)

def add_tab(name):
    frame = tk.Frame(notebook, bg=WHITE)
    notebook.add(frame, text=name)
    return frame

def show_graph(frame, fig):
    fig.tight_layout()
    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)


# Overview
tab1 = add_tab("Overview")

info = f"""
HEART DISEASE DATASET

Total Records: {len(df)}
Total Features: {X.shape[1]}
Training Records: {len(X_train)}
Testing Records: {len(X_test)}

ALGORITHM
Support Vector Machine (RBF Kernel)

GRID SEARCH
Best Parameters: {grid.best_params_}

MODEL PERFORMANCE
Accuracy: {accuracy*100:.2f}%
ROC AUC: {roc_auc:.3f}

Classes:
0 - No Heart Disease
1 - Heart Disease
"""

tk.Label(
    tab1, text=info,
    font=("Arial", 12),
    bg=WHITE, fg="#1E293B",
    justify="left"
).pack(anchor="w", padx=30, pady=30)


# Grid Search Heatmap
tab2 = add_tab("Grid Search Heatmap")

results = pd.DataFrame(grid.cv_results_)

heatmap = results.pivot(
    index="param_svm__gamma",
    columns="param_svm__C",
    values="mean_test_score"
)

fig, ax = plt.subplots(figsize=(7, 5))

im = ax.imshow(heatmap, cmap="Blues")

ax.set_xticks(range(len(heatmap.columns)))
ax.set_xticklabels(heatmap.columns)

ax.set_yticks(range(len(heatmap.index)))
ax.set_yticklabels(heatmap.index)

ax.set_xlabel("C Values")
ax.set_ylabel("Gamma Values")
ax.set_title("Grid Search Accuracy Heatmap")

for i in range(len(heatmap.index)):
    for j in range(len(heatmap.columns)):
        ax.text(j, i, f"{heatmap.iloc[i,j]:.2f}",
                ha="center", va="center")

fig.colorbar(im, ax=ax, label="CV Accuracy")
show_graph(tab2, fig)


# Confusion Matrix
tab3 = add_tab("Confusion Matrix")

fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(cm, cmap="Blues")

ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["No Disease", "Disease"])
ax.set_yticklabels(["No Disease", "Disease"])

for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j],
                ha="center", va="center")

fig.colorbar(im, ax=ax)
show_graph(tab3, fig)


# ROC Curve
tab4 = add_tab("ROC Curve")

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", linewidth=2)
ax.plot([0, 1], [0, 1], "k--")

ax.set_title("ROC Curve")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend()
ax.grid(alpha=0.3)

show_graph(tab4, fig)


# Accuracy Graph
tab5 = add_tab("Model Accuracy")

fig, ax = plt.subplots(figsize=(7, 5))

ax.bar(
    ["SVM (RBF)"],
    [accuracy * 100],
    color=BLUE,
    width=0.4
)

ax.set_ylim(0, 100)
ax.set_ylabel("Accuracy (%)")
ax.set_title("SVM Model Accuracy")
ax.text(0, accuracy*100 + 1,
        f"{accuracy*100:.2f}%",
        ha="center", fontweight="bold")
ax.grid(axis="y", alpha=0.3)

show_graph(tab5, fig)


# Classification Report
tab6 = add_tab("Classification Report")

report = classification_report(
    y_test, pred,
    target_names=["No Disease", "Heart Disease"]
)

text_box = ScrolledText(
    tab6, font=("Consolas", 11),
    bg="#F8FAFC"
)
text_box.pack(fill="both", expand=True, padx=20, pady=20)
text_box.insert("1.0", report)
text_box.configure(state="disabled")


root.mainloop()
