import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    f1_score
)

URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/wine-quality/"
    "winequality-red.csv"
)

try:
    df = pd.read_csv(URL, sep=";")
except Exception as e:
    raise SystemExit(
        "Unable to download dataset. Check your internet connection.\n"
        + str(e)
    )

# Binary quality classification
# 0 = Lower quality, 1 = Good quality

X = df.drop("quality", axis=1)
y = (df["quality"] >= 6).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rbf_model = SVC(
    kernel="rbf",
    C=1,
    gamma="scale"
)

poly_model = SVC(
    kernel="poly",
    C=1,
    degree=3,
    gamma="scale"
)

rbf_model.fit(X_train_scaled, y_train)
poly_model.fit(X_train_scaled, y_train)

# Predictions
rbf_pred = rbf_model.predict(X_test_scaled)
poly_pred = poly_model.predict(X_test_scaled)

# Decision scores
rbf_score = rbf_model.decision_function(X_test_scaled)
poly_score = poly_model.decision_function(X_test_scaled)

# Accuracy
rbf_accuracy = accuracy_score(y_test, rbf_pred)
poly_accuracy = accuracy_score(y_test, poly_pred)

# F1 scores
rbf_f1 = f1_score(y_test, rbf_pred)
poly_f1 = f1_score(y_test, poly_pred)

BG = "#F3F6FB"
SIDEBAR = "#172554"
PRIMARY = "#2563EB"
WHITE = "#FFFFFF"
TEXT = "#1E293B"
MUTED = "#64748B"

root = tk.Tk()

root.title("SVM Kernel Classification - Wine Quality")
root.geometry("1250x780")
root.minsize(1000, 650)
root.configure(bg=BG)

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "TNotebook",
    background=BG,
    borderwidth=0
)

style.configure(
    "TNotebook.Tab",
    padding=[13, 9],
    background="#E2E8F0",
    foreground=TEXT,
    font=("Segoe UI", 10, "bold")
)

style.map(
    "TNotebook.Tab",
    background=[("selected", WHITE)],
    foreground=[("selected", PRIMARY)]
)

sidebar = tk.Frame(root, bg=SIDEBAR, width=230)
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

tk.Label(
    sidebar,
    text="SVM PROJECT",
    font=("Segoe UI", 19, "bold"),
    bg=SIDEBAR,
    fg=WHITE
).pack(pady=(35, 5))

tk.Label(
    sidebar,
    text="Machine Learning",
    font=("Segoe UI", 10),
    bg=SIDEBAR,
    fg="#93C5FD"
).pack(pady=(0, 35))

tk.Label(
    sidebar,
    text="WINE QUALITY\nCLASSIFICATION",
    font=("Segoe UI", 12, "bold"),
    bg=SIDEBAR,
    fg=WHITE,
    justify="left"
).pack(padx=20, anchor="w")

tk.Label(
    sidebar,
    text=(
        "\nAlgorithm\nSupport Vector Machine\n\n"
        "Kernels\nRBF\nPolynomial\n\n"
        "Dataset\nRed Wine Quality\n\n"
        "Classification\nGood / Lower Quality"
    ),
    font=("Segoe UI", 10),
    bg=SIDEBAR,
    fg="#CBD5E1",
    justify="left"
).pack(padx=20, anchor="w", pady=15)

tk.Label(
    sidebar,
    text="PRACTICAL 11",
    font=("Segoe UI", 10, "bold"),
    bg=SIDEBAR,
    fg="#93C5FD"
).pack(side="bottom", pady=25)

main = tk.Frame(root, bg=BG)
main.pack(side="left", fill="both", expand=True)

header = tk.Frame(main, bg=BG)
header.pack(fill="x", padx=25, pady=20)

tk.Label(
    header,
    text="SVM Kernel Analysis Dashboard",
    font=("Segoe UI", 22, "bold"),
    bg=BG,
    fg=TEXT
).pack(anchor="w")

tk.Label(
    header,
    text="RBF vs Polynomial Kernel Classification",
    font=("Segoe UI", 11),
    bg=BG,
    fg=MUTED
).pack(anchor="w", pady=5)


# ---------------- DASHBOARD CARDS ----------------

cards = tk.Frame(main, bg=BG)
cards.pack(fill="x", padx=25, pady=10)


def create_card(title, value, subtitle):

    card = tk.Frame(
        cards,
        bg=WHITE,
        highlightbackground="#E2E8F0",
        highlightthickness=1
    )

    card.pack(
        side="left",
        fill="both",
        expand=True,
        padx=6
    )

    tk.Label(
        card,
        text=title,
        font=("Segoe UI", 10),
        bg=WHITE,
        fg=MUTED
    ).pack(anchor="w", padx=12, pady=(12, 4))

    tk.Label(
        card,
        text=value,
        font=("Segoe UI", 19, "bold"),
        bg=WHITE,
        fg=PRIMARY
    ).pack(anchor="w", padx=12)

    tk.Label(
        card,
        text=subtitle,
        font=("Segoe UI", 9),
        bg=WHITE,
        fg=MUTED
    ).pack(anchor="w", padx=12, pady=(3, 12))


create_card(
    "Total Records",
    str(len(df)),
    "Red wine samples"
)

create_card(
    "Total Features",
    str(X.shape[1]),
    "Chemical properties"
)

create_card(
    "RBF Accuracy",
    f"{rbf_accuracy*100:.2f}%",
    "RBF Kernel"
)

create_card(
    "Poly Accuracy",
    f"{poly_accuracy*100:.2f}%",
    "Polynomial Kernel"
)

notebook = ttk.Notebook(main)
notebook.pack(fill="both", expand=True, padx=25, pady=15)


def create_tab(title):

    frame = tk.Frame(notebook, bg=WHITE)
    notebook.add(frame, text=title)
    return frame

overview_tab = create_tab("Overview")

tk.Label(
    overview_tab,
    text="Wine Quality Dataset Overview",
    font=("Segoe UI", 17, "bold"),
    bg=WHITE,
    fg=TEXT
).pack(anchor="w", padx=25, pady=(25, 10))

overview_text = (
    "Dataset: Red Wine Quality Dataset\n\n"
    f"Total Records: {len(df)}\n"
    f"Total Features: {X.shape[1]}\n"
    f"Training Records: {len(X_train)}\n"
    f"Testing Records: {len(X_test)}\n\n"
    "Classification Classes:\n"
    "0 - Lower Quality (Quality below 6)\n"
    "1 - Good Quality (Quality 6 or above)\n\n"
    "Algorithms:\n"
    "1. SVM with RBF Kernel\n"
    "2. SVM with Polynomial Kernel (Degree 3)\n\n"
    f"RBF Accuracy: {rbf_accuracy*100:.2f}%\n"
    f"Polynomial Accuracy: {poly_accuracy*100:.2f}%\n\n"
    f"RBF Support Vectors: {len(rbf_model.support_vectors_)}\n"
    f"Polynomial Support Vectors: {len(poly_model.support_vectors_)}"
)

tk.Label(
    overview_tab,
    text=overview_text,
    font=("Segoe UI", 11),
    bg=WHITE,
    fg=TEXT,
    justify="left"
).pack(anchor="w", padx=25, pady=10)

def show_graph(frame, fig):

    fig.tight_layout()

    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.draw()

    canvas.get_tk_widget().pack(
        fill="both",
        expand=True,
        padx=10,
        pady=10
    )

def new_figure():

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    return fig, ax

tab1 = create_tab("Accuracy Comparison")

fig, ax = new_figure()

kernels = ["RBF", "Polynomial"]
accuracies = [
    rbf_accuracy * 100,
    poly_accuracy * 100
]

bars = ax.bar(
    kernels,
    accuracies,
    color=["#2563EB", "#0D9488"],
    width=0.5
)

ax.set_title("Accuracy Comparison of SVM Kernels")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)
ax.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, accuracies):

    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center",
        fontweight="bold"
    )

show_graph(tab1, fig)

tab2 = create_tab("Confusion Matrix")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
fig.patch.set_facecolor("white")

for ax, model_pred, title in [
    (axes[0], rbf_pred, "RBF Confusion Matrix"),
    (axes[1], poly_pred, "Polynomial Confusion Matrix")
]:

    cm = confusion_matrix(y_test, model_pred)

    im = ax.imshow(cm, cmap="Blues")

    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Lower", "Good"])
    ax.set_yticklabels(["Lower", "Good"])

    for i in range(2):
        for j in range(2):

            ax.text(
                j, i, cm[i, j],
                ha="center",
                va="center",
                fontsize=12,
                color="black"
            )

fig.tight_layout()
show_graph(tab2, fig)

tab3 = create_tab("ROC Curve")

fig, ax = new_figure()

for score, name in [
    (rbf_score, "RBF"),
    (poly_score, "Polynomial")
]:

    fpr, tpr, _ = roc_curve(y_test, score)

    roc_auc = auc(fpr, tpr)

    ax.plot(
        fpr,
        tpr,
        linewidth=2.5,
        label=f"{name} (AUC={roc_auc:.3f})"
    )

ax.plot([0, 1], [0, 1], "k--")

ax.set_title("ROC Curve Comparison")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend()
ax.grid(alpha=0.3)

show_graph(tab3, fig)

tab4 = create_tab("Precision Recall")

fig, ax = new_figure()

for score, name in [
    (rbf_score, "RBF"),
    (poly_score, "Polynomial")
]:

    precision, recall, _ = precision_recall_curve(
        y_test, score
    )

    ax.plot(
        recall,
        precision,
        linewidth=2.5,
        label=name
    )

ax.set_title("Precision-Recall Comparison")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.legend()
ax.grid(alpha=0.3)

show_graph(tab4, fig)

tab5 = create_tab("Support Vectors")

fig, ax = new_figure()

sv_counts = [
    len(rbf_model.support_vectors_),
    len(poly_model.support_vectors_)
]

bars = ax.bar(
    kernels,
    sv_counts,
    color=["#2563EB", "#0D9488"],
    width=0.5
)

ax.set_title("Support Vector Comparison")
ax.set_ylabel("Number of Support Vectors")
ax.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, sv_counts):

    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 2,
        str(value),
        ha="center",
        fontweight="bold"
    )

show_graph(tab5, fig)

# Reduce training data to two dimensions for visualization
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_train_scaled)

def plot_margin(frame, kernel, title, color):

    model = SVC(
        kernel=kernel,
        C=1,
        gamma="scale",
        degree=3
    )

    model.fit(X_pca, y_train)

    x_min = X_pca[:, 0].min() - 1
    x_max = X_pca[:, 0].max() + 1

    y_min = X_pca[:, 1].min() - 1
    y_max = X_pca[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 250),
        np.linspace(y_min, y_max, 250)
    )

    Z = model.decision_function(
        np.c_[xx.ravel(), yy.ravel()]
    ).reshape(xx.shape)

    fig, ax = new_figure()

    ax.contourf(
        xx, yy, Z,
        levels=30,
        cmap="coolwarm",
        alpha=0.25
    )

    # Decision boundary and margin levels
    ax.contour(
        xx, yy, Z,
        levels=[-1, 0, 1],
        colors=[color, "black", color],
        linestyles=["--", "-", "--"]
    )

    # Data points
    ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=y_train,
        cmap="coolwarm",
        edgecolors="k",
        s=20,
        alpha=0.55
    )

    # Support vectors
    ax.scatter(
        model.support_vectors_[:, 0],
        model.support_vectors_[:, 1],
        s=100,
        facecolors="none",
        edgecolors="green",
        linewidths=1.5,
        label="Support Vectors"
    )

    ax.set_title(title)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(fontsize=8)

    show_graph(frame, fig)


# RBF margin
tab6 = create_tab("RBF Margin")

plot_margin(
    tab6,
    "rbf",
    "RBF Kernel - Decision Boundary and Margins",
    "blue"
)


# Polynomial margin
tab7 = create_tab("Polynomial Margin")

plot_margin(
    tab7,
    "poly",
    "Polynomial Kernel - Decision Boundary and Margins",
    "red"
)

tab8 = create_tab("Classification Report")

tk.Label(
    tab8,
    text="RBF Kernel Classification Report",
    font=("Segoe UI", 15, "bold"),
    bg=WHITE,
    fg=TEXT
).pack(anchor="w", padx=20, pady=(15, 5))

tk.Label(
    tab8,
    text="Polynomial Kernel Classification Report",
    font=("Segoe UI", 15, "bold"),
    bg=WHITE,
    fg=TEXT
).pack(anchor="w", padx=20, pady=(15, 5))

report_box = ScrolledText(
    tab8,
    font=("Consolas", 10),
    bg="#F8FAFC",
    fg=TEXT,
    height=20
)

report_box.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=10
)

rbf_report = classification_report(
    y_test,
    rbf_pred,
    target_names=["Lower Quality", "Good Quality"]
)

poly_report = classification_report(
    y_test,
    poly_pred,
    target_names=["Lower Quality", "Good Quality"]
)

report_box.insert(
    "end",
    "========== RBF KERNEL ==========\n\n"
    + rbf_report
    + "\n\n========== POLYNOMIAL KERNEL ==========\n\n"
    + poly_report
)

report_box.configure(state="disabled")

root.mainloop()
