

import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve
)

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

C_VALUES = [0.01, 0.1, 1, 10, 100]

results = []
models = []

for c in C_VALUES:
    model = SVC(kernel="linear", C=c)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results.append({
        "C": c,
        "Accuracy": accuracy_score(y_test, predictions),
        "Support Vectors": len(model.support_vectors_)
    })

    models.append(model)

# Main model
best_model = models[2]  # C = 1

y_pred = best_model.predict(X_test)
y_score = best_model.decision_function(X_test)

accuracy = accuracy_score(y_test, y_pred)
support_count = len(best_model.support_vectors_)

BG = "#F3F6FB"
SIDEBAR = "#172554"
PRIMARY = "#2563EB"
WHITE = "#FFFFFF"
TEXT = "#1E293B"
MUTED = "#64748B"

root = tk.Tk()

root.title("SVM - Breast Cancer Classification")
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
    padding=[15, 9],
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
    text="BREAST CANCER\nCLASSIFICATION",
    font=("Segoe UI", 12, "bold"),
    bg=SIDEBAR,
    fg=WHITE,
    justify="left"
).pack(padx=20, anchor="w")

tk.Label(
    sidebar,
    text="\nAlgorithm\nSupport Vector Machine\n\nKernel\nLinear Kernel\n\nDataset\nBreast Cancer Wisconsin\n\nC Values\n0.01, 0.1, 1, 10, 100",
    font=("Segoe UI", 10),
    bg=SIDEBAR,
    fg="#CBD5E1",
    justify="left"
).pack(padx=20, anchor="w", pady=15)

tk.Label(
    sidebar,
    text="PRACTICAL 10",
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
    text="SVM Analysis Dashboard",
    font=("Segoe UI", 23, "bold"),
    bg=BG,
    fg=TEXT
).pack(anchor="w")

tk.Label(
    header,
    text="Hard Margin and Soft Margin Classification",
    font=("Segoe UI", 11),
    bg=BG,
    fg=MUTED
).pack(anchor="w", pady=5)

cards = tk.Frame(main, bg=BG)
cards.pack(fill="x", padx=25, pady=10)


def create_card(title, value, subtitle):
    card = tk.Frame(
        cards,
        bg=WHITE,
        highlightbackground="#E2E8F0",
        highlightthickness=1
    )

    card.pack(side="left", fill="both", expand=True, padx=6)

    tk.Label(
        card,
        text=title,
        font=("Segoe UI", 10),
        bg=WHITE,
        fg=MUTED
    ).pack(anchor="w", padx=15, pady=(15, 5))

    tk.Label(
        card,
        text=value,
        font=("Segoe UI", 20, "bold"),
        bg=WHITE,
        fg=PRIMARY
    ).pack(anchor="w", padx=15)

    tk.Label(
        card,
        text=subtitle,
        font=("Segoe UI", 9),
        bg=WHITE,
        fg=MUTED
    ).pack(anchor="w", padx=15, pady=(3, 15))


create_card("Total Records", str(len(X)), "Breast cancer samples")
create_card("Total Features", str(X.shape[1]), "Numerical features")
create_card("Model Accuracy", f"{accuracy*100:.2f}%", "Linear SVM (C=1)")
create_card("Support Vectors", str(support_count), "C=1 model")

notebook = ttk.Notebook(main)
notebook.pack(fill="both", expand=True, padx=25, pady=15)


def create_tab(title):
    frame = tk.Frame(notebook, bg=WHITE)
    notebook.add(frame, text=title)
    return frame


# Dashboard tab
dashboard = create_tab("Overview")

tk.Label(
    dashboard,
    text="Dataset Overview",
    font=("Segoe UI", 17, "bold"),
    bg=WHITE,
    fg=TEXT
).pack(anchor="w", padx=25, pady=(25, 10))

overview = (
    "Dataset: Breast Cancer Wisconsin Dataset\n\n"
    f"Total Records: {len(X)}\n"
    f"Total Features: {X.shape[1]}\n"
    f"Training Records: {len(X_train)}\n"
    f"Testing Records: {len(X_test)}\n\n"
    "Classification Classes:\n"
    "• Malignant (Cancerous)\n"
    "• Benign (Non-cancerous)\n\n"
    "Algorithm: Support Vector Machine\n"
    "Kernel: Linear\n"
    "Selected C Value: 1\n\n"
    f"Model Accuracy: {accuracy*100:.2f}%\n"
    f"Support Vectors: {support_count}\n\n"
    "Hard Margin: Uses a strict separating boundary "
    "when the data is linearly separable.\n\n"
    "Soft Margin: Allows some classification errors "
    "to improve generalization."
)

tk.Label(
    dashboard,
    text=overview,
    font=("Segoe UI", 11),
    bg=WHITE,
    fg=TEXT,
    justify="left"
).pack(anchor="w", padx=25, pady=10)

def show_graph(frame, fig):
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
    fig.tight_layout()
    return fig, ax

tab1 = create_tab("Accuracy Comparison")

fig, ax = new_figure()

ax.plot(
    C_VALUES,
    [r["Accuracy"] * 100 for r in results],
    marker="o",
    linewidth=2.5
)

ax.set_xscale("log")
ax.set_title("SVM Accuracy for Different C Values")
ax.set_xlabel("C Values")
ax.set_ylabel("Accuracy (%)")
ax.grid(True, alpha=0.3)

show_graph(tab1, fig)

tab2 = create_tab("Support Vectors")

fig, ax = new_figure()

ax.plot(
    C_VALUES,
    [r["Support Vectors"] for r in results],
    marker="o",
    linewidth=2.5
)

ax.set_xscale("log")
ax.set_title("Number of Support Vectors")
ax.set_xlabel("C Values")
ax.set_ylabel("Number of Support Vectors")
ax.grid(True, alpha=0.3)

show_graph(tab2, fig)

tab3 = create_tab("Confusion Matrix")

fig, ax = new_figure()

cm = confusion_matrix(y_test, y_pred)

im = ax.imshow(cm, cmap="Blues")

ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(data.target_names)
ax.set_yticklabels(data.target_names)

for i in range(2):
    for j in range(2):
        ax.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            fontsize=13,
            color="black"
        )

fig.colorbar(im, ax=ax)
show_graph(tab3, fig)


tab4 = create_tab("ROC Curve")

fig, ax = new_figure()

fpr, tpr, thresholds = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)

ax.plot(
    fpr,
    tpr,
    linewidth=2.5,
    label=f"ROC AUC = {roc_auc:.3f}"
)

ax.plot([0, 1], [0, 1], linestyle="--")

ax.set_title("Receiver Operating Characteristic")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend()
ax.grid(True, alpha=0.3)

show_graph(tab4, fig)

tab5 = create_tab("Precision Recall")

fig, ax = new_figure()

precision, recall, thresholds = precision_recall_curve(
    y_test, y_score
)

ax.plot(recall, precision, linewidth=2.5)

ax.set_title("Precision-Recall Curve")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.grid(True, alpha=0.3)

show_graph(tab5, fig)

tab6 = create_tab("Decision Boundary")

# Select two features for visualization
X_visual = X_train[:, [0, 1]]

visual_model = SVC(kernel="linear", C=1)
visual_model.fit(X_visual, y_train)

x_min, x_max = X_visual[:, 0].min() - 1, X_visual[:, 0].max() + 1
y_min, y_max = X_visual[:, 1].min() - 1, X_visual[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 250),
    np.linspace(y_min, y_max, 250)
)

Z = visual_model.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = Z.reshape(xx.shape)

fig, ax = new_figure()

ax.contourf(
    xx, yy, Z,
    alpha=0.2,
    cmap="coolwarm"
)

ax.scatter(
    X_visual[:, 0],
    X_visual[:, 1],
    c=y_train,
    cmap="coolwarm",
    edgecolors="k",
    s=25,
    alpha=0.6
)

ax.scatter(
    visual_model.support_vectors_[:, 0],
    visual_model.support_vectors_[:, 1],
    s=100,
    facecolors="none",
    edgecolors="black",
    linewidths=1.5,
    label="Support Vectors"
)

ax.set_title("SVM Decision Boundary and Support Vectors")
ax.set_xlabel("Mean Radius (Scaled)")
ax.set_ylabel("Mean Texture (Scaled)")
ax.legend()

show_graph(tab6, fig)


tab8 = create_tab("Hard vs Soft Margin")

# Use two features for visualization
X_margin = X_train[:, [0, 1]]

# Large C approximates hard margin
hard_model = SVC(kernel="linear", C=100000)
hard_model.fit(X_margin, y_train)

# Small C represents soft margin
soft_model = SVC(kernel="linear", C=0.01)
soft_model.fit(X_margin, y_train)

# Create mesh grid
x_min, x_max = X_margin[:, 0].min() - 1, X_margin[:, 0].max() + 1
y_min, y_max = X_margin[:, 1].min() - 1, X_margin[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 250),
    np.linspace(y_min, y_max, 250)
)

# Create side-by-side graphs
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

fig.patch.set_facecolor("white")

for ax, model, title in [
    (axes[0], hard_model, "Hard-Margin Approximation (C=100000)"),
    (axes[1], soft_model, "Soft Margin (C=0.01)")
]:

    Z = model.decision_function(
        np.c_[xx.ravel(), yy.ravel()]
    ).reshape(xx.shape)

    # Decision boundary and margin lines
    ax.contour(
        xx, yy, Z,
        levels=[-1, 0, 1],
        colors=["blue", "black", "blue"],
        linestyles=["--", "-", "--"]
    )

    # Data points
    ax.scatter(
        X_margin[:, 0],
        X_margin[:, 1],
        c=y_train,
        cmap="coolwarm",
        edgecolors="k",
        s=25,
        alpha=0.6
    )

    # Highlight support vectors
    ax.scatter(
        model.support_vectors_[:, 0],
        model.support_vectors_[:, 1],
        s=100,
        facecolors="none",
        edgecolors="green",
        linewidths=1.5,
        label="Support Vectors"
    )

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Mean Radius (Scaled)")
    ax.set_ylabel("Mean Texture (Scaled)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

fig.suptitle("Comparison of Hard and Soft Margin SVM", fontsize=13)
fig.tight_layout()

show_graph(tab8, fig)


# Print comparison
print("\nHARD VS SOFT MARGIN COMPARISON")

for name, model in [
    ("Hard-Margin Approximation", hard_model),
    ("Soft Margin", soft_model)
]:
    predictions = model.predict(X_margin)

    print("\n", name)
    print("C Value:", model.C)
    print("Training Accuracy:",
          round(accuracy_score(y_train, predictions) * 100, 2), "%")
    print("Support Vectors:", len(model.support_vectors_))


tab7 = create_tab("Classification Report")

tk.Label(
    tab7,
    text="Model Performance Report (C = 1)",
    font=("Segoe UI", 16, "bold"),
    bg=WHITE,
    fg=TEXT
).pack(anchor="w", padx=20, pady=20)

report_text = classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
)

report_box = ScrolledText(
    tab7,
    font=("Consolas", 11),
    height=15,
    bg="#F8FAFC",
    fg=TEXT
)

report_box.pack(fill="both", expand=True, padx=20, pady=10)

report_box.insert("1.0", report_text)
report_box.configure(state="disabled")

root.mainloop()
