import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

# ✅ FIXED: 3 CLASS LABELS
LABEL_NAMES = ["Normal", "Abnormal", "Attack"]


def evaluate(y_test, y_pred, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("   EVALUATION RESULTS")
    print("=" * 60)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1 Score : {f1:.4f}")

    print("\n Classification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],   
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0
    ))

    # -------------------------
    # CONFUSION MATRIX
    # -------------------------
    cm = confusion_matrix(y_test, y_pred, labels=[0,1,2])

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=150)
    plt.close()

    print(f"\n Confusion matrix saved → {save_dir}/confusion_matrix.png")

    return acc, f1