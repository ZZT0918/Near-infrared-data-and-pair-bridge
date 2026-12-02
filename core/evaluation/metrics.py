"""评估指标"""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from core.constants import COMPOSITE_WEIGHTS


def compute_metrics(y_true, y_pred) -> dict:
    """计算所有评估指标"""
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    comp = (COMPOSITE_WEIGHTS["Accuracy"] * acc +
           COMPOSITE_WEIGHTS["Balanced_Accuracy"] * bal +
           COMPOSITE_WEIGHTS["F1_Macro"] * f1)
    return {
        "Accuracy": round(acc, 4),
        "Balanced_Accuracy": round(bal, 4),
        "F1_Macro": round(f1, 4),
        "Composite": round(comp, 4)
    }
