"""Shared helpers: seeding and metric computation (steps 4-6)."""

import random

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def set_seed(seed: int) -> None:
    """Call this once per run — required for the 3-seed (42, 7, 2026) rule."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """
    y_true, y_pred: 0/1 arrays.
    y_prob: predicted probability of class 1 (bleached) — used for ROC-AUC.

    Returns accuracy, precision, recall, specificity, f1, roc_auc —
    exactly the columns the shared results.csv format requires.
    Recall on "bleached" (class 1) is the headline metric per the brief.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)  # sensitivity on bleached
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        # happens if a batch/test-set has only one class present
        auc = float("nan")

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": auc,
    }
