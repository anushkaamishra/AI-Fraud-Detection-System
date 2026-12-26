"""
Train and evaluate the fraud-detection Random Forest.

The dataset is extremely imbalanced (~0.17% fraud), so accuracy alone is
misleading: a model that predicts "genuine" every time scores ~99.8%.
This script therefore
  * uses a stratified train/test split,
  * re-weights the classes inside each tree (class_weight),
  * reports precision / recall / F1 / ROC-AUC / PR-AUC for the fraud class,
  * shows how the decision threshold changes precision and recall,
  * saves the model plus a results/ folder (metrics.md, metrics.json,
    confusion matrix and precision-recall curve) you can commit to GitHub.

Usage:
    python train.py                      # expects creditcard.csv next to this file
    python train.py path/to/data.csv
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATA_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("creditcard.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- data
print(f"Loading dataset from {DATA_PATH} ...")
df = pd.read_csv(DATA_PATH)

n_total = len(df)
n_fraud = int(df["Class"].sum())
print(f"Rows: {n_total:,} | Fraud: {n_fraud:,} ({n_fraud / n_total:.3%})")

X = df.drop("Class", axis=1)
y = df["Class"]

# stratify keeps the same fraud ratio in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows "
      f"({int(y_test.sum())} fraud cases in test)")

# --------------------------------------------------------------- model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    class_weight="balanced_subsample",  # handles the class imbalance
    n_jobs=-1,
)

print("Training model (this can take a few minutes)...")
model.fit(X_train, y_train)
print("Training completed!")

# ---------------------------------------------------------- evaluation
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)  # same 0.5 rule the Streamlit app uses

report = classification_report(
    y_test, y_pred, target_names=["Genuine", "Fraud"], digits=4, zero_division=0
)
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("\n=== Classification report (threshold = 0.5) ===")
print(report)
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC (average precision): {pr_auc:.4f}")
print(f"Confusion matrix -> TN={tn}  FP={fp}  FN={fn}  TP={tp}")

# how the threshold trades precision against recall
threshold_rows = []
for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
    pred_t = (y_prob >= t).astype(int)
    threshold_rows.append({
        "threshold": t,
        "precision": precision_score(y_test, pred_t, zero_division=0),
        "recall": recall_score(y_test, pred_t, zero_division=0),
        "f1": f1_score(y_test, pred_t, zero_division=0),
    })
threshold_df = pd.DataFrame(threshold_rows)
print("\n=== Effect of decision threshold (fraud class) ===")
print(threshold_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# --------------------------------------------------------------- plots
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Genuine", "Fraud"], cmap="Blues", ax=ax
)
ax.set_title("Confusion matrix (threshold 0.5)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=ax)
ax.set_title(f"Precision-Recall curve (PR-AUC = {pr_auc:.3f})")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "pr_curve.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------- results files
fraud_precision = precision_score(y_test, y_pred, zero_division=0)
fraud_recall = recall_score(y_test, y_pred, zero_division=0)
fraud_f1 = f1_score(y_test, y_pred, zero_division=0)

metrics = {
    "dataset_rows": n_total,
    "fraud_rows": n_fraud,
    "fraud_percentage": round(100 * n_fraud / n_total, 3),
    "test_rows": int(len(y_test)),
    "test_fraud_cases": int(y_test.sum()),
    "threshold": 0.5,
    "fraud_precision": round(fraud_precision, 4),
    "fraud_recall": round(fraud_recall, 4),
    "fraud_f1": round(fraud_f1, 4),
    "roc_auc": round(roc_auc, 4),
    "pr_auc": round(pr_auc, 4),
    "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
}
(RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

try:
    threshold_md = threshold_df.to_markdown(index=False, floatfmt=".4f")
except ImportError:  # tabulate not installed
    threshold_md = "```\n" + threshold_df.to_string(index=False) + "\n```"

md = f"""# Model results

Random Forest (100 trees, `class_weight="balanced_subsample"`), stratified 80/20 split,
random_state={RANDOM_STATE}. Dataset: {n_total:,} transactions, {n_fraud:,} fraud ({n_fraud / n_total:.3%}).
The test set contains {int(y_test.sum())} fraud cases.

## Fraud-class performance (threshold 0.5)

| Metric | Value |
|---|---|
| Precision | {fraud_precision:.4f} |
| Recall | {fraud_recall:.4f} |
| F1-score | {fraud_f1:.4f} |
| ROC-AUC | {roc_auc:.4f} |
| PR-AUC | {pr_auc:.4f} |

Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}

## Full classification report

```
{report}
```

## Effect of the decision threshold

{threshold_md}

![Confusion matrix](confusion_matrix.png)
![Precision-Recall curve](pr_curve.png)
"""
(RESULTS_DIR / "metrics.md").write_text(md)

# --------------------------------------------------------- save model
joblib.dump(model, "fraud_model.pkl", compress=3)
print("\nModel Saved Successfully!")
print(f"Results written to {RESULTS_DIR}/ (metrics.md, metrics.json, plots).")
