# Model results

Random Forest (100 trees, `class_weight="balanced_subsample"`), stratified 80/20 split,
random_state=42. Dataset: 284,807 transactions, 492 fraud (0.173%).
The test set contains 98 fraud cases.

## Fraud-class performance (threshold 0.5)

| Metric | Value |
|---|---|
| Precision | 0.9600 |
| Recall | 0.7347 |
| F1-score | 0.8324 |
| ROC-AUC | 0.9529 |
| PR-AUC | 0.8597 |

Confusion matrix: TN=56861, FP=3, FN=26, TP=72

## Full classification report

```
              precision    recall  f1-score   support

     Genuine     0.9995    0.9999    0.9997     56864
       Fraud     0.9600    0.7347    0.8324        98

    accuracy                         0.9995     56962
   macro avg     0.9798    0.8673    0.9161     56962
weighted avg     0.9995    0.9995    0.9995     56962

```

## Effect of the decision threshold

|   threshold |   precision |   recall |     f1 |
|------------:|------------:|---------:|-------:|
|      0.2000 |      0.8586 |   0.8673 | 0.8629 |
|      0.3000 |      0.9318 |   0.8367 | 0.8817 |
|      0.4000 |      0.9383 |   0.7755 | 0.8492 |
|      0.5000 |      0.9600 |   0.7347 | 0.8324 |
|      0.6000 |      0.9726 |   0.7245 | 0.8304 |
|      0.7000 |      0.9697 |   0.6531 | 0.7805 |

![Confusion matrix](confusion_matrix.png)
![Precision-Recall curve](pr_curve.png)
