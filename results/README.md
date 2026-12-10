# results/

Result tables only (CSV). Each role writes to its own subfolder so files never clash.

Results file columns:
`run, model, attention, variant, train_on, test_on, seed, accuracy, precision, recall, specificity, f1, roc_auc`

Predictions file columns (one row per image):
`path, label, pred, p_bleached`
