# Equipment Failure Predictor

A machine learning project built on the **AI4I 2020 Predictive Maintenance Dataset** to predict industrial milling machine failures (`Machine failure`) and analyze failure modes (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).

## Files in This Repository
* `ai4i-2020-predictive-maintenance.ipynb` — Complete data preprocessing, feature engineering, model training, threshold tuning, and evaluation notebook.
* `equipment_failure_model.pkl` — Trained Random Forest classifier serialized with `joblib`.
* `ai4i2020.csv` — Dataset containing 10,000 machine telemetry records and 14 features.

## Approach & Models
* **Feature Engineering:** Created domain features including temperature difference (`Process temperature - Air temperature`), mechanical power proxy (`Rotational speed * Torque`), and tool wear torque (`Tool wear * Torque`).
* **Class Imbalance Handling:** Used stratified train-test splitting (80/20) and `class_weight="balanced"` to handle rare failure events.
* **Models Evaluated:** Logistic Regression (with `StandardScaler`) and Random Forest Classifier (`n_estimators=200`), evaluated using ROC-AUC, Precision, Recall, and F1-score across multiple probability thresholds.

## How to Load the Saved Model
```python
import joblib

model = joblib.load("equipment_failure_model.pkl")
predictions = model.predict(X_test)
