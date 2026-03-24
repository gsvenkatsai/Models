# evaluate.py

# this answers how well did the models perform
# it takes trained models, runs predications on all 3 splits and compute metrics
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from data_loader import load_iris_data, load_house_data
from models import train_classification_models, train_regression_models
# Two groups:

# **Classification metrics:**
# - `accuracy_score` → % correct predictions
# - `precision_score` → of all predicted positive, how many actually positive
# - `recall_score` → of all actual positive, how many did we catch
# - `f1_score` → harmonic mean of precision and recall
# - `roc_auc_score` → area under ROC curve

# **Regression metrics:**
# - `mean_squared_error` → average squared error
# - `mean_absolute_error` → average absolute error
# - `r2_score` → how well model explains variance in data

def evaluate_classifier(model, data, model_name):
    """
    Computes classification metrics on train, val, test splits.
    Returns a list of dicts — one row per split.
    """
    splits = {
        "Train": (data["X_train"], data["y_train"]),
        "Val"  : (data["X_val"],   data["y_val"]),
        "Test" : (data["X_test"],  data["y_test"]),
    }

    rows = []
    for split_name, (X, y) in splits.items():
        y_pred = model.predict(X) # to get model predictions
        rows.append({
            "Model"    : model_name,
            "Split"    : split_name,
            "Accuracy" : round(accuracy_score(y, y_pred), 4),
            "Precision": round(precision_score(y, y_pred, average="macro", zero_division=0), 4),
            # macro - compute per class, average equally - all classes matter equally
            # zero division - if model never predicts instead of throwing error it tell to predict zero
            "Recall"   : round(recall_score(y, y_pred, average="macro", zero_division=0), 4),
            "F1"       : round(f1_score(y, y_pred, average="macro", zero_division=0), 4),
        })
    return rows


def evaluate_regressor(model, data, model_name):
    """
    Computes regression metrics on train, val, test splits.
    Returns a list of dicts — one row per split.
    """
    splits = {
        "Train": (data["X_train"], data["y_train"]),
        "Val"  : (data["X_val"],   data["y_val"]),
        "Test" : (data["X_test"],  data["y_test"]),
    }

    rows = []
    for split_name, (X, y) in splits.items():
        y_pred = model.predict(X)
        mse    = mean_squared_error(y, y_pred)

        rows.append({
            "Model": model_name,
            "Split": split_name,
            "MSE"  : round(mse, 4),
            "RMSE" : round(np.sqrt(mse), 4),
            "MAE"  : round(mean_absolute_error(y, y_pred), 4),
            "R²"   : round(r2_score(y, y_pred), 4),
        })
    return rows


def print_metrics(df, title):
    """Pretty-prints a metrics dataframe."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    # --- Classification ---
    iris_data = load_iris_data()
    clf_models, _ = train_classification_models(iris_data)

    clf_rows = []
    for name, model in clf_models.items():
        clf_rows.extend(evaluate_classifier(model, iris_data, name))

    clf_df = pd.DataFrame(clf_rows)
    print_metrics(clf_df, "Classification metrics — Iris dataset")

    # Pivot for easier reading: one model per block
    for model_name in clf_df["Model"].unique():
        subset = clf_df[clf_df["Model"] == model_name]
        print(f"\n--- {model_name} ---")
        print(subset.drop(columns="Model").to_string(index=False))

    # --- Regression ---
    house_data = load_house_data()
    reg_models = train_regression_models(house_data)

    reg_rows = []
    for name, model in reg_models.items():
        reg_rows.extend(evaluate_regressor(model, house_data, name))

    reg_df = pd.DataFrame(reg_rows)
    print_metrics(reg_df, "Regression metrics — California Housing dataset")

    for model_name in reg_df["Model"].unique():
        subset = reg_df[reg_df["Model"] == model_name]
        print(f"\n--- {model_name} ---")
        print(subset.drop(columns="Model").to_string(index=False))