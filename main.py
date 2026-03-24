# main.py

from data_loader import load_iris_data, load_house_data
from models import train_classification_models, train_regression_models
from evaluate import (
    evaluate_classifier, evaluate_regressor, print_metrics
)
from visualize import plot_decision_boundaries, plot_regression

import pandas as pd


def run():
    print("\n" + "="*60)
    print("  ML TRAINING PIPELINE")
    print("="*60)

    # ─────────────────────────────────────────────
    # STEP 1: Load data
    # ─────────────────────────────────────────────
    print("\n[1/4] Loading and preprocessing datasets...")
    iris_data  = load_iris_data()
    house_data = load_house_data()
    print("      Iris data ready.")
    print("      California Housing data ready.")

    # ─────────────────────────────────────────────
    # STEP 2: Train models
    # ─────────────────────────────────────────────
    print("\n[2/4] Training models...")
    clf_models, clf_models_2d = train_classification_models(iris_data)
    reg_models                = train_regression_models(house_data)

    # ─────────────────────────────────────────────
    # STEP 3: Evaluate
    # ─────────────────────────────────────────────
    print("\n[3/4] Evaluating models...")

    # Classification metrics
    clf_rows = []
    # Loops through all 5 trained models. Each iteration calls `evaluate_classifier()` which returns 3 dicts (one per split — train/val/test). `extend` flattens them into `clf_rows`
    for name, model in clf_models.items():
        clf_rows.extend(evaluate_classifier(model, iris_data, name))
    # convert array of dicts into table
    clf_df = pd.DataFrame(clf_rows)
    print_metrics(clf_df, "Classification metrics — Iris dataset")


    # loops through each model and print metreics seperately
    for name, model in clf_models.items():
        subset = clf_df[clf_df["Model"] == name]
        print(f"\n--- {name} ---")
        print(subset.drop(columns="Model").to_string(index=False))

    # Regression metrics
    reg_rows = []
    for name, model in reg_models.items():
        reg_rows.extend(evaluate_regressor(model, house_data, name))
    reg_df = pd.DataFrame(reg_rows)
    print_metrics(reg_df, "Regression metrics — California Housing dataset")

    for name, model in reg_models.items():
        subset = reg_df[reg_df["Model"] == name]
        print(f"\n--- {name} ---")
        print(subset.drop(columns="Model").to_string(index=False))

    # ─────────────────────────────────────────────
    # STEP 4: Visualize
    # ─────────────────────────────────────────────
    print("\n[4/4] Generating plots...")
    plot_decision_boundaries(clf_models_2d, iris_data)
    plot_regression(reg_models, house_data)

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("  Outputs: decision_boundaries.png, regression_plots.png")
    print("="*60 + "\n")


if __name__ == "__main__":
    run()