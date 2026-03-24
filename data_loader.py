# Load datasets - scales features - splits data into train/val/test sets

# data_loader.py

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler #z-score normalization


#  why do we need to scale features - most ml algorithms compute distances  or use gradient based optimization , our algo will break if the freatures are on wildly different scales
def load_iris_data():
    """
    Loads Iris dataset.
    Returns scaled X and y, plus train/val/test splits.
    Also returns the raw 2-feature version for decision boundary plots.
    """
    iris = load_iris()
    X, y = iris.data, iris.target    
    # shape: (150, 4) - 2d numpy array each row = each flower sample, each column = each flower feature, 
    # labels: 0/1/2 - 1d numpy arrayone integer label per flower
    feature_names = iris.feature_names #describe features
    class_names = iris.target_names    #species label


    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)


    # Train/Val/Test split: 60 / 20 / 20
    #we can't split direct we need to do two times
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.40, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )#stratify makes sure that class proportions are even


    # 2-feature version for decision boundary plots (use first 2 features)
    X2 = X_scaled[:, :2]
    X2_train, X2_temp, _, _ = train_test_split(
        X2, y, test_size=0.40, random_state=42, stratify=y
    )
    X2_val, X2_test, _, _ = train_test_split(
        X2_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val,   "y_test": y_test,
        "X2_train": X2_train, "X2_val": X2_val, "X2_test": X2_test,
        "feature_names": feature_names,
        "class_names": class_names,
        "scaler": scaler
    }

#there are no classes in this data set 
#this is regression - predict a number , classification - predict a category
def load_house_data():
    """
    Loads California Housing dataset (built-in, no download needed).
    Returns scaled X and y, plus train/val/test splits.
    """
    housing = fetch_california_housing()
    X, y = housing.data, housing.target   # y = median house value in $100k
    feature_names = housing.feature_names

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/Val/Test split: 60 / 20 / 20
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.40, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler
    }

#this block runs only when we directly execute the file 
#if we import this file, this code will be neglected
if __name__ == "__main__":
    # Quick sanity check — run this file directly to verify
    iris = load_iris_data()
    print("=== IRIS ===")
    print(f"Train: {iris['X_train'].shape}, Val: {iris['X_val'].shape}, Test: {iris['X_test'].shape}")
    print(f"Class distribution (train): {np.bincount(iris['y_train'])}")

    house = load_house_data()
    print("\n=== CALIFORNIA HOUSING ===")
    print(f"Train: {house['X_train'].shape}, Val: {house['X_val'].shape}, Test: {house['X_test'].shape}")
    print(f"Target range: {house['y_train'].min():.2f} – {house['y_train'].max():.2f}")