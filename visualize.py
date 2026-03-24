# visualize.py

# This file handles all visual output of the project. 3 types of plots:
# Decision Boundaries — how each classifier divides feature space
# Confusion Matrices — where each classifier makes mistakes
# Regression Plots — predicted vs actual + residuals
# visualize.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from data_loader import load_iris_data, load_house_data
from models import train_classification_models, train_regression_models


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def make_meshgrid(X, margin=1.0, step=0.02): # X two feature values
    #here we are giving the range of the  graph needs to be plotted
    x_min, x_max = X[:, 0].min() - margin, X[:, 0].max() + margin # [:, 0] allows all rows and first colummn
    y_min, y_max = X[:, 1].min() - margin, X[:, 1].max() + margin # this with second column

    #create a 2d grid using above two 1d array, step is gap bw points
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step),
                         np.arange(y_min, y_max, step))
    return xx, yy


# ─────────────────────────────────────────────
# 1. DECISION BOUNDARIES
# ─────────────────────────────────────────────

def plot_decision_boundaries(clf_models_2d, data):

    #comining the data
        #combines 2d arrays
    X2 = np.vstack([data["X2_train"], data["X2_val"], data["X2_test"]])
        #combines 1d arrays
    y  = np.concatenate([data["y_train"], data["y_val"], data["y_test"]])

    #convineint way for matplotlib to pick up colors
    cmap_bg     = ListedColormap(["#FFAAAA", "#AAFFAA", "#AAAAFF"])
    cmap_points = ListedColormap(["#CC0000", "#007700", "#0000CC"])

    #we have five models so it creates 5 subplots
    n_models = len(clf_models_2d) #counts no ofmodels
    #1 row , n_models subplots,size of whole plot 
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    fig.suptitle("Decision Boundaries — Iris (sepal length vs sepal width)", fontsize=13)

    #loop through models
    #ax = current subplot, name = model name, model = trained model object
    # zip pais the iterables into one
    for ax, (name, model) in zip(axes, clf_models_2d.items()):
        xx, yy = make_meshgrid(X2)
        #ravel combines each point as pair (so 2d arrays became 1D)
        #np.c_ comines into clean coordinate pairs
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        #just rearrange the values as shape of xx.shape
        Z = Z.reshape(xx.shape)

        # contourf - xx all x xoordinates, yy all y coordinates , z predicted , colormap to pick up colors
        ax.contourf(xx, yy, Z, alpha=0.35, cmap=cmap_bg)
        # contour - to draw boundaries colors - k black lines
        ax.contour(xx, yy, Z, colors="k", linewidths=0.6, linestyles="--")
        # scatter - color for data points 
        ax.scatter(X2[:, 0], X2[:, 1], c=y, cmap=cmap_points,
                   edgecolors="k", linewidths=0.4, s=30)

        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Sepal length (scaled)")
        ax.set_ylabel("Sepal width (scaled)")

    plt.tight_layout()
    plt.savefig("decision_boundaries.png", dpi=150)
    plt.show()
    print("[Saved] decision_boundaries.png")


# ─────────────────────────────────────────────
# 2. REGRESSION PLOTS
# ─────────────────────────────────────────────

def plot_regression(reg_models, data):
    n_models = len(reg_models)
    fig, axes = plt.subplots(n_models, 2, figsize=(12, 5 * n_models))
    fig.suptitle("Regression Plots — California Housing (test set)", fontsize=13)

    X_test, y_test = data["X_test"], data["y_test"]

    for i, (name, model) in enumerate(reg_models.items()):
        y_pred    = model.predict(X_test)
        residuals = y_test - y_pred

        # subplot for predicted vs actual 
        ax1 = axes[i][0]
        # plots actual on x axis and predicted on y axis
        ax1.scatter(y_test, y_pred, alpha=0.3, s=10, color="steelblue")
        lims = [min(y_test.min(), y_pred.min()),
                max(y_test.max(), y_pred.max())]
        ax1.plot(lims, lims, "r--", linewidth=1.2, label="Perfect fit")
        ax1.set_xlabel("Actual value ($100k)")
        ax1.set_ylabel("Predicted value ($100k)")
        ax1.set_title(f"{name} — Predicted vs Actual")
        ax1.legend()

        # subplot for actual - predicted = residual
        ax2 = axes[i][1]
        ax2.scatter(y_pred, residuals, alpha=0.3, s=10, color="coral")
        # axhiline - jut draws a horizontal line accors the subplots
        ax2.axhline(0, color="k", linewidth=1.0, linestyle="--")
        ax2.set_xlabel("Predicted value ($100k)")
        ax2.set_ylabel("Residual")
        ax2.set_title(f"{name} — Residuals vs Predicted")

    plt.tight_layout()
    plt.savefig("regression_plots.png", dpi=150)
    plt.show()
    print("[Saved] regression_plots.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    iris_data  = load_iris_data()
    house_data = load_house_data()

    clf_models, clf_models_2d = train_classification_models(iris_data)
    reg_models                = train_regression_models(house_data)

    print("Plotting decision boundaries...")
    plot_decision_boundaries(clf_models_2d, iris_data)

    print("Plotting regression plots...")
    plot_regression(reg_models, house_data)