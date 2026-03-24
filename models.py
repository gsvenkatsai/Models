# models.py


# Train models on data loaded from data loader
# 5 classification models and (2 regression models linear,SVR)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

from data_loader import load_iris_data, load_house_data


def train_classification_models(data):
    """
    Trains all classifiers on Iris.
    Each model is trained twice:
      - full features (4D) → for metrics
      - 2 features (2D)    → for decision boundary plots
    """
    #unpacking the dict returned from data_loader
    X_train,  y_train  = data["X_train"],  data["y_train"]
    X2_train           = data["X2_train"]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM (RBF)"          : SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42),
        "Decision Tree"      : DecisionTreeClassifier(max_depth=4, random_state=42)
    }

    # 2-feature versions of the same models (same hyperparams)
    models_2d = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM (RBF)"          : SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
        "Decision Tree"      : DecisionTreeClassifier(max_depth=4, random_state=42)
    }

    trained      = {}
    trained_2d   = {}

    for name, model in models.items():
        model.fit(X_train, y_train) #Internally adjusts the model's parameters until predictions match labels as closely as possible
        trained[name] = model
        print(f"[OK] {name} trained (4D)")

    for name, model in models_2d.items():
        model.fit(X2_train, y_train)
        trained_2d[name] = model
        print(f"[OK] {name} trained (2D)")

    return trained, trained_2d


def train_regression_models(data):
    """
    Trains Linear Regression and SVR on California Housing.
    No 2D version needed — regression uses predicted vs actual plots.
    """
    X_train, y_train = data["X_train"], data["y_train"]

    models = {
        "Linear Regression": LinearRegression(),
        "SVR (Linear)"     : SVR(kernel="linear", C=1.0),
    }

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"[OK] {name} trained")

    return trained


if __name__ == "__main__":
    print("=== Training classifiers on Iris ===")
    iris_data = load_iris_data()
    clf_models, clf_models_2d = train_classification_models(iris_data)

    print("\n=== Training regressors on California Housing ===")
    house_data = load_house_data()
    reg_models = train_regression_models(house_data)

    print("\nAll models trained successfully.")
    print(f"Classifiers : {list(clf_models.keys())}")
    print(f"Regressors  : {list(reg_models.keys())}")