import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def plot_model_performance(results):

    models = list(results.keys())
    scores = list(results.values())

    fig, ax = plt.subplots()

    ax.bar(models, scores)

    plt.xticks(rotation=45)

    return fig


def plot_confusion_matrix(model, X_test, y_test):

    preds = model.predict(X_test)

    cm = confusion_matrix(y_test, preds)

    fig, ax = plt.subplots()

    ConfusionMatrixDisplay(cm).plot(ax=ax)

    return fig


def plot_feature_importance(model, X):

    if hasattr(model, "feature_importances_"):

        imp = model.feature_importances_

    elif hasattr(model, "coef_"):

        imp = np.abs(model.coef_[0])

    else:

        return None


    if hasattr(X, "columns"):

        features = X.columns

    else:

        features = [f"Feature_{i}" for i in range(len(imp))]


    df = pd.DataFrame({
        "Feature": features,
        "Importance": imp
    })

    df = df.sort_values(by="Importance", ascending=False).head(10)

    fig, ax = plt.subplots()

    ax.barh(df["Feature"], df["Importance"])

    ax.invert_yaxis()

    return fig