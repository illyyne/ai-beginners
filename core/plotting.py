import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import seaborn as sns
from sklearn.inspection import DecisionBoundaryDisplay


def plot_scatter(X, y, is_classif, x_col=None, y_col=None):
    if x_col is None:
        x_col = X.columns[0]
    if y_col is None:
        y_col = X.columns[1] if len(X.columns) > 1 else None

    fig = plt.figure()
    if is_classif and y_col:
        sns.scatterplot(x=X[x_col], y=X[y_col], hue=y, palette="Spectral")
    elif y_col:
        sns.scatterplot(x=X[x_col], y=X[y_col], hue=y, palette="Spectral")
    else:
        sns.scatterplot(x=X[x_col], y=y, palette="Spectral")
    return fig


def plot_model_prediction(X, y, model=None, is_classif=True, model_type="", show_surface=True):
    if is_classif:
        x_grid = np.array([
            np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 50),
            np.linspace(X.iloc[:, 1].min(), X.iloc[:, 1].max(), 50),
        ])
    else:
        x_grid = np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 50).reshape(1, -1)
    x_grid = pd.DataFrame(x_grid.T, columns=X.columns)

    fig = plt.figure()
    if is_classif:
        ax = sns.scatterplot(x=X.iloc[:, 0], y=X.iloc[:, 1], hue=y, palette="Spectral")
    else:
        ax = sns.scatterplot(x=X.iloc[:, 0], y=y, palette="Spectral")

    if model is not None:
        cm = plt.cm.RdYlGn
        if is_classif:
            if show_surface:
                DecisionBoundaryDisplay.from_estimator(model, x_grid, cmap=cm, alpha=0.5, ax=ax, eps=0.5)
            if "Linéaire" in model_type:
                level = [1]
            elif "Naive" in model_type:
                level = [0.5]
            else:
                level = [0]
            DecisionBoundaryDisplay.from_estimator(
                model, x_grid, ax=ax, eps=0.5,
                plot_method="contour", levels=level,
                label=model_type,
            )
        else:
            y_grid = model.predict(x_grid)
            ax.plot(x_grid.values, y_grid, label=model_type)

    return fig


def plot_manual_model(df_train, model_type, params, is_classif):
    fig = plt.figure()
    if is_classif:
        ax = sns.scatterplot(
            x=df_train.columns[0], y=df_train.columns[1],
            hue=df_train.columns[-1], data=df_train, palette="Spectral",
        )
    else:
        ax = sns.scatterplot(
            x=df_train.columns[0], y=df_train.columns[1],
            hue=df_train.columns[-1], data=df_train, palette="Spectral",
        )

    x_grid = np.linspace(df_train.iloc[:, 0].min(), df_train.iloc[:, 0].max(), 50)

    if model_type == "Linéaire":
        a, b = params
        if is_classif:
            ax.plot(
                [df_train.iloc[:, 0].min(), df_train.iloc[:, 0].max()],
                [a * df_train.iloc[:, 0].min() + b, a * df_train.iloc[:, 0].max() + b],
            )
        else:
            ax.plot(x_grid, a * x_grid + b)

    elif model_type == "Rectangle":
        x1, x2, y1, y2 = params
        ax.plot([x1, x2], [y1, y1], "b")
        ax.plot([x1, x2], [y2, y2], "b")
        ax.plot([x1, x1], [y1, y2], "b")
        ax.plot([x2, x2], [y1, y2], "b")

    elif model_type == "Ellipse":
        x_centre, y_centre, hauteur, largeur, angle = params
        ax.plot(x_centre, y_centre, "xb")
        ellipse = Ellipse((x_centre, y_centre), largeur, hauteur, angle=angle, fill=False)
        ax.add_artist(ellipse)

    elif model_type == "Quadratique":
        a, b, c = params
        ax.plot(x_grid, a * x_grid**2 + b * x_grid + c)

    elif model_type == "Inverse":
        a, b, c = params
        ax.plot(x_grid, a / (b + c * x_grid))

    elif model_type == "Périodique":
        A1, f1, A2, f2 = params
        ax.plot(x_grid, A1 * np.cos(2 * np.pi * f1 * x_grid) + A2 * np.sin(2 * np.pi * f2 * x_grid))

    return fig
