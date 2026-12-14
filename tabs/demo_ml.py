import gradio as gr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Ellipse
from pathlib import Path
import os

from core.data import load_data
from core.ml_models import predict_classif, predict_regression
from core.sk_models import train_model
from core.nn_models import create_nn_model, train_nn, graph_nn
from core.evaluation import performance


MODELS_CLASSIF_MANUAL = ["Linéaire", "Rectangle", "Ellipse"]
MODELS_REGRESSION_MANUAL = ["Linéaire", "Quadratique", "Inverse", "Périodique"]
MODELS_CLASSIF_SK = ["Linéaire", "Arbre de décision", "SVM", "Naive Bayes"]
MODELS_REGRESSION_SK = ["Linéaire", "Arbre de décision", "Quadratique", "Périodique"]


def _load_file(file):
    if file is None:
        return None, None, None, None
    X, y, is_classif, name = load_data(file.name, os.path.basename(file.name))
    return X, y, is_classif, name


def _plot_data(file):
    if file is None:
        return None
    X, y, is_classif, _ = _load_file(file)
    if X is None:
        return None
    fig = plt.figure(figsize=(8, 6))
    df = pd.concat([X, y], axis=1)
    sns.scatterplot(
        x=df.columns[0], y=df.columns[1], hue=df.columns[-1],
        data=df, palette="Spectral"
    )
    plt.tight_layout()
    return fig


def _train_manual(file, model_type, param1, param2, param3, param4, param5):
    if file is None:
        return None, ""
    X, y, is_classif, _ = _load_file(file)
    if X is None:
        return None, ""
    df = pd.concat([X, y], axis=1)

    if model_type == "Linéaire":
        params = [param1, param2]
    elif model_type == "Rectangle":
        params = [param1, param2, param3, param4]
    elif model_type == "Ellipse":
        params = [param1, param2, param3, param4, param5]
    elif model_type == "Quadratique":
        params = [param1, param2, param3]
    elif model_type == "Inverse":
        params = [param1, param2, param3]
    elif model_type == "Périodique":
        params = [param1, param2, param3, param4]
    else:
        return None, ""

    fig = plt.figure(figsize=(8, 6))
    x_grid = np.linspace(df.iloc[:, 0].min(), df.iloc[:, 0].max(), 50)

    if is_classif:
        sns.scatterplot(
            x=df.columns[0], y=df.columns[1], hue=df.columns[-1],
            data=df, palette="Spectral"
        )
        if model_type == "Linéaire":
            a, b = params
            plt.plot(
                [df.iloc[:, 0].min(), df.iloc[:, 0].max()],
                [a * df.iloc[:, 0].min() + b, a * df.iloc[:, 0].max() + b]
            )
        elif model_type == "Rectangle":
            x1, x2, y1, y2 = params
            plt.plot([x1, x2], [y1, y1], "b")
            plt.plot([x1, x2], [y2, y2], "b")
            plt.plot([x1, x1], [y1, y2], "b")
            plt.plot([x2, x2], [y1, y2], "b")
        elif model_type == "Ellipse":
            xc, yc, h, w, angle = params
            ax = plt.gca()
            ax.plot(xc, yc, "xb")
            ellipse = Ellipse((xc, yc), w, h, angle=angle, fill=False)
            ax.add_artist(ellipse)
        ypred = predict_classif(df, model_type, params)
        perf = performance(y.values, ypred, True)
        info = f"Accuracy: {perf:.1f}%"
    else:
        sns.scatterplot(x=df.columns[0], y=df.columns[1], hue=df.columns[-1], data=df, palette="Spectral")
        if model_type == "Linéaire":
            a, b = params
            plt.plot(x_grid, a * x_grid + b)
        elif model_type == "Quadratique":
            a, b, c = params
            plt.plot(x_grid, a * x_grid**2 + b * x_grid + c)
        elif model_type == "Inverse":
            a, b, c = params
            plt.plot(x_grid, a / (b + c * x_grid))
        elif model_type == "Périodique":
            A1, f1, A2, f2 = params
            plt.plot(x_grid, A1 * np.cos(2 * np.pi * f1 * x_grid) + A2 * np.cos(2 * np.pi * f2 * x_grid))
        ypred = predict_regression(df.iloc[:, 0].values, model_type, params)
        perf = performance(y.values, ypred, False)
        info = f"RMSE: {perf:.2f}"

    plt.tight_layout()
    return fig, info


def _train_sklearn(file, model_type, svm_kernel, svm_c, svm_gamma, nb_var):
    if file is None:
        return None, ""
    X, y, is_classif, _ = _load_file(file)
    if X is None:
        return None, ""

    options = {}
    if model_type == "SVM":
        options = {"k": svm_kernel, "regul": svm_c, "g": svm_gamma}
    elif model_type == "Naive Bayes":
        options = {"var_s": nb_var}

    model, model_params = train_model(X, y, model_type, is_classif, options)
    ypred = model.predict(X)
    perf = performance(y.values, ypred, is_classif)

    fig = plt.figure(figsize=(8, 6))
    if is_classif:
        from sklearn.inspection import DecisionBoundaryDisplay
        sns.scatterplot(x=X.iloc[:, 0], y=X.iloc[:, 1], hue=y, palette="Spectral")
        x_grid = np.array([
            np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 50),
            np.linspace(X.iloc[:, 1].min(), X.iloc[:, 1].max(), 50)
        ])
        x_grid = pd.DataFrame(x_grid.T, columns=X.columns)
        DecisionBoundaryDisplay.from_estimator(
            model, x_grid, ax=plt.gca(), alpha=0.3,
            cmap=plt.cm.RdYlGn, eps=0.5
        )
        info = f"Accuracy: {perf:.1f}%"
    else:
        sns.scatterplot(x=X.iloc[:, 0], y=y, palette="Spectral")
        x_grid = np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 50).reshape(-1, 1)
        x_grid_df = pd.DataFrame(x_grid, columns=X.columns)
        y_grid = model.predict(x_grid_df)
        plt.plot(x_grid, y_grid, "r-", linewidth=2)
        info = f"RMSE: {perf:.2f}"

    plt.tight_layout()
    return fig, info


def _train_neural_net(file, n_layers, n_neurons, activation, epochs, lr):
    if file is None:
        return None, None, ""
    X, y, is_classif, _ = _load_file(file)
    if X is None:
        return None, None, ""

    hidden = [int(n_neurons)] * int(n_layers)
    model = create_nn_model(is_classif, hidden, activation, int(epochs), lr)
    model = train_nn(model, X, y)

    ypred = model.predict(X)
    perf = performance(y.values, ypred, is_classif)

    y_shape = len(y.unique()) if (is_classif and len(y.unique()) > 2) else 1
    neurons_dict = {i: int(n_neurons) for i in range(int(n_layers))}
    fig_nn = graph_nn(X.shape[1], y_shape, int(n_layers), neurons_dict)

    fig_pred = plt.figure(figsize=(8, 6))
    if is_classif:
        from sklearn.inspection import DecisionBoundaryDisplay
        sns.scatterplot(x=X.iloc[:, 0], y=X.iloc[:, 1], hue=y, palette="Spectral")
        x_grid = np.array([
            np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 50),
            np.linspace(X.iloc[:, 1].min(), X.iloc[:, 1].max(), 50)
        ])
        x_grid = pd.DataFrame(x_grid.T, columns=X.columns)
        DecisionBoundaryDisplay.from_estimator(
            model, x_grid, ax=plt.gca(), alpha=0.3,
            cmap=plt.cm.RdYlGn, eps=0.5
        )
        info = f"Accuracy: {perf:.1f}%"
    else:
        sns.scatterplot(x=X.iloc[:, 0], y=y, color="b")
        x_grid = np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 50).reshape(-1, 1)
        x_grid_df = pd.DataFrame(x_grid, columns=X.columns)
        y_grid = model.predict(x_grid_df)
        plt.plot(x_grid, y_grid, "r-", linewidth=2)
        info = f"RMSE: {perf:.2f}"
    plt.tight_layout()

    return fig_nn, fig_pred, info


def build():
    with gr.Tabs():
        with gr.Tab("Modèles manuels"):
            gr.Markdown("### Construire un modèle à la main")
            with gr.Row():
                with gr.Column(scale=1):
                    file_manual = gr.File(
                        label="Données d'apprentissage (.csv, .ods, .xlsx)",
                        file_types=[".csv", ".ods", ".xls", ".xlsx"]
                    )
                    model_type_manual = gr.Dropdown(
                        choices=MODELS_CLASSIF_MANUAL + MODELS_REGRESSION_MANUAL,
                        value="Linéaire",
                        label="Type de modèle"
                    )
                    gr.Markdown("**Paramètres**")
                    p1 = gr.Number(label="Param 1 (pente / x1 / A1 / a)", value=0.0)
                    p2 = gr.Number(label="Param 2 (ordonnée / x2 / f1 / b)", value=20.0)
                    p3 = gr.Number(label="Param 3 (y1 / hauteur / c)", value=0.0)
                    p4 = gr.Number(label="Param 4 (y2 / largeur / A2 / f2)", value=0.0)
                    p5 = gr.Number(label="Param 5 (angle)", value=0.0)
                    btn_manual = gr.Button("Entraîner", variant="primary")
                    info_manual = gr.Textbox(label="Performance", interactive=False)
                with gr.Column(scale=2):
                    plot_manual = gr.Plot(label="Visualisation")
            btn_manual.click(
                _train_manual,
                inputs=[file_manual, model_type_manual, p1, p2, p3, p4, p5],
                outputs=[plot_manual, info_manual]
            )

        with gr.Tab("Scikit-Learn"):
            gr.Markdown("### Entraîner avec Scikit-Learn")
            with gr.Row():
                with gr.Column(scale=1):
                    file_sk = gr.File(
                        label="Données d'apprentissage",
                        file_types=[".csv", ".ods", ".xls", ".xlsx"]
                    )
                    model_type_sk = gr.Dropdown(
                        choices=MODELS_CLASSIF_SK + MODELS_REGRESSION_SK,
                        value="Linéaire",
                        label="Type de modèle"
                    )
                    gr.Markdown("**Paramètres SVM**")
                    svm_kernel = gr.Dropdown(
                        choices=["linear", "rbf", "poly", "sigmoid"],
                        value="rbf", label="Noyau (kernel)"
                    )
                    svm_c = gr.Number(label="Régularisation (C)", value=1.0)
                    svm_gamma = gr.Dropdown(
                        choices=["scale", "auto"], value="scale",
                        label="Gamma"
                    )
                    gr.Markdown("**Paramètres Naive Bayes**")
                    nb_var = gr.Number(label="Variance lissage", value=0.01)
                    btn_sk = gr.Button("Entraîner", variant="primary")
                    info_sk = gr.Textbox(label="Performance", interactive=False)
                with gr.Column(scale=2):
                    plot_sk = gr.Plot(label="Visualisation")
            btn_sk.click(
                _train_sklearn,
                inputs=[file_sk, model_type_sk, svm_kernel, svm_c, svm_gamma, nb_var],
                outputs=[plot_sk, info_sk]
            )

        with gr.Tab("Réseaux de neurones"):
            gr.Markdown("### Entraîner un réseau de neurones")
            with gr.Row():
                with gr.Column(scale=1):
                    file_nn = gr.File(
                        label="Données d'apprentissage",
                        file_types=[".csv", ".ods", ".xls", ".xlsx"]
                    )
                    n_layers = gr.Slider(
                        minimum=1, maximum=5, step=1, value=1,
                        label="Nombre de couches"
                    )
                    n_neurons = gr.Slider(
                        minimum=2, maximum=128, step=1, value=16,
                        label="Neurones par couche"
                    )
                    activation = gr.Dropdown(
                        choices=["relu", "tanh", "identity", "logistic"],
                        value="relu", label="Activation"
                    )
                    epochs = gr.Slider(
                        minimum=1, maximum=1000, step=1, value=10,
                        label="Epochs"
                    )
                    lr = gr.Number(label="Learning rate", value=0.01)
                    btn_nn = gr.Button("Entraîner", variant="primary")
                    info_nn = gr.Textbox(label="Performance", interactive=False)
                with gr.Column(scale=1):
                    plot_nn_arch = gr.Plot(label="Architecture du réseau")
                with gr.Column(scale=1):
                    plot_nn_pred = gr.Plot(label="Prédictions")
            btn_nn.click(
                _train_neural_net,
                inputs=[file_nn, n_layers, n_neurons, activation, epochs, lr],
                outputs=[plot_nn_arch, plot_nn_pred, info_nn]
            )

        with gr.Tab("Visualiser"):
            gr.Markdown("### Visualiser un jeu de données")
            file_visu = gr.File(
                label="Importer un fichier (.csv, .ods, .xlsx)",
                file_types=[".csv", ".ods", ".xls", ".xlsx"]
            )
            plot_visu = gr.Plot(label="Données")
            file_visu.change(_plot_data, inputs=[file_visu], outputs=[plot_visu])
