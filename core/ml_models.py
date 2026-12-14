import numpy as np


def predict_classif(df, modele_name, params):
    ypred = np.zeros(len(df))

    if "Linéaire" in modele_name:
        a, b = params
        ypred = (df.iloc[:, 1] >= df.iloc[:, 0] * a + b).astype(int)

    elif "Rectangle" in modele_name:
        x1, x2, y1, y2 = params
        idx = (
            (df.iloc[:, 0] >= x1)
            & (df.iloc[:, 0] <= x2)
            & (df.iloc[:, 1] >= y1)
            & (df.iloc[:, 1] <= y2)
        )
        ypred[idx] = 1

    elif "Ellipse" in modele_name:
        x_centre, y_centre, hauteur, largeur, angle = params
        x = df.iloc[:, 0].values
        y = df.iloc[:, 1].values
        cos_a = np.cos(np.radians(180.0 - angle))
        sin_a = np.sin(np.radians(180.0 - angle))
        xc = x - x_centre
        yc = y - y_centre
        xct = xc * cos_a - yc * sin_a
        yct = xc * sin_a + yc * cos_a
        rad = (xct**2 / (largeur / 2.0) ** 2) + (yct**2 / (hauteur / 2.0) ** 2)
        ypred = (rad <= 1.0).astype(int)

    return ypred


def predict_regression(x, modele_name, params):
    ypred = np.zeros(len(x))

    if "Linéaire" in modele_name:
        a, b = params
        ypred = x * a + b

    elif "Quadratique" in modele_name:
        a, b, c = params
        ypred = a * x**2 + b * x + c

    elif "Inverse" in modele_name:
        a, b, c = params
        ypred = a / (b + c * x)

    elif "Périodique" in modele_name:
        A1, f1, A2, f2 = params
        ypred = A1 * np.cos(2 * np.pi * f1 * x) + A2 * np.cos(2 * np.pi * f2 * x)

    return ypred
