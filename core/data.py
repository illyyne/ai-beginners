import os
import numpy as np
import pandas as pd


def load_data(file_path, filename):
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    dataset_name = os.path.splitext(filename)[0]
    y = df.iloc[:, -1]
    X = df.iloc[:, :-1]
    classif = len(y.unique()) <= 6

    if classif and not np.issubdtype(y.dtype, np.number):
        y = y.astype("category")
        y = y.cat.set_categories(["mauvais", "bon"], ordered=True)
        y = y.cat.codes

    return X, y, classif, dataset_name
