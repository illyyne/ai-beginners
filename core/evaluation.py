import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error


def performance(y_true, y_pred, is_classif):
    if is_classif:
        return 100 * accuracy_score(y_true, y_pred)
    return np.sqrt(mean_squared_error(y_true, y_pred))
