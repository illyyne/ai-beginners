from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ExpSineSquared, Exponentiation, RationalQuadratic


def train_model(X, y, model_type, is_classif, options=None):
    if options is None:
        options = {}
    model = None
    model_params = []

    if model_type == "Linéaire":
        if is_classif:
            model = LinearSVC(random_state=100, dual="auto")
            model.fit(X, y)
            a = model.coef_[0]
            b = model.intercept_[0]
        else:
            model = LinearRegression()
            model.fit(X, y)
            a = model.coef_
            b = model.intercept_
        model_params = [list(a), b]

    elif model_type == "Arbre de décision":
        if is_classif:
            model = DecisionTreeClassifier()
        else:
            model = DecisionTreeRegressor()
        model.fit(X, y)

    elif model_type == "SVM":
        gamma = options.get("g", "scale")
        if gamma == "custom":
            gamma = options.get("g2", 0.1)
        model = SVC(
            kernel=options.get("k", "rbf"),
            C=options.get("regul", 1.0),
            gamma=gamma,
        )
        model.fit(X, y)

    elif model_type == "Naive Bayes":
        model = GaussianNB(var_smoothing=options.get("var_s", 0.01))
        model.fit(X, y)

    elif model_type == "Quadratique":
        kernel = Exponentiation(RationalQuadratic(), 2)
        model = GaussianProcessRegressor(kernel=kernel, random_state=0)
        model.fit(X, y)

    elif model_type == "Périodique":
        freq = options.get("freq", 1.0)
        length = options.get("long", 1.0)
        kernel = ExpSineSquared(length_scale=length, periodicity=freq)
        model = GaussianProcessRegressor(kernel=kernel, random_state=0)
        model_params = [freq, length]
        model.fit(X, y)

    return model, model_params


CLASSIF_MODELS = ["Linéaire", "Arbre de décision", "SVM", "Naive Bayes"]
REGRESSION_MODELS = ["Linéaire", "Arbre de décision", "Quadratique", "Périodique"]
