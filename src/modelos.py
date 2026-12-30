"""Catálogo de modelos de regresión: pipeline de preprocesamiento + rejilla de hiperparámetros.

Todo el preprocesamiento (imputación, escalado y one-hot) vive dentro del Pipeline, así que en la validación
cruzada se ajusta solo con los pliegues de entrenamiento y nunca ve los datos con que se evalúa.
La variable objetivo es el logaritmo del precio: los errores pasan a ser relativos (un error de 10.000 USD pesa
más en una casa de 100.000 que en una de 500.000) y su distribución se vuelve casi simétrica.
"""
import numpy as np
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import SEMILLA


def preprocesador(numericas, categoricas) -> ColumnTransformer:
    num = Pipeline([("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler())])
    cat = Pipeline([("imputar", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                             sparse_output=False))])
    return ColumnTransformer([("num", num, numericas), ("cat", cat, categoricas)], verbose_feature_names_out=False)


def catalogo(numericas, categoricas) -> dict:
    """nombre -> (pipeline, distribuciones de búsqueda, número de combinaciones a probar o None = rejilla completa)."""
    def pipe(modelo):
        return Pipeline([("prep", preprocesador(numericas, categoricas)), ("modelo", modelo)])

    return {
        "Regresión lineal": (pipe(LinearRegression()), {}, None),
        "Ridge": (pipe(Ridge()), {"modelo__alpha": np.logspace(-1, 3, 25)}, None),
        "Lasso": (pipe(Lasso(max_iter=20000)), {"modelo__alpha": np.logspace(-4.5, -1.5, 25)}, None),
        "Elastic Net": (pipe(ElasticNet(max_iter=20000)),
                        {"modelo__alpha": np.logspace(-4, -1, 13), "modelo__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}, None),
        "Random forest": (pipe(RandomForestRegressor(n_estimators=500, random_state=SEMILLA, n_jobs=-1)),
                          {"modelo__max_features": uniform(0.2, 0.6), "modelo__min_samples_leaf": randint(1, 6),
                           "modelo__max_depth": [None, 20, 30]}, 12),
        "Gradient boosting": (pipe(GradientBoostingRegressor(random_state=SEMILLA)),
                              {"modelo__n_estimators": randint(400, 1500), "modelo__learning_rate": loguniform(0.01, 0.1),
                               "modelo__max_depth": randint(2, 5), "modelo__subsample": uniform(0.6, 0.4),
                               "modelo__min_samples_leaf": randint(3, 15), "modelo__max_features": uniform(0.3, 0.5)}, 20),
        "LightGBM": (pipe(LGBMRegressor(random_state=SEMILLA, verbose=-1, n_jobs=1)),
                     {"modelo__n_estimators": randint(500, 2500), "modelo__learning_rate": loguniform(0.005, 0.05),
                      "modelo__num_leaves": randint(6, 32), "modelo__min_child_samples": randint(5, 30),
                      "modelo__subsample": uniform(0.6, 0.4), "modelo__subsample_freq": [1],
                      "modelo__colsample_bytree": uniform(0.2, 0.6), "modelo__reg_lambda": loguniform(0.01, 10)}, 25),
    }
