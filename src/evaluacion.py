"""Métricas de regresión, siempre calculadas en dólares (se deshace el logaritmo antes de medir).

- R²: qué parte de la variación del precio explica el modelo (1 = perfecto, 0 = igual que predecir el promedio).
- R² ajustado: el R² penalizado por el número de variables p; solo sube si una variable nueva aporta de verdad.
  R²aj = 1 - (1 - R²)(n - 1)/(n - p - 1). Aquí p es el número de columnas que recibe el modelo tras el one-hot.
- MAE: error absoluto medio, en dólares.
- MSE: error cuadrático medio (dólares²); castiga mucho los errores grandes. Se reporta junto al RMSE.
- RMSE: raíz del MSE, de vuelta en dólares.
- MAPE: error porcentual absoluto medio. Es apropiado porque ningún precio es cero ni cercano a cero.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score)


def metricas(y_log, pred_log, p: int) -> dict:
    y, pred = np.exp(y_log), np.exp(pred_log)
    n = len(y)
    r2 = r2_score(y, pred)
    mse = mean_squared_error(y, pred)
    return {"r2": r2, "r2_ajustado": 1 - (1 - r2) * (n - 1) / (n - p - 1), "mae": mean_absolute_error(y, pred),
            "mse": mse, "rmse": float(np.sqrt(mse)), "mape": mean_absolute_percentage_error(y, pred),
            "r2_log": r2_score(y_log, pred_log), "rmse_log": float(np.sqrt(mean_squared_error(y_log, pred_log)))}


def rmse_log(y_log, pred_log) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_log) - np.asarray(pred_log)) ** 2)))


def bootstrap_rmse(y_log, preds: dict, referencia: str, n=1000, semilla=42) -> dict:
    """IC del 95 % de la diferencia de RMSE (dólares) de cada modelo con el de referencia (bootstrap pareado)."""
    rng = np.random.default_rng(semilla)
    y = np.exp(np.asarray(y_log))
    P = {k: np.exp(np.asarray(v)) for k, v in preds.items()}
    idx = rng.integers(0, len(y), size=(n, len(y)))
    ref = np.sqrt(((y[idx] - P[referencia][idx]) ** 2).mean(axis=1))
    salida = {}
    for k, p in P.items():
        dif = np.sqrt(((y[idx] - p[idx]) ** 2).mean(axis=1)) - ref
        salida[k] = {"dif_rmse": float(dif.mean()), "ic": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))]}
    return salida


def supuestos(residuos, ajustados) -> dict:
    """Pruebas sobre los residuos (escala logarítmica) para el modelo lineal.

    - Normalidad: Shapiro-Wilk sobre una muestra de 500 residuos (con miles de datos rechaza ante desvíos mínimos),
      además de la asimetría y la curtosis.
    - Homocedasticidad: Breusch-Pagan, regresión de los residuos² sobre los valores ajustados (LM = n·R²).
    - Independencia: Durbin-Watson (cerca de 2 = sin autocorrelación) con las ventas ordenadas por fecha.
    """
    r, f = np.asarray(residuos), np.asarray(ajustados)
    rng = np.random.default_rng(0)
    muestra = rng.choice(r, size=min(500, len(r)), replace=False)
    sw = stats.shapiro(muestra)
    e2 = r ** 2
    X = np.column_stack([np.ones_like(f), f])
    coef, *_ = np.linalg.lstsq(X, e2, rcond=None)
    r2_aux = 1 - ((e2 - X @ coef) ** 2).sum() / ((e2 - e2.mean()) ** 2).sum()
    lm = len(r) * r2_aux
    return {"shapiro_p": float(sw.pvalue), "asimetria": float(stats.skew(r)), "curtosis_exceso": float(stats.kurtosis(r)),
            "breusch_pagan_lm": float(lm), "breusch_pagan_p": float(stats.chi2.sf(lm, 1)),
            "durbin_watson": float((np.diff(r) ** 2).sum() / (r ** 2).sum())}
