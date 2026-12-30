"""Comparación de modelos de regresión, evaluación final, diagnóstico e interpretabilidad.
Uso: python -m src.entrenar   (unos 10 minutos en un portátil de 4 núcleos)

1. Separación estratificada por precio: 80 % entrenamiento, 20 % prueba (la prueba se usa una sola vez, al final).
2. Selección de variables (casi constantes y VIF) calculada solo con el entrenamiento.
3. Cada modelo busca hiperparámetros con validación cruzada de 5 pliegues (RMSE del log del precio).
   Con los mejores hiperparámetros se obtienen predicciones fuera de pliegue: esa es la "validación".
4. Se elige el modelo con menor RMSE en validación cruzada; nunca con la prueba.
5. En la prueba: métricas en dólares, bootstrap, residuos, supuestos, uso para tasación e interpretabilidad.
6. Robustez: el modelo elegido se reentrena con las ventas de 2006-2009 y se evalúa con las de 2010.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_predict, train_test_split

from . import figuras as fg
from .caracteristicas import construir, nombre, seleccionar, separar_xy
from .config import (DASH, MODELOS, OUT, PLIEGUES, SEMILLA, TAMANO_PRUEBA, TOLERANCIA_TASACION, UMBRAL_REVISION)
from .datos import cargar
from .evaluacion import bootstrap_rmse, metricas, rmse_log, supuestos
from .modelos import catalogo

warnings.filterwarnings("ignore", category=UserWarning)


def preparar():
    x = construir(cargar())
    estratos = pd.qcut(x["SalePrice"], 10, labels=False)
    tr, te = train_test_split(x, test_size=TAMANO_PRUEBA, stratify=estratos, random_state=SEMILLA)
    X_tr, y_tr = separar_xy(tr)
    X_te, y_te = separar_xy(te)
    sel = seleccionar(X_tr)
    quitar = sel["constantes"] + sel["redundantes"]
    X_tr, X_te = X_tr.drop(columns=quitar), X_te.drop(columns=quitar)
    numericas = X_tr.select_dtypes("number").columns.tolist()
    categoricas = [c for c in X_tr.columns if c not in numericas]
    return tr, te, X_tr, y_tr, X_te, y_te, numericas, categoricas, sel


def comparar(X_tr, y_tr, X_te, y_te, numericas, categoricas):
    cv = KFold(PLIEGUES, shuffle=True, random_state=SEMILLA)
    filas, ajustados, preds = [], {}, {}
    for nombre_m, (pipe, rejilla, n_iter) in catalogo(numericas, categoricas).items():
        t0 = time.perf_counter()
        if not rejilla:
            busqueda_params, mejor = {}, pipe
        else:
            if n_iter is None:
                b = GridSearchCV(pipe, rejilla, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=4)
            else:
                b = RandomizedSearchCV(pipe, rejilla, n_iter=n_iter, scoring="neg_root_mean_squared_error", cv=cv,
                                       n_jobs=4 if "forest" not in nombre_m else 1, random_state=SEMILLA)
            b.fit(X_tr, y_tr)
            busqueda_params, mejor = b.best_params_, b.best_estimator_
        oof = cross_val_predict(clone(mejor), X_tr, y_tr, cv=cv, n_jobs=4 if "forest" not in nombre_m else 1)
        t_busqueda = time.perf_counter() - t0
        t1 = time.perf_counter()
        modelo = clone(mejor).fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t1
        p = len(modelo.named_steps["prep"].get_feature_names_out())
        p_tr, p_te = modelo.predict(X_tr), modelo.predict(X_te)
        fila = {"modelo": nombre_m, "variables_p": p}
        for pref, (y, pr) in {"ent": (y_tr, p_tr), "cv": (y_tr, oof), "prueba": (y_te, p_te)}.items():
            fila.update({f"{pref}_{k}": v for k, v in metricas(y, pr, p).items()})
        pliegues = [rmse_log(y_tr[v], oof[v]) for _, v in cv.split(X_tr)]
        fila.update({"cv_rmse_log_desv": float(np.std(pliegues)), "seg_busqueda": t_busqueda, "seg_entrenar": t_fit,
                     "hiperparametros": {k.replace("modelo__", ""): (round(float(v), 5) if isinstance(v, float) else v)
                                         for k, v in busqueda_params.items()}})
        filas.append(fila)
        ajustados[nombre_m], preds[nombre_m] = modelo, {"oof": oof, "prueba": p_te}
        print(f"{nombre_m:20s} R² ent {fila['ent_r2']:.3f} | CV {fila['cv_r2']:.3f} (RMSE log {fila['cv_rmse_log']:.4f}) | "
              f"prueba R² {fila['prueba_r2']:.3f} MAE {fila['prueba_mae']:,.0f} RMSE {fila['prueba_rmse']:,.0f} "
              f"MAPE {fila['prueba_mape']:.3f} | {t_busqueda:.0f} s", flush=True)
    tabla = pd.DataFrame(filas).sort_values("cv_rmse_log").reset_index(drop=True)
    return tabla, ajustados, preds


def uso_tasacion(te, y_te, pred) -> dict:
    real, est = np.exp(y_te), np.exp(pred)
    err = (est - real) / real
    por_segmento = (pd.DataFrame({"real": real, "err": np.abs(err)})
                    .assign(segmento=pd.qcut(real, 5, labels=["20 % más barato", "Medio-bajo", "Medio", "Medio-alto",
                                                              "20 % más caro"]))
                    .groupby("segmento", observed=True).agg(viviendas=("err", "size"), mape=("err", "mean"),
                                                            precio_mediano=("real", "median")))
    barrios = (pd.DataFrame({"barrio": te["Neighborhood"].to_numpy(), "err": np.abs(err)})
               .groupby("barrio").agg(viviendas=("err", "size"), mape=("err", "mean")))
    barrios = barrios[barrios.viviendas >= 15].sort_values("mape")
    return {"dentro_tolerancia_pct": float((np.abs(err) <= TOLERANCIA_TASACION).mean() * 100),
            "para_revisar": int((np.abs(err) > UMBRAL_REVISION).sum()),
            "para_revisar_pct": float((np.abs(err) > UMBRAL_REVISION).mean() * 100),
            "sobrevaloradas_por_el_mercado": int((err < -UMBRAL_REVISION).sum()),
            "subvaloradas_por_el_mercado": int((err > UMBRAL_REVISION).sum()),
            "error_mediano_usd": float(np.median(np.abs(est - real))),
            "error_mediano_pct": float(np.median(np.abs(err)) * 100),
            "por_segmento": por_segmento.round(4).reset_index().to_dict(orient="records"),
            "barrios_mejor": barrios.head(3).round(4).reset_index().to_dict(orient="records"),
            "barrios_peor": barrios.tail(3).round(4).reset_index().to_dict(orient="records")}


def robustez_temporal(modelo, X_tr, y_tr, X_te, y_te, tr, te) -> dict:
    """Reentrena con ventas de 2006-2009 (de entrenamiento y prueba) y evalúa con todas las ventas de 2010."""
    X = pd.concat([X_tr, X_te]); y = np.concatenate([y_tr, y_te]); anio = pd.concat([tr, te])["Yr Sold"].to_numpy()
    m = clone(modelo).fit(X[anio <= 2009], y[anio <= 2009])
    p = len(m.named_steps["prep"].get_feature_names_out())
    r = metricas(y[anio == 2010], m.predict(X[anio == 2010]), p)
    return {"entrenamiento": int((anio <= 2009).sum()), "prueba_2010": int((anio == 2010).sum()),
            **{k: float(v) for k, v in r.items()}}


def shap_valores(modelo, X_tr, X_te):
    """Valores SHAP en la escala del log del precio: TreeExplainer para árboles, LinearExplainer para modelos lineales."""
    import shap
    prep, est = modelo.named_steps["prep"], modelo.named_steps["modelo"]
    cols = prep.get_feature_names_out()
    Z_tr = pd.DataFrame(prep.transform(X_tr), columns=cols)
    Z = pd.DataFrame(prep.transform(X_te), columns=cols, index=X_te.index)
    if hasattr(est, "coef_"):
        sv = shap.LinearExplainer(est, Z_tr).shap_values(Z)
    else:
        sv = shap.TreeExplainer(est).shap_values(Z)
    return Z, np.asarray(sv)


def main():
    for d in (OUT, MODELOS, DASH):
        d.mkdir(parents=True, exist_ok=True)
    tr, te, X_tr, y_tr, X_te, y_te, numericas, categoricas, sel = preparar()
    print(f"Entrenamiento {len(X_tr)} | prueba {len(X_te)} | {len(numericas)} numéricas, {len(categoricas)} categóricas")
    print("Descartadas:", sel["constantes"], sel["redundantes"])
    tabla, ajustados, preds = comparar(X_tr, y_tr, X_te, y_te, numericas, categoricas)
    elegido = tabla.loc[0, "modelo"]
    modelo, pred = ajustados[elegido], preds[elegido]["prueba"]

    boot = bootstrap_rmse(y_te, {k: v["prueba"] for k, v in preds.items()}, elegido)
    lineal = tabla[tabla.modelo.isin(["Regresión lineal", "Ridge", "Lasso", "Elastic Net"])].iloc[0].modelo
    orden = np.lexsort((tr["Mo Sold"].to_numpy(), tr["Yr Sold"].to_numpy()))
    sup = {"lineal": lineal,
           "lineal_cv": supuestos((y_tr - preds[lineal]["oof"])[orden], preds[lineal]["oof"][orden]),
           "elegido_cv": supuestos((y_tr - preds[elegido]["oof"])[orden], preds[elegido]["oof"][orden])}
    negocio = uso_tasacion(te, y_te, pred)
    robustez = robustez_temporal(modelo, X_tr, y_tr, X_te, y_te, tr, te)
    print("Robustez 2010:", {k: round(v, 3) for k, v in robustez.items()})

    imp = permutation_importance(modelo, X_te, y_te, scoring="neg_root_mean_squared_error", n_repeats=10,
                                 random_state=SEMILLA, n_jobs=1)
    importancia = pd.Series(imp.importances_mean, index=X_te.columns).sort_values(ascending=False)
    lasso = ajustados["Lasso"]
    coef = pd.Series(lasso.named_steps["modelo"].coef_, index=lasso.named_steps["prep"].get_feature_names_out())
    no_cero = int((coef != 0).sum())
    coef = coef[coef != 0].sort_values(key=np.abs, ascending=False)

    Z, sv = shap_valores(modelo, X_tr, X_te)
    media = pd.Series(np.abs(sv).mean(axis=0), index=Z.columns).sort_values(ascending=False)
    shap_info = {"media_abs": media.head(15).round(4).to_dict()}
    fg.shap_resumen(Z, sv, media, elegido)

    res = {
        "variable_objetivo": "SalePrice: precio de venta en USD (se modela su logaritmo; métricas en USD)",
        "criterio_eleccion": "menor RMSE del log del precio en validación cruzada de 5 pliegues (entrenamiento)",
        "datos": {"viviendas": int(len(tr) + len(te)), "entrenamiento": int(len(tr)), "prueba": int(len(te)),
                  "variables_entrada": int(X_tr.shape[1]), "numericas": len(numericas), "categoricas": len(categoricas),
                  "precio_mediano_prueba": float(np.median(np.exp(y_te))), "precio_medio_prueba": float(np.mean(np.exp(y_te)))},
        "seleccion": sel,
        "modelo_elegido": elegido,
        "comparacion": json.loads(tabla.to_json(orient="records")),
        "bootstrap_rmse_prueba": boot,
        "supuestos": sup,
        "tasacion": negocio,
        "robustez_2010": robustez,
        "importancia_permutacion": {nombre(k): round(float(v), 5) for k, v in importancia.head(15).items()},
        "lasso": {"variables_no_cero": no_cero, "variables_total": int(len(lasso.named_steps["prep"].get_feature_names_out())),
                  "coeficientes_top": {nombre(k): round(float(v), 5) for k, v in coef.head(20).items()}},
        "shap": {nombre(k): v for k, v in shap_info["media_abs"].items()},
    }
    (OUT / "resultados_modelo.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    tabla.drop(columns="hiperparametros").to_csv(OUT / "comparacion_modelos.csv", index=False)
    pd.DataFrame({"barrio": te["Neighborhood"].to_numpy(), "precio_real": np.exp(y_te).round(0),
                  "precio_estimado": np.exp(pred).round(0)}).to_csv(OUT / "predicciones_prueba.csv", index=False)
    joblib.dump({"modelo": modelo, "nombre": elegido, "columnas": X_tr.columns.tolist()}, MODELOS / "modelo_precio.joblib")

    fg.comparacion_modelos(tabla, elegido)
    fg.generalizacion(tabla, elegido)
    fg.real_vs_predicho(y_te, pred, elegido)
    fg.residuos(y_te, pred, elegido)
    fg.error_por_segmento(negocio, elegido)
    fg.coeficientes_lasso(coef, no_cero, res["lasso"]["variables_total"])
    fg.importancia(importancia.rename(index=nombre), elegido)
    exportar_dashboard(tabla, elegido, te, y_te, pred, res)
    print(json.dumps({k: res[k] for k in ("modelo_elegido", "tasacion", "robustez_2010", "supuestos")}, ensure_ascii=False,
                     indent=1, default=float))


def exportar_dashboard(tabla, elegido, te, y_te, pred, res):
    cols = ["modelo", "prueba_r2", "prueba_r2_ajustado", "prueba_mae", "prueba_rmse", "prueba_mape", "cv_r2", "ent_r2"]
    payload = {"elegido": elegido, "comparacion": json.loads(tabla[cols].round(4).to_json(orient="records")),
               "tasacion": {k: v for k, v in res["tasacion"].items() if not isinstance(v, list)},
               "prueba": [{"b": b, "r": int(r), "p": int(p)} for b, r, p in
                          zip(te["Neighborhood"], np.exp(y_te).round(0), np.exp(pred).round(0))]}
    (DASH / "datos_modelo.js").write_text("window.MODELO = " + json.dumps(payload, ensure_ascii=False) + ";", encoding="utf-8")


if __name__ == "__main__":
    main()
