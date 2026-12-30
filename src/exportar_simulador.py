"""Exporta el modelo elegido (Elastic Net) a app/parametros.js para el simulador web y verifica la réplica.

Elastic Net es lineal sobre las columnas preprocesadas, así que basta con guardar la media y la escala de cada
variable numérica, el coeficiente de cada categoría y el intercepto. El simulador (app/index.html) recalcula en el
navegador las mismas variables nuevas que src/caracteristicas.py y aplica esos parámetros.

Uso:  python -m src.exportar_simulador   (después de python -m src.entrenar; necesita Node.js para la verificación)
"""
import json
import shutil
import subprocess
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

from .caracteristicas import VALORES
from .config import MODELOS, OUT, PLIEGUES, ROOT, SEMILLA
from .entrenar import preparar

APP = ROOT / "app"

# Columnas crudas que el simulador necesita para recalcular las variables nuevas
CRUDAS_EXTRA = ["2nd Flr SF"]
# Variables ordinales que dependen de que la vivienda tenga el elemento (0 = no tiene)
CON_ELEMENTO = {
    "Fireplaces": ["Fireplace Qu"],
    "Garage Cars": ["Garage Finish", "Garage Qual"],
    "Total Bsmt SF": ["Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1"],
}


def parametros(modelo, numericas, categoricas):
    prep, est = modelo.named_steps["prep"], modelo.named_steps["modelo"]
    num_pipe, cat_pipe = prep.named_transformers_["num"], prep.named_transformers_["cat"]
    imp, esc = num_pipe.named_steps["imputar"], num_pipe.named_steps["escalar"]
    oh, moda = cat_pipe.named_steps["onehot"], cat_pipe.named_steps["imputar"].statistics_
    coef = dict(zip(prep.get_feature_names_out(), est.coef_))
    num = {c: {"media": float(m), "escala": float(s), "mediana": float(md), "coef": float(coef[c])}
           for c, m, s, md in zip(numericas, esc.mean_, esc.scale_, imp.statistics_)}
    cat = {}
    for c, cats, raras, md in zip(categoricas, oh.categories_, oh.infrequent_categories_, moda):
        raras = set(raras) if raras is not None else set()
        otro = float(coef.get(f"{c}_infrequent_sklearn", 0.0))
        coefs = {}
        for v in cats:
            v = str(v)
            coefs[v] = otro if v in raras else float(coef.get(f"{c}_{v}", 0.0))
        cat[c] = {"coefs": coefs, "otro": otro, "moda": str(md)}
    return {"intercepto": float(est.intercept_), "num": num, "cat": cat}


def main():
    tr, te, X_tr, y_tr, X_te, y_te, numericas, categoricas, _ = preparar()
    paquete = joblib.load(MODELOS / "modelo_precio.joblib")
    modelo = paquete["modelo"]
    P = parametros(modelo, numericas, categoricas)

    # Vivienda típica del entrenamiento: mediana de cada numérica y moda de cada categórica
    crudas = [c for c in numericas if c in tr.columns and c not in P_derivadas()] + CRUDAS_EXTRA
    base = {c: float(tr[c].median()) for c in crudas}
    base.update({c: str(tr[c].mode().iloc[0]) for c in categoricas})
    con_elemento = {}
    for clave, cols in CON_ELEMENTO.items():
        tiene = tr[tr[clave] > 0]
        con_elemento.update({c: float(tiene[c].median()) for c in cols})
    pies_por_auto = float((tr["Garage Area"] / tr["Garage Cars"].where(tr["Garage Cars"] > 0)).median())

    # Banda de error: cuantiles de los residuos fuera de pliegue en entrenamiento (sin tocar la prueba)
    oof = cross_val_predict(modelo, X_tr, y_tr, cv=KFold(PLIEGUES, shuffle=True, random_state=SEMILLA))
    q10, q90 = np.quantile(y_tr - oof, [0.10, 0.90])

    conteo = tr["Neighborhood"].value_counts()
    barrios = [{"codigo": b, "nombre": VALORES.get(b, b), "ventas": int(n)} for b, n in conteo.items() if n >= 10]
    res = json.loads((OUT / "resultados_modelo.json").read_text(encoding="utf-8"))
    fila = next(r for r in res["comparacion"] if r["modelo"] == paquete["nombre"])
    P.update({
        "modelo": paquete["nombre"], "base": base, "con_elemento": con_elemento, "pies_por_auto": pies_por_auto,
        "residuo_p10": float(q10), "residuo_p90": float(q90), "barrios": barrios,
        "metricas": {k: fila[f"prueba_{k}"] for k in ["r2", "r2_ajustado", "mae", "rmse", "mape"]},
    })
    APP.mkdir(exist_ok=True)
    (APP / "parametros.js").write_text("window.PARAMETROS = " + json.dumps(P, ensure_ascii=False) + ";\n", encoding="utf-8")

    # Verificación: la réplica en JavaScript debe dar el mismo precio que el pipeline de Python en la prueba
    esperado = modelo.predict(X_te)
    columnas = sorted(set(crudas) | set(categoricas) | {"Gr Liv Area", "Sale Type"})
    filas = te[columnas].astype(object).where(te[columnas].notna(), None).to_dict("records")
    if shutil.which("node"):
        js = (f"const M=require({json.dumps(str(APP / 'modelo.js'))});const P={json.dumps(P)};"
              f"const F={json.dumps(filas, default=float)};console.log(JSON.stringify(F.map(f=>M.logPrecio(f,P))));")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write(js)
        salida = subprocess.run(["node", f.name], capture_output=True, text=True, check=True).stdout
        obtenido = np.array(json.loads(salida))
        dif = float(np.abs(obtenido - esperado).max())
        print(f"Réplica JavaScript vs. Python en {len(esperado)} viviendas de prueba: diferencia máxima {dif:.2e} (log)")
        assert dif < 1e-8, "La réplica del simulador no coincide con el modelo"
    else:
        print("Node.js no está instalado: se omitió la verificación de la réplica")
    print(f"Parámetros del simulador en {APP / 'parametros.js'}")


def P_derivadas():
    return {"area_total", "banos_totales", "edad_venta", "anos_desde_remodelacion", "porche_total", "calidad_x_area",
            "log_area_habitable", "log_area_lote", "tiene_garaje", "tiene_sotano", "tiene_chimenea",
            "tiene_segundo_piso", "remodelada", "nueva"}


if __name__ == "__main__":
    main()
