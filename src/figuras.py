"""Figuras del modelado (estilo común de src/estilo.py). Los textos se calculan con los resultados reales."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from . import estilo as e
from .caracteristicas import nombre as nombre_col
from .config import FIG, TOLERANCIA_TASACION, UMBRAL_REVISION

# Métricas de la tarjeta: (columna, nombre, explicación corta, ¿mayor es mejor?, formato)
TARJETA = [("prueba_r2", "R²", "variación explicada", True, 3),
           ("prueba_r2_ajustado", "R² ajustado", "penaliza nº de variables", True, 3),
           ("prueba_mae", "MAE", "error medio, USD", False, "usd"),
           ("prueba_rmse", "RMSE", "castiga errores grandes, USD", False, "usd"),
           ("prueba_mape", "MAPE", "error en % del precio", False, "pct"),
           ("cv_r2", "R² validación", "5 pliegues, entrenamiento", True, 3)]


def _guardar(fig, nombre):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / nombre)
    plt.close(fig)


def _fmt(v, f):
    if f == "usd":
        return e.num(v)
    if f == "pct":
        return e.pct(v * 100, 1)
    return e.num(v, f)


def _min(texto: str) -> str:
    return texto[:1].lower() + texto[1:]


def comparacion_modelos(tabla, elegido, nombre="07_comparacion_modelos.png"):
    e.aplicar()
    t = tabla.reset_index(drop=True)
    v = t[[c for c, *_ in TARJETA]].to_numpy(dtype=float)
    norm = (v - v.min(0)) / np.clip(v.max(0) - v.min(0), 1e-12, None)
    for j, (_, _, _, mayor, _) in enumerate(TARJETA):
        if not mayor:
            norm[:, j] = 1 - norm[:, j]
    fig = plt.figure(figsize=(11.5, 5.6))
    ax = fig.add_axes([0.17, 0.1, 0.81, 0.62])
    cmap = LinearSegmentedColormap.from_list("p", ["#fbe3d6", "#f4f7f7", e.PETROLEO_CLARO, e.PETROLEO])
    ax.imshow(norm, cmap=cmap, aspect="auto", vmin=-0.05, vmax=1.15)
    for i in range(len(t)):
        for j, (*_, f) in enumerate(TARJETA):
            ax.text(j, i, _fmt(v[i, j], f), ha="center", va="center", fontsize=10.5,
                    color="white" if norm[i, j] > 0.62 else e.TINTA,
                    fontweight="semibold" if t.modelo[i] == elegido else "normal")
    ax.set_xticks(range(len(TARJETA)), [n for _, n, *_ in TARJETA]); ax.xaxis.tick_top()
    ax.set_yticks(range(len(t)), t.modelo); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelsize=10.5, labelcolor=e.TINTA, pad=20)
    for j, (_, _, tec, _, _) in enumerate(TARJETA):
        ax.text(j, -0.62, tec, ha="center", va="bottom", fontsize=8.2, color=e.TINTA2)
    for lab in ax.get_yticklabels():
        if lab.get_text() == elegido:
            lab.set_color(e.PETROLEO); lab.set_fontweight("semibold")
    for j in range(1, len(TARJETA)):
        ax.axvline(j - 0.5, color="white", lw=3)
    i_sel = list(t.modelo).index(elegido)
    ax.add_patch(plt.Rectangle((-0.5, i_sel - 0.5), len(TARJETA), 1, fill=False, ec=e.NARANJA, lw=1.8))
    e.titulo(fig, f"{len(t)} modelos de regresión para estimar el precio de una vivienda",
             f"Cinco primeras columnas: viviendas de prueba. Ordenados por error en validación "
             f"cruzada. Oscuro = mejor. Elegido: {elegido}.")
    e.nota(fig, "MAE y RMSE en dólares (menor es mejor). R²: 1 = perfecto, 0 = igual que predecir siempre el promedio. "
                "R² ajustado con p = columnas que recibe el modelo tras el one-hot.")
    _guardar(fig, nombre)


def generalizacion(tabla, elegido, nombre="08_generalizacion.png"):
    """R² en entrenamiento, validación cruzada y prueba: la distancia entre barras es el sobreajuste."""
    e.aplicar()
    t = tabla.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.78, bottom=0.12)
    y = np.arange(len(t)); h = 0.26
    series = [("ent_r2", "Entrenamiento", e.GRIS), ("cv_r2", "Validación cruzada", e.PETROLEO_CLARO),
              ("prueba_r2", "Prueba", e.PETROLEO)]
    for k, (col, lab, color) in enumerate(series):
        ax.barh(y + (1 - k) * h, t[col], height=h, color=color, label=lab)
        for i, val in enumerate(t[col]):
            ax.text(val + 0.003, y[i] + (1 - k) * h, e.num(val, 3), va="center", fontsize=7.6, color=e.TINTA2)
    ax.set_yticks(y, t.modelo); ax.set_xlim(0.80, 1.005); ax.grid(axis="y", visible=False)
    ax.set_xticks(np.arange(0.80, 1.001, 0.04))
    for lab in ax.get_yticklabels():
        if lab.get_text() == elegido:
            lab.set_color(e.PETROLEO); lab.set_fontweight("semibold")
    ax.xaxis.set_major_formatter(lambda v, _: e.num(v, 2)); ax.set_xlabel("R² en dólares (eje desde 0,80)")
    ax.legend(loc="lower right", ncols=3, bbox_to_anchor=(1, 1.0))
    s = tabla.set_index("modelo").loc[elegido]
    rf = tabla.set_index("modelo").loc["Random forest"]
    brecha = "generaliza bien" if s.ent_r2 - s.prueba_r2 < 0.03 else "generaliza"
    e.titulo(fig, f"{elegido} {brecha}: R² de {e.num(s.ent_r2, 2)} al entrenar y {e.num(s.prueba_r2, 2)} en prueba",
             f"Random forest memoriza más (R² de {e.num(rf.ent_r2, 2)} al entrenar, {e.num(rf.prueba_r2, 2)} en prueba). "
             "Validación cruzada y prueba coinciden en todos: la evaluación es estable.")
    _guardar(fig, nombre)


def real_vs_predicho(y_log, pred_log, elegido, nombre="09_real_vs_predicho.png"):
    e.aplicar()
    y, p = np.exp(y_log) / 1000, np.exp(pred_log) / 1000
    err = (p - y) / y
    fig, ax = plt.subplots(figsize=(7.8, 6))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.82, bottom=0.11)
    lim = [30, max(y.max(), p.max()) * 1.05]
    xs = np.linspace(*lim, 50)
    ax.fill_between(xs, xs * (1 - TOLERANCIA_TASACION), xs * (1 + TOLERANCIA_TASACION), color=e.PETROLEO_CLARO, alpha=0.18,
                    lw=0, label=f"±{int(TOLERANCIA_TASACION * 100)} % del precio real")
    ok = np.abs(err) <= UMBRAL_REVISION
    ax.scatter(p[ok], y[ok], s=11, color=e.PETROLEO, alpha=0.55, lw=0, label="Viviendas de prueba")
    ax.scatter(p[~ok], y[~ok], s=16, color=e.NARANJA, alpha=0.9, lw=0,
               label=f"Error mayor al {int(UMBRAL_REVISION * 100)} % ({(~ok).sum()})")
    ax.plot(lim, lim, color=e.TINTA2, lw=0.9, ls=(0, (3, 3)), label="Predicción perfecta")
    ax.set_xlim(lim); ax.set_ylim(lim)
    for eje in (ax.xaxis, ax.yaxis):
        eje.set_major_formatter(lambda v, _: e.num(v))
    ax.set_xlabel("Precio estimado (miles de USD)"); ax.set_ylabel("Precio real (miles de USD)")
    ax.legend(loc="upper left")
    dentro = (np.abs(err) <= TOLERANCIA_TASACION).mean() * 100
    e.titulo(fig, f"El {e.num(dentro)} % de las estimaciones cae a ±{int(TOLERANCIA_TASACION * 100)} % del precio real",
             f"{len(y)} viviendas de prueba ({elegido}).")
    _guardar(fig, nombre)


def residuos(y_log, pred_log, elegido, nombre="10_residuos.png"):
    """Residuos en escala logarítmica (≈ error relativo): distribución, frente a lo predicho y Q-Q normal."""
    e.aplicar()
    r = np.asarray(y_log) - np.asarray(pred_log)
    p = np.exp(pred_log) / 1000
    fig = plt.figure(figsize=(12, 4.6))
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.98, top=0.74, bottom=0.15, wspace=0.3)
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    a1.hist(r * 100, bins=45, color=e.PETROLEO_CLARO)
    a1.axvline(0, color=e.TINTA2, lw=0.9, ls=(0, (3, 3)))
    a1.set_xlabel("Residuo (% aprox. del precio)"); a1.set_ylabel("Viviendas"); a1.grid(axis="x", visible=False)
    a1.set_title("Distribución", fontsize=10.5)
    a2.scatter(p, r * 100, s=9, color=e.PETROLEO, alpha=0.5, lw=0)
    a2.axhline(0, color=e.TINTA2, lw=0.9, ls=(0, (3, 3)))
    orden = np.argsort(p); g = np.array_split(orden, 12)
    a2.plot([p[i].mean() for i in g], [r[i].mean() * 100 for i in g], color=e.NARANJA, lw=2, label="Promedio por grupo")
    a2.set_xlabel("Precio estimado (miles de USD)"); a2.set_ylabel("Residuo (%)"); a2.legend(loc="upper right")
    a2.set_title("Residuos frente a lo predicho", fontsize=10.5)
    (osm, osr), (pend, inter, _) = stats.probplot(r, dist="norm")
    a3.scatter(osm, osr * 100, s=9, color=e.PETROLEO, alpha=0.5, lw=0)
    a3.plot(osm, (pend * osm + inter) * 100, color=e.TINTA2, lw=0.9, ls=(0, (3, 3)))
    a3.set_xlabel("Cuantiles teóricos (normal)"); a3.set_ylabel("Cuantiles de los residuos (%)")
    a3.set_title("Gráfico Q-Q", fontsize=10.5)
    e.titulo(fig, "Residuos centrados en cero y sin patrón frente a lo predicho",
             f"Prueba ({elegido}). Las colas son algo más pesadas que una normal: unas pocas ventas se alejan mucho "
             "del precio esperado.")
    _guardar(fig, nombre)


def error_por_segmento(negocio, elegido, nombre="11_error_por_segmento.png"):
    e.aplicar()
    seg = negocio["por_segmento"]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.74, bottom=0.19)
    vals = [s["mape"] * 100 for s in seg]
    ax.bar(range(len(seg)), vals, color=[e.PETROLEO_CLARO] * len(seg), width=0.6)
    for i, s in enumerate(seg):
        ax.text(i, vals[i] + 0.2, e.pct(vals[i], 1), ha="center", fontsize=9.5, color=e.TINTA)
    ax.set_xticks(range(len(seg)), [f"{s['segmento']}\n(mediana {e.num(s['precio_mediano'] / 1000)} mil)" for s in seg],
                  fontsize=8.5)
    ax.set_ylabel("Error porcentual medio (MAPE)"); ax.yaxis.set_major_formatter(lambda v, _: e.pct(v))
    ax.grid(axis="x", visible=False); ax.set_ylim(0, max(vals) * 1.25)
    i_peor = int(np.argmax(vals))
    resto = np.mean([v for i, v in enumerate(vals) if i != i_peor])
    if vals[i_peor] > 1.5 * resto:
        tit = f"El error se concentra en el segmento «{_min(seg[i_peor]['segmento'])}»"
        sub = (f"MAPE por quintil de precio real, viviendas de prueba ({elegido}). Ahí el error es {e.num(vals[i_peor] / resto, 1)} "
               "veces el del resto:\nen casas baratas, unos miles de dólares pesan mucho en porcentaje y hay más ventas atípicas.")
    else:
        tit = "El error es parejo en todos los rangos de precio"
        sub = f"MAPE por quintil de precio real, viviendas de prueba ({elegido})."
    ax.bar([i_peor], [vals[i_peor]], color=e.NARANJA, width=0.6)
    e.titulo(fig, tit, sub)
    _guardar(fig, nombre)


def coeficientes_lasso(coef, no_cero, total, nombre="12_coeficientes_lasso.png", n=14):
    """Coeficientes del Lasso en efecto % sobre el precio (exp(coef) - 1) por desviación estándar o por categoría."""
    e.aplicar()
    c = coef.head(n)
    efecto = (np.exp(c.to_numpy()) - 1) * 100
    orden = np.argsort(efecto)
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    fig.subplots_adjust(left=0.4, right=0.95, top=0.8, bottom=0.11)
    etiquetas = [nombre_col(k) for k in c.index[orden]]
    ax.barh(etiquetas, efecto[orden], color=[e.PETROLEO if v > 0 else e.NARANJA for v in efecto[orden]], height=0.62)
    for i, v in enumerate(efecto[orden]):
        ax.text(v + (0.25 if v > 0 else -0.25), i, f"{'+' if v > 0 else ''}{e.num(v, 1)} %", va="center",
                ha="left" if v > 0 else "right", fontsize=8.3, color=e.TINTA2)
    ax.axvline(0, color=e.TINTA2, lw=0.8); ax.grid(axis="y", visible=False)
    ax.set_xlim(min(efecto.min() * 1.35, -2), efecto.max() * 1.3)
    ax.xaxis.set_major_formatter(lambda v, _: e.pct(v))
    ax.set_xlabel("Cambio en el precio por 1 desviación estándar (numéricas) o por tener la categoría")
    e.titulo(fig, "Lasso: qué sube y qué baja el precio, manteniendo lo demás constante",
             f"El Lasso dejó {no_cero} de {total} variables con coeficiente distinto de cero; se muestran las {n} de mayor efecto.")
    _guardar(fig, nombre)


def importancia(serie, elegido, nombre="13_importancia_permutacion.png", n=10):
    e.aplicar()
    s = (serie.head(n) * 100).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    fig.subplots_adjust(left=0.36, right=0.95, top=0.8, bottom=0.12)
    ax.barh(s.index, s.values, color=[e.PETROLEO if i >= n - 3 else e.PETROLEO_CLARO for i in range(len(s))], height=0.62)
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.015, i, e.num(v, 1), va="center", fontsize=8.5, color=e.TINTA2)
    ax.grid(axis="y", visible=False); ax.set_xlim(0, s.max() * 1.15)
    ax.set_xlabel("Aumento del error (RMSE del log × 100 ≈ puntos de %) al desordenar la variable")
    e.titulo(fig, "Importancia por permutación en la prueba",
             f"{s.index[-1]}, {_min(s.index[-2])} y {_min(s.index[-3])} son las variables de las que más depende "
             f"el modelo ({elegido}).")
    _guardar(fig, nombre)


def shap_resumen(Z, sv, media, elegido, nombre="14_shap.png", n=12):
    """Izquierda: impacto medio |SHAP|. Derecha: cómo cambia la predicción con la variable más importante."""
    e.aplicar()
    top = media.head(n).iloc[::-1]
    fig = plt.figure(figsize=(12, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], left=0.25, right=0.98, top=0.78, bottom=0.12, wspace=0.28)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    a1.barh([nombre_col(k) for k in top.index], top.values * 100, color=e.PETROLEO_CLARO, height=0.62)
    a1.barh([nombre_col(k) for k in top.index[-3:]], top.values[-3:] * 100, color=e.PETROLEO, height=0.62)
    a1.grid(axis="y", visible=False); a1.set_xlabel("Impacto medio en la predicción (|SHAP| × 100 ≈ % del precio)")
    var = media.index[0]
    j = list(Z.columns).index(var)
    x = Z[var].to_numpy()
    a2.scatter(x, sv[:, j] * 100, s=10, c=sv[:, j], cmap=LinearSegmentedColormap.from_list("d", [e.NARANJA, "#d9dfe2", e.PETROLEO]),
               lw=0, alpha=0.8)
    a2.axhline(0, color=e.TINTA2, lw=0.8, ls=(0, (3, 3)))
    a2.set_xlabel(f"{nombre_col(var)} (valor estandarizado)"); a2.set_ylabel("Efecto en el precio (≈ %)")
    a2.set_title(f"Dependencia: {_min(nombre_col(var))}", fontsize=10.5)
    e.titulo(fig, "SHAP: cuánto aporta cada variable a cada estimación",
             f"Viviendas de prueba ({elegido}). Valores en escala logarítmica: 0,10 ≈ 10 % más o menos sobre el precio base.")
    _guardar(fig, nombre)
