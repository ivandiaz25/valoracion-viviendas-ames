"""Análisis exploratorio (figuras 01 a 06), resumen descriptivo y datos del dashboard.
Uso: python -m src.analisis

Las decisiones de modelado se toman mirando solo el 80 % de entrenamiento (misma separación que src/entrenar.py),
para que la prueba siga siendo información nueva. El dashboard sí muestra todas las ventas: es descriptivo.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split

from . import estilo as e
from .caracteristicas import NOMBRES, NUEVAS, construir, seleccionar, vif
from .config import AREA_MAXIMA_PIES2, DASH, FIG, OUT, PIES2_A_M2, SEMILLA, TAMANO_PRUEBA
from .datos import SIN_ELEMENTO_CAT, SIN_ELEMENTO_NUM, cargar, cargar_crudo, guardar_controles


def _guardar(fig, nombre):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / nombre)
    plt.close(fig)


def entrenamiento():
    x = construir(cargar())
    tr, _ = train_test_split(x, test_size=TAMANO_PRUEBA, stratify=pd.qcut(x["SalePrice"], 10, labels=False),
                             random_state=SEMILLA)
    return tr


def fig_objetivo(tr):
    e.aplicar()
    p = tr["SalePrice"] / 1000
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.14, wspace=0.22)
    a1.hist(p, bins=50, color=e.PETROLEO_CLARO)
    a1.axvline(p.median(), color=e.NARANJA, lw=1.4)
    a1.text(p.median() * 1.05, a1.get_ylim()[1] * 0.9, f"mediana {e.num(p.median())} mil", color=e.NARANJA, fontsize=9)
    a1.set_xlabel("Precio de venta (miles de USD)"); a1.set_ylabel("Viviendas"); a1.grid(axis="x", visible=False)
    a1.set_title(f"Precio: asimetría {e.num(stats.skew(p), 2)}", fontsize=10.5)
    a2.hist(np.log(tr["SalePrice"]), bins=50, color=e.PETROLEO)
    a2.set_xlabel("Logaritmo del precio"); a2.grid(axis="x", visible=False)
    a2.set_title(f"Log del precio: asimetría {e.num(stats.skew(np.log(tr['SalePrice'])), 2)}", fontsize=10.5)
    e.titulo(fig, "El precio tiene cola a la derecha; su logaritmo es casi simétrico",
             f"{len(tr):,} viviendas de entrenamiento. Por eso se modela el log del precio y las métricas se devuelven a dólares."
             .replace(",", "."))
    _guardar(fig, "01_distribucion_precio.png")


def fig_faltantes():
    e.aplicar()
    crudo = cargar_crudo()
    f = (crudo.isna().mean() * 100)
    f = f[f > 0].sort_values().tail(16)
    significado = [c in SIN_ELEMENTO_CAT + SIN_ELEMENTO_NUM + ["Garage Yr Blt"] for c in f.index]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    fig.subplots_adjust(left=0.3, right=0.95, top=0.78, bottom=0.11)
    etiquetas = [NOMBRES.get(c, c) for c in f.index]
    ax.barh(etiquetas, f.values, color=[e.PETROLEO_CLARO if s else e.NARANJA for s in significado], height=0.65)
    for i, v in enumerate(f.values):
        ax.text(v + 0.8, i, e.pct(v, 1), va="center", fontsize=8.3, color=e.TINTA2)
    ax.grid(axis="y", visible=False); ax.set_xlim(0, 112); ax.xaxis.set_major_formatter(lambda v, _: e.pct(v))
    ax.set_xlabel("% de viviendas con el dato vacío")
    e.titulo(fig, "Casi todos los vacíos significan «no tiene»: piscina, callejón, cerca, chimenea",
             "Azul: ausencia del elemento, se codifica como «Ninguno» o 0. Naranja: dato realmente perdido, se imputa\n"
             "con la mediana del entrenamiento dentro del pipeline.")
    _guardar(fig, "02_valores_faltantes.png")


def fig_correlaciones(tr):
    e.aplicar()
    num = tr.select_dtypes("number").drop(columns=["SalePrice"])
    num = num.drop(columns=[c for c in num.columns if c.startswith("log_") or c == "edad_venta"])
    corr = num.corrwith(np.log(tr["SalePrice"]), method="spearman").dropna()
    top = corr.abs().sort_values(ascending=False).head(11).index.tolist()
    m = pd.concat([np.log(tr["SalePrice"]).rename("Precio (log)"), num[top].rename(columns=lambda c: NOMBRES.get(c, c))],
                  axis=1).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 7.6))
    fig.subplots_adjust(left=0.3, right=0.98, top=0.84, bottom=0.27)
    cmap = sns.diverging_palette(25, 200, s=80, l=45, as_cmap=True)
    sns.heatmap(m, ax=ax, cmap=cmap, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7.5}, cbar=False,
                linewidths=1, linecolor="white", mask=np.triu(np.ones_like(m, dtype=bool), k=1))
    for t in ax.texts:
        t.set_text(t.get_text().replace(".", ","))
    ax.tick_params(length=0, labelsize=8.5); ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    e.titulo(fig, "Calidad y tamaño son lo que más se mueve con el precio",
             "Correlación de Spearman entre el log del precio y las 11 variables más relacionadas (entrenamiento).\n"
             "Varias predictoras también se correlacionan entre sí: un aviso de multicolinealidad.")
    _guardar(fig, "03_correlaciones.png")
    return corr.sort_values(ascending=False)


def fig_relaciones(tr):
    e.aplicar()
    fig = plt.figure(figsize=(13, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1.2], left=0.05, right=0.98, top=0.76, bottom=0.17, wspace=0.3)
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    area = tr["Gr Liv Area"] * PIES2_A_M2
    sc = a1.scatter(area, tr["SalePrice"] / 1000, c=tr["Overall Qual"], cmap="crest", s=8, alpha=0.7, lw=0)
    a1.set_xlabel("Área habitable (m²)"); a1.set_ylabel("Precio (miles de USD)")
    a1.set_title("Área habitable (color = calidad general)", fontsize=10.5)
    fig.colorbar(sc, ax=a1, pad=0.01, shrink=0.8).outline.set_visible(False)
    grupos = [tr.loc[tr["Overall Qual"] == q, "SalePrice"] / 1000 for q in range(1, 11)]
    a2.boxplot(grupos, positions=range(1, 11), widths=0.6, patch_artist=True, showfliers=False,
               boxprops={"facecolor": e.PETROLEO_CLARO, "edgecolor": e.PETROLEO}, medianprops={"color": e.NARANJA, "lw": 1.6},
               whiskerprops={"color": e.TINTA2}, capprops={"color": e.TINTA2})
    a2.set_xlabel("Calidad general (1 = muy pobre, 10 = excelente)"); a2.set_title("Calidad general", fontsize=10.5)
    a2.grid(axis="x", visible=False)
    b = tr.groupby("Neighborhood")["SalePrice"].median().sort_values() / 1000
    sel = pd.concat([b.head(5), b.tail(5)])
    a3.barh(sel.index, sel.values, color=[e.GRIS] * 5 + [e.PETROLEO] * 5, height=0.65)
    for i, v in enumerate(sel.values):
        a3.text(v + 3, i, e.num(v), va="center", fontsize=8.2, color=e.TINTA2)
    a3.set_xlabel("Precio mediano (miles de USD)"); a3.grid(axis="y", visible=False)
    a3.set_title("Los 5 barrios más baratos y los 5 más caros", fontsize=10.5)
    e.titulo(fig, "Más área, más calidad y mejor barrio: tres motores del precio",
             f"Entrenamiento. El barrio más caro ({b.index[-1]}) cuesta {e.num(b.iloc[-1] / b.iloc[0], 1)} veces el más barato "
             f"({b.index[0]}) en mediana.")
    _guardar(fig, "04_relaciones_precio.png")


def fig_atipicos():
    e.aplicar()
    c = cargar_crudo()
    fuera = c["Gr Liv Area"] > AREA_MAXIMA_PIES2
    fig, ax = plt.subplots(figsize=(8.4, 5))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.78, bottom=0.12)
    ax.scatter(c.loc[~fuera, "Gr Liv Area"] * PIES2_A_M2, c.loc[~fuera, "SalePrice"] / 1000, s=7, color=e.PETROLEO_CLARO,
               alpha=0.6, lw=0, label="Ventas del modelo")
    ax.scatter(c.loc[fuera, "Gr Liv Area"] * PIES2_A_M2, c.loc[fuera, "SalePrice"] / 1000, s=40, color=e.NARANJA,
               label=f"Excluidas: más de {e.num(AREA_MAXIMA_PIES2 * PIES2_A_M2)} m² ({fuera.sum()})")
    for _, r in c[fuera].iterrows():
        normal = r["Sale Condition"] == "Normal"
        ax.annotate(r["Sale Condition"], (r["Gr Liv Area"] * PIES2_A_M2, r["SalePrice"] / 1000),
                    xytext=(-8, 4) if normal else (6, -12 if r["Sale Condition"] == "Abnorml" else 4),
                    ha="right" if normal else "left", textcoords="offset points", fontsize=8, color=e.NARANJA)
    ax.set_xlabel("Área habitable (m²)"); ax.set_ylabel("Precio (miles de USD)"); ax.legend(loc="upper left")
    e.titulo(fig, "Cinco ventas fuera de rango, excluidas",
             "Tres son ventas parciales (Partial) de casas enormes a precio de casa media: no reflejan el mercado.\n"
             "El resto de valores extremos se conserva, porque son ventas reales dentro del rango de la base.")
    _guardar(fig, "05_atipicos.png")


def fig_vif(tr):
    e.aplicar()
    X = tr.drop(columns="SalePrice")
    sel = seleccionar(X)
    num = [c for c in X.select_dtypes("number").columns if c not in sel["constantes"] and c not in NUEVAS]
    antes = vif(X[num]).head(10)
    despues = vif(X[[c for c in num if c not in sel["redundantes"]]]).head(10)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.19, right=0.98, top=0.76, bottom=0.13, wspace=0.85)
    for ax, s, tit in ((a1, antes, "Antes"), (a2, despues, "Después de quitar 3 variables")):
        s = s.iloc[::-1]
        v = np.minimum(s.values, 60)
        ax.barh([NOMBRES.get(c, c) for c in s.index], v, color=[e.NARANJA if x > 10 else e.PETROLEO_CLARO for x in s.values],
                height=0.62)
        for i, x in enumerate(s.values):
            ax.text(min(x, 60) + 1.5, i, "∞" if x > 1e6 else e.num(x, 1), va="center", fontsize=8.3, color=e.TINTA2)
        ax.axvline(10, color=e.TINTA2, lw=0.9, ls=(0, (3, 3)))
        ax.set_xlim(0, 68); ax.grid(axis="y", visible=False); ax.set_title(tit, fontsize=10.5)
        ax.set_xlabel("VIF (factor de inflación de la varianza)")
    e.titulo(fig, "Multicolinealidad: tres variables repetían información de otras",
             "El área del sótano sin terminar y la del segundo piso son sumas exactas de otras áreas (VIF infinito); la "
             "condición del garaje duplica su calidad. Umbral: VIF de 10.")
    _guardar(fig, "06_multicolinealidad.png")
    return sel


def resumen(tr, corr, sel) -> dict:
    claves = ["SalePrice", "Gr Liv Area", "Overall Qual", "Year Built", "Total Bsmt SF", "Garage Cars", "Lot Area"]
    desc = tr[claves].describe().T.round(1)
    return {"descriptivo": desc.to_dict(orient="index"),
            "asimetria_precio": float(stats.skew(tr["SalePrice"])),
            "asimetria_log_precio": float(stats.skew(np.log(tr["SalePrice"]))),
            "correlacion_spearman_top": {NOMBRES.get(k, k): round(float(v), 3) for k, v in corr.head(12).items()},
            "barrio_mas_caro": tr.groupby("Neighborhood")["SalePrice"].median().idxmax(),
            "barrio_mas_barato": tr.groupby("Neighborhood")["SalePrice"].median().idxmin(),
            "seleccion": {k: sel[k] for k in ("constantes", "redundantes", "historial_vif")}}


def exportar_dashboard():
    """Una fila por venta (2.925) con las columnas que usa el dashboard."""
    d = cargar()
    filas = pd.DataFrame({
        "b": d["Neighborhood"], "p": d["SalePrice"].astype(int), "a": (d["Gr Liv Area"] * PIES2_A_M2).round(1),
        "q": d["Overall Qual"], "y": d["Year Built"], "ys": d["Yr Sold"], "ms": d["Mo Sold"],
        "t": d["Bldg Type"].map({"1Fam": "Unifamiliar", "TwnhsE": "Casa adosada (extremo)", "Twnhs": "Casa adosada (interior)",
                                 "Duplex": "Dúplex", "2fmCon": "Bifamiliar"}),
        "g": d["Garage Cars"].astype(int), "c": d["Central Air"],
    })
    DASH.mkdir(parents=True, exist_ok=True)
    (DASH / "datos.js").write_text("window.VENTAS = " + filas.to_json(orient="values", force_ascii=False) + ";",
                                   encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    guardar_controles(OUT / "calidad_datos.json")
    tr = entrenamiento()
    fig_objetivo(tr); fig_faltantes(); corr = fig_correlaciones(tr); fig_relaciones(tr); fig_atipicos()
    sel = fig_vif(tr)
    (OUT / "resumen_descriptivo.json").write_text(json.dumps(resumen(tr, corr, sel), ensure_ascii=False, indent=2,
                                                             default=float), encoding="utf-8")
    exportar_dashboard()
    print("Figuras 01-06, resumen descriptivo y datos del dashboard listos")


if __name__ == "__main__":
    main()
