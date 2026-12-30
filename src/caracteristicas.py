"""Ingeniería de características y selección de variables.

- `construir`: variables nuevas calculadas fila por fila con información de la propia vivienda. No usan el
  precio ni estadísticas de otras viviendas, así que pueden calcularse antes de separar entrenamiento y prueba
  sin fuga de información.
- `seleccionar`: decide qué columnas descartar (casi constantes o redundantes) mirando SOLO el entrenamiento.
"""
import numpy as np
import pandas as pd

from .config import OBJETIVO

# Escalas de calidad de la documentación: Ex (excelente) ... Po (pobre); "Ninguno" = no tiene el elemento
CALIDAD = {"Ninguno": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
ORDINALES = {
    "Exter Qual": CALIDAD, "Exter Cond": CALIDAD, "Bsmt Qual": CALIDAD, "Bsmt Cond": CALIDAD,
    "Heating QC": CALIDAD, "Kitchen Qual": CALIDAD, "Fireplace Qu": CALIDAD, "Garage Qual": CALIDAD,
    "Garage Cond": CALIDAD, "Pool QC": CALIDAD,
    "Bsmt Exposure": {"Ninguno": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFin Type 1": {"Ninguno": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFin Type 2": {"Ninguno": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "Garage Finish": {"Ninguno": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
    "Paved Drive": {"N": 0, "P": 1, "Y": 2},
    "Central Air": {"N": 0, "Y": 1},
}

NUEVAS = {
    "area_total": "Área total (sótano + pisos)",
    "banos_totales": "Baños totales",
    "edad_venta": "Edad al vender (años)",
    "anos_desde_remodelacion": "Años desde la remodelación",
    "porche_total": "Área de porches y terraza",
    "calidad_x_area": "Calidad general × área habitable",
    "log_area_habitable": "Área habitable (log)",
    "log_area_lote": "Área del lote (log)",
    "tiene_garaje": "Tiene garaje", "tiene_sotano": "Tiene sótano", "tiene_chimenea": "Tiene chimenea",
    "tiene_segundo_piso": "Tiene segundo piso", "remodelada": "Fue remodelada", "nueva": "Venta de vivienda nueva",
}

# Nombres en español para figuras y textos
NOMBRES = {
    "Overall Qual": "Calidad general", "Overall Cond": "Estado general", "Gr Liv Area": "Área habitable",
    "Total Bsmt SF": "Área del sótano", "1st Flr SF": "Área del primer piso", "2nd Flr SF": "Área del segundo piso",
    "Garage Cars": "Capacidad del garaje (autos)", "Garage Area": "Área del garaje", "Year Built": "Año de construcción",
    "Year Remod/Add": "Año de remodelación", "Full Bath": "Baños completos", "TotRms AbvGrd": "Habitaciones sobre el suelo",
    "Kitchen Qual": "Calidad de la cocina", "Exter Qual": "Calidad exterior", "Bsmt Qual": "Calidad del sótano",
    "Fireplaces": "Chimeneas", "Lot Area": "Área del lote", "Lot Frontage": "Frente del lote",
    "BsmtFin SF 1": "Sótano terminado", "Neighborhood": "Barrio",
    "MS Zoning": "Zonificación", "Garage Finish": "Acabado del garaje", "Heating QC": "Calidad de la calefacción",
    "Fireplace Qu": "Calidad de la chimenea", "Central Air": "Aire central", "Bsmt Exposure": "Exposición del sótano",
    "BsmtFin Type 1": "Tipo de sótano terminado", "Sale Condition": "Condición de la venta", "Functional": "Funcionalidad",
    "Garage Qual": "Calidad del garaje", "Wood Deck SF": "Terraza de madera", "Open Porch SF": "Porche abierto",
    "Screen Porch": "Porche con malla", "Lot Shape": "Forma del lote", "Bsmt Unf SF": "Sótano sin terminar",
    "Bedroom AbvGr": "Habitaciones", "Half Bath": "Medios baños", "MS SubClass": "Tipo de vivienda",
    "Condition 1": "Entorno cercano", "Bldg Type": "Tipo de edificación", "House Style": "Estilo de la casa",
    "Foundation": "Cimentación", "Kitchen AbvGr": "Cocinas", "Paved Drive": "Entrada pavimentada",
    "Yr Sold": "Año de venta", "Mo Sold": "Mes de venta", "Exterior 1st": "Revestimiento exterior",
    "Land Contour": "Contorno del terreno", "Lot Config": "Configuración del lote", "Roof Style": "Tipo de techo",
    "Pool QC": "Calidad de la piscina", "Misc Feature": "Elemento adicional", "Alley": "Acceso por callejón",
    "Fence": "Cerca", "Mas Vnr Type": "Tipo de enchape", "Garage Yr Blt": "Año del garaje",
    "Garage Cond": "Condición del garaje", "Garage Type": "Tipo de garaje", "BsmtFin Type 2": "Tipo de sótano terminado 2",
    "Bsmt Cond": "Condición del sótano", "Low Qual Fin SF": "Área terminada de baja calidad",
    "BsmtFin SF 2": "Sótano terminado 2", "Enclosed Porch": "Porche cerrado", "3Ssn Porch": "Porche de tres estaciones",
    "Pool Area": "Área de piscina", "Misc Val": "Valor de elementos adicionales", "Bsmt Full Bath": "Baños completos del sótano",
    "Bsmt Half Bath": "Medios baños del sótano", "Exter Cond": "Estado exterior", "Street": "Tipo de calle",
    "Utilities": "Servicios públicos", "Condition 2": "Entorno cercano 2", "Electrical": "Sistema eléctrico",
    "Heating": "Calefacción", "Roof Matl": "Material del techo", "Exterior 2nd": "Revestimiento exterior 2",
    "Land Slope": "Pendiente del terreno", "Sale Type": "Tipo de venta", "Mas Vnr Area": "Área de enchape",
    **NUEVAS,
}


# Valores de categorías que aparecen en las figuras (el resto se muestra con su código original)
VALORES = {
    "infrequent_sklearn": "categorías poco frecuentes", "BrkFace": "ladrillo visto", "AsbShng": "tejas de asbesto",
    "Abnorml": "anormal (remate, embargo)", "Partial": "parcial (casa nueva)", "C (all)": "comercial", "RM": "residencial media densidad",
    "RL": "residencial baja densidad", "Crawfor": "Crawford", "MeadowV": "Meadow Village", "StoneBr": "Stone Brook",
    "NridgHt": "Northridge Heights", "NoRidge": "Northridge", "Edwards": "Edwards", "OldTown": "Old Town",
    "IDOTRR": "Iowa DOT y ferrocarril", "Somerst": "Somerset", "BrkSide": "Brookside", "ClearCr": "Clear Creek",
    "CollgCr": "College Creek", "NAmes": "North Ames", "NWAmes": "Northwest Ames", "GrnHill": "Green Hills",
    "PConc": "concreto vaciado", "CBlock": "bloque de concreto", "BrkTil": "ladrillo y teja", "Wood": "madera",
    "Stone": "piedra", "Norm": "normal", "Feedr": "junto a vía secundaria", "Artery": "junto a vía arterial",
    "1Fam": "unifamiliar", "Twnhs": "casa adosada", "TwnhsE": "casa adosada (extremo)", "Duplex": "dúplex",
    "Attchd": "adosado", "Detchd": "independiente", "BuiltIn": "integrado", "Ninguno": "no tiene",
    "New": "nueva", "WD": "escritura estándar", "COD": "tribunal", "VinylSd": "vinilo", "HdBoard": "tablero duro",
    "MetalSd": "metal", "Wd Sdng": "madera", "CemntBd": "fibrocemento", "Plywood": "contrachapado",
}


def nombre(col: str) -> str:
    """Nombre legible de una columna, incluidas las columnas one-hot que genera el pipeline (col_valor)."""
    if col in NOMBRES:
        return NOMBRES[col]
    for base in sorted(NOMBRES, key=len, reverse=True):
        if col.startswith(base + "_"):
            valor = col[len(base) + 1:]
            return f"{NOMBRES[base]}: {VALORES.get(valor, valor)}"
    return col


def construir(d: pd.DataFrame) -> pd.DataFrame:
    x = d.copy()
    for col, mapa in ORDINALES.items():
        x[col] = x[col].map(mapa).astype(float)
    x["area_total"] = x["Total Bsmt SF"] + x["1st Flr SF"] + x["2nd Flr SF"]
    x["banos_totales"] = x["Full Bath"] + 0.5 * x["Half Bath"] + x["Bsmt Full Bath"] + 0.5 * x["Bsmt Half Bath"]
    x["edad_venta"] = (x["Yr Sold"] - x["Year Built"]).clip(lower=0)
    x["anos_desde_remodelacion"] = (x["Yr Sold"] - x["Year Remod/Add"]).clip(lower=0)
    x["porche_total"] = x[["Open Porch SF", "Enclosed Porch", "3Ssn Porch", "Screen Porch", "Wood Deck SF"]].sum(axis=1)
    x["calidad_x_area"] = x["Overall Qual"] * x["Gr Liv Area"]
    x["log_area_habitable"] = np.log1p(x["Gr Liv Area"])
    x["log_area_lote"] = np.log1p(x["Lot Area"])
    x["tiene_garaje"] = (x["Garage Area"] > 0).astype(int)
    x["tiene_sotano"] = (x["Total Bsmt SF"] > 0).astype(int)
    x["tiene_chimenea"] = (x["Fireplaces"] > 0).astype(int)
    x["tiene_segundo_piso"] = (x["2nd Flr SF"] > 0).astype(int)
    x["remodelada"] = (x["Year Remod/Add"] > x["Year Built"]).astype(int)
    x["nueva"] = (x["Sale Type"] == "New").astype(int)
    return x


def separar_xy(x: pd.DataFrame):
    return x.drop(columns=OBJETIVO), np.log(x[OBJETIVO].to_numpy())


def vif(X: pd.DataFrame) -> pd.Series:
    """Factor de inflación de la varianza de cada columna numérica: VIF_j = 1 / (1 - R²_j)."""
    Z = X.dropna()
    Z = (Z - Z.mean()) / Z.std(ddof=0)
    salida = {}
    for c in Z.columns:
        otras = np.column_stack([np.ones(len(Z)), Z.drop(columns=c).to_numpy()])
        coef, *_ = np.linalg.lstsq(otras, Z[c].to_numpy(), rcond=None)
        r2 = 1 - ((Z[c].to_numpy() - otras @ coef) ** 2).sum() / (Z[c].to_numpy() ** 2).sum()
        salida[c] = 1 / max(1 - r2, 1e-9)
    return pd.Series(salida).sort_values(ascending=False)


def seleccionar(X_tr: pd.DataFrame, umbral_constante=0.99, umbral_vif=10) -> dict:
    """Columnas a descartar, decididas solo con el entrenamiento.

    1. Casi constantes: una categoría o valor ocupa más del 99 % de las viviendas (no aportan información).
    2. Redundantes: entre las numéricas originales, se elimina de forma iterativa la de mayor VIF mientras supere 10,
       sin tocar las variables nuevas (que se construyen a propósito como combinación de otras).
    """
    constantes = [c for c in X_tr.columns if X_tr[c].value_counts(normalize=True, dropna=False).iloc[0] > umbral_constante]
    num = [c for c in X_tr.select_dtypes("number").columns if c not in NUEVAS and c not in constantes]
    actuales, redundantes, historial = list(num), [], []
    while True:
        v = vif(X_tr[actuales])
        if v.iloc[0] <= umbral_vif:
            break
        historial.append({"variable": v.index[0], "vif": round(float(v.iloc[0]), 1)})
        redundantes.append(v.index[0])
        actuales.remove(v.index[0])
    return {"constantes": constantes, "redundantes": redundantes, "historial_vif": historial,
            "vif_final": vif(X_tr[actuales]).round(2).to_dict()}
