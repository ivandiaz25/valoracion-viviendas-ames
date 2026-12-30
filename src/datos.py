"""Carga, limpieza y controles de calidad de la base de viviendas de Ames (Iowa, 2006-2010).

En esta base, la mayoría de los faltantes NO son datos perdidos: significan que la vivienda no tiene ese
elemento (sin piscina, sin garaje, sin sótano...). La documentación de la base lo indica así, por eso
se reemplazan por "Ninguno" (categóricas) o 0 (áreas y conteos). Solo el frente del lote queda como faltante
real y se imputa dentro del pipeline, con la mediana del entrenamiento.
"""
import json

import numpy as np
import pandas as pd

from .config import AREA_MAXIMA_PIES2, DATA, OBJETIVO

# Faltante = la vivienda no tiene el elemento
SIN_ELEMENTO_CAT = ["Pool QC", "Misc Feature", "Alley", "Fence", "Fireplace Qu", "Garage Type", "Garage Finish",
                    "Garage Qual", "Garage Cond", "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1",
                    "BsmtFin Type 2", "Mas Vnr Type"]
SIN_ELEMENTO_NUM = ["Mas Vnr Area", "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF",
                    "Bsmt Full Bath", "Bsmt Half Bath", "Garage Cars", "Garage Area"]
# Identificadores y columnas que repiten información de otra (año del garaje ≈ año de construcción)
DESCARTAR = ["Order", "PID", "Garage Yr Blt"]


def cargar_crudo() -> pd.DataFrame:
    return pd.read_csv(DATA)


def controles(df: pd.DataFrame) -> dict:
    """Resumen de calidad de la base cruda (se guarda en reports/salidas/calidad_datos.json)."""
    faltantes = df.isna().sum()
    faltantes = faltantes[faltantes > 0].sort_values(ascending=False)
    return {
        "filas": int(len(df)), "columnas": int(df.shape[1]),
        "numericas": int(df.select_dtypes("number").shape[1]) - 2,  # sin Order ni PID
        "categoricas": int(df.select_dtypes(exclude="number").shape[1]),
        "duplicados": int(df.drop(columns=["Order", "PID"]).duplicated().sum()),
        "columnas_con_faltantes": int(len(faltantes)),
        "faltantes": {k: int(v) for k, v in faltantes.items()},
        "faltantes_que_significan_ninguno": int(faltantes.reindex(SIN_ELEMENTO_CAT + SIN_ELEMENTO_NUM).fillna(0).sum()),
        "atipicos_excluidos": int((df["Gr Liv Area"] > AREA_MAXIMA_PIES2).sum()),
    }


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d[SIN_ELEMENTO_CAT] = d[SIN_ELEMENTO_CAT].fillna("Ninguno")
    d[SIN_ELEMENTO_NUM] = d[SIN_ELEMENTO_NUM].fillna(0)
    d = d[d["Gr Liv Area"] <= AREA_MAXIMA_PIES2]
    d = d.drop(columns=DESCARTAR).reset_index(drop=True)
    # MS SubClass es un código de tipo de vivienda, no una cantidad
    d["MS SubClass"] = "MS" + d["MS SubClass"].astype(str)
    return d


def cargar() -> pd.DataFrame:
    """Base limpia, con la variable objetivo, lista para la ingeniería de características."""
    return limpiar(cargar_crudo())


def guardar_controles(ruta) -> dict:
    c = controles(cargar_crudo())
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")
    return c


def objetivo_log(d: pd.DataFrame) -> np.ndarray:
    return np.log(d[OBJETIVO].to_numpy())
