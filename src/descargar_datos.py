"""Descarga la base de Ames y la guarda como CSV en data/ (el CSV ya viene en el repositorio).

La fuente y su licencia están en la sección 3 del README.
Uso: python -m src.descargar_datos
"""
import tempfile
import urllib.request
from pathlib import Path

from .config import DATA

URL = "https://raw.githubusercontent.com/topepo/AmesHousing/master/data/ames_raw.rda"


def main():
    import pyreadr  # solo se necesita para este paso

    with tempfile.TemporaryDirectory() as tmp:
        destino = Path(tmp) / "ames_raw.rda"
        urllib.request.urlretrieve(URL, destino)
        df = pyreadr.read_r(str(destino))["ames_raw"]
    DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA, index=False)
    print(f"{len(df):,} viviendas y {df.shape[1]} columnas guardadas en {DATA}")


if __name__ == "__main__":
    main()
