"""Estilo común de las figuras: misma paleta y tipografía que el portafolio.

Si las fuentes IBM Plex están en reports/fuentes/ se registran; si no, se usa DejaVu Sans.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

# Paleta del portafolio
PETROLEO = "#0f5560"      # modelo elegido, serie principal
PETROLEO_CLARO = "#7fb0b5"
NARANJA = "#e8590c"       # alertas, lo que se quiere resaltar
GRIS = "#b4bec3"          # series de contexto
TINTA = "#1d2327"
TINTA2 = "#56616a"
GRILLA = "#e3e8ea"
FONDO = "#ffffff"

_FUENTES = Path(__file__).resolve().parents[1] / "reports" / "fuentes"


def _registrar_fuentes() -> str:
    archivos = sorted(_FUENTES.glob("*.ttf")) if _FUENTES.exists() else []
    for f in archivos:
        font_manager.fontManager.addfont(str(f))
    return "IBM Plex Sans" if archivos else "DejaVu Sans"


def aplicar() -> None:
    familia = _registrar_fuentes()
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.facecolor": FONDO, "figure.facecolor": FONDO,
        "font.family": familia, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.titlecolor": TINTA, "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.edgecolor": GRILLA, "axes.labelcolor": TINTA2, "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRILLA, "grid.linewidth": 0.7,
        "xtick.color": TINTA2, "ytick.color": TINTA2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "ytick.left": False, "legend.frameon": False, "legend.fontsize": 9,
    })


def titulo(fig, texto: str, subtitulo: str | None = None) -> None:
    """Título a la izquierda con un subtítulo gris opcional (el mensaje principal de la figura)."""
    fig.text(0.012, 0.975, texto, ha="left", va="top", fontsize=13.5, fontweight="semibold", color=TINTA)
    if subtitulo:
        fig.text(0.012, 0.915, subtitulo, ha="left", va="top", fontsize=9.8, color=TINTA2)


def nota(fig, texto: str) -> None:
    fig.text(0.012, 0.012, texto, ha="left", va="bottom", fontsize=7.8, color=TINTA2)


def num(x: float, dec: int = 0) -> str:
    """Formato español: punto de miles y coma decimal."""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x: float, dec: int = 0) -> str:
    return f"{num(x, dec)} %"
