"""Rutas, semilla y parámetros del proyecto (todo lo configurable está aquí)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "AmesHousing.csv"
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "salidas"
MODELOS = ROOT / "models"
DASH = ROOT / "dashboard"

SEMILLA = 42
TAMANO_PRUEBA = 0.20          # viviendas reservadas para la evaluación final (se usan una sola vez)
PLIEGUES = 5                  # validación cruzada sobre el 80 % de entrenamiento

# Variable objetivo: precio de venta en dólares. Se modela su logaritmo y las métricas se reportan en dólares.
OBJETIVO = "SalePrice"

# Se excluyen las viviendas de más de 4.000 pies² habitables:
# 3 son ventas parciales que no reflejan el valor de mercado y 2 son mansiones fuera del rango de la base.
AREA_MAXIMA_PIES2 = 4000

PIES2_A_M2 = 0.092903

# Uso de negocio: una tasación "acertada" queda a ±10 % del precio real; una diferencia de más del 20 %
# marca una venta para revisar (posible sobre o subvaloración).
TOLERANCIA_TASACION = 0.10
UMBRAL_REVISION = 0.20
