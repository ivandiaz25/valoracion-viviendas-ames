# Cuánto vale una vivienda: tasación automática en Ames, Iowa

**Regresión supervisada de principio a fin · siete modelos comparados con validación cruzada, diagnóstico de residuos, interpretabilidad con SHAP y dashboard de análisis**

[Probar el simulador](https://ivandiaz25.github.io/apps/tasador-viviendas/) · [Ver el dashboard](https://ivandiaz25.github.io/dashboards/viviendas/) · [Ver el caso en el portafolio](https://ivandiaz25.github.io/proyectos/valoracion-viviendas.html) · [Abrir el notebook](notebooks/valoracion_viviendas_ames.ipynb)

> **En resumen.** Se construyó un modelo que estima el precio de venta de una vivienda a partir de su tamaño, calidad, antigüedad, barrio y equipamiento. Se compararon siete modelos (regresión lineal, Ridge, Lasso, Elastic Net, random forest, gradient boosting y LightGBM) con búsqueda de hiperparámetros y validación cruzada de 5 pliegues. Ganó **Elastic Net**: en 585 viviendas de prueba explica el **93,9 % de la variación del precio** (R² ajustado 0,901), con un error medio de **11.956 USD (7,6 %)**. El 79 % de sus estimaciones queda a ±10 % del precio real, y el modelo mantiene un R² de 0,930 al predecir las ventas de 2010 entrenando solo con años anteriores.

![Comparación de modelos](reports/figures/07_comparacion_modelos.png)

## 1. Problema

Una inmobiliaria, un banco que otorga hipotecas o una oficina de tasación necesitan saber cuánto vale una vivienda antes de fijar su precio de lista, aprobar un crédito o cobrar un impuesto. Una tasación profesional toma días; una estimación automática y confiable valora en segundos y concentra la revisión humana en los casos dudosos.

## 2. Objetivo

Estimar el **precio de venta** de una vivienda y responder: qué factores explican el precio, qué variables tienen más capacidad predictiva, qué modelo predice mejor y cómo usar el modelo para decidir.

## 3. Datos

- **Fuente:** base Ames Housing, de Dean De Cock. Son registros de la oficina del tasador de Ames (Iowa, EE. UU.).
- **Descarga directa:** [ames_raw.rda](https://raw.githubusercontent.com/topepo/AmesHousing/master/data/ames_raw.rda), copia sin modificar del paquete AmesHousing (GPL-2). `python -m src.descargar_datos` la convierte a CSV; el CSV ya viene en `data/AmesHousing.csv`.
- **Tamaño:** 2.930 ventas entre 2006 y 2010, 80 variables explicativas (tamaño, calidad, materiales, barrio, garaje, sótano, condiciones de la venta).
- **Variable objetivo:** `SalePrice`, precio de venta en dólares. Se modela su logaritmo y todas las métricas se devuelven a dólares.

**Por qué esta base.** Se compararon cinco bases públicas de regresión con un modelo lineal y LightGBM en validación cruzada:

| Base | Filas | R² lineal | R² LightGBM | Decisión |
|---|---:|---:|---:|---|
| **Viviendas de Ames** | 2.930 | 0,858 | 0,909 | **Elegida:** problema de negocio claro, variables interpretables y espacio para EDA, ingeniería de características e interpretabilidad |
| Resistencia del concreto (UCI) | 1.030 | 0,601 | 0,928 | Solo 8 variables numéricas; poco que analizar |
| Viviendas de California (censo 1990) | 20.640 | 0,641 | 0,840 | Datos agregados por zona, no por vivienda |
| Central de ciclo combinado (UCI) | 9.568 | 0,929 | 0,964 | 4 variables físicas; demasiado simple |
| Alquiler de bicicletas de Seúl (UCI) | 8.760 | — | — | La copia accesible estaba incompleta |

## 4. Metodología

1. Controles de calidad: dimensiones, tipos, faltantes y duplicados (0).
2. Separación 80/20 estratificada por deciles de precio (2.340 entrenamiento, 585 prueba). Todo el EDA y la selección de variables se hacen solo con el entrenamiento.
3. Preparación dentro de un `Pipeline`, para que la imputación, el escalado y el one-hot se ajusten en cada pliegue sin fuga de información.
4. Siete modelos con `GridSearchCV` / `RandomizedSearchCV` y validación cruzada de 5 pliegues.
5. Elección por el menor RMSE del logaritmo del precio en validación cruzada. La prueba se usa una sola vez, al final.
6. Evaluación en dólares (R², R² ajustado, MAE, MSE, RMSE, MAPE), bootstrap pareado, residuos, supuestos y robustez temporal.
7. Interpretabilidad: coeficientes del Lasso, importancia por permutación y SHAP.

## 5. Análisis exploratorio

- **Precio:** asimetría de 1,66; su logaritmo queda casi simétrico (0,02). Se modela `log(precio)` para que los errores sean relativos.
- **Faltantes:** casi todos significan *no tiene* (sin piscina, garaje o sótano) y se reemplazan por "Ninguno" o 0. Solo el frente del lote es un dato perdido (16,7 %) y se imputa con la mediana dentro del pipeline.
- **Relaciones:** las variables más asociadas con el precio son calidad × área habitable (Spearman 0,86), calidad general (0,81) y área total (0,81). La calidad tiene un efecto casi exponencial y el barrio importa: el más caro cuesta 3,7 veces el más barato.
- **Atípicos:** se excluyen solo las 5 ventas de más de 4.000 pies² (372 m²), fuera del rango del resto. El resto de valores extremos se conserva.
- **Multicolinealidad:** dos áreas eran sumas exactas de otras (VIF infinito) y la condición del garaje repetía su calidad (VIF 11,8); se eliminaron, junto con 5 variables casi constantes.

![Relaciones con el precio](reports/figures/04_relaciones_precio.png)

## 6. Preparación

- **Codificación:** escalas de calidad (Excelente a Pobre) como números ordenados; variables nominales con `OneHotEncoder`, agrupando categorías con menos de 10 casos.
- **Escalamiento:** `StandardScaler` (necesario para Ridge, Lasso y Elastic Net).
- **Variables nuevas:** área total, baños totales, edad al vender, años desde la remodelación, área de porches, calidad × área, logaritmos de las áreas e indicadores (garaje, sótano, chimenea, segundo piso, remodelada, venta nueva). Ninguna usa el precio.
- Quedan 84 variables de entrada (60 numéricas y 24 categóricas), que el one-hot convierte en 222 columnas.

## 7. Modelos

| Modelo | Por qué se incluye | Búsqueda |
|---|---|---|
| Regresión lineal | Referencia interpretable | Sin hiperparámetros |
| Ridge | Regularización L2 para variables correlacionadas | 25 valores de alpha |
| Lasso | Regularización L1: selecciona variables | 25 valores de alpha |
| Elastic Net | Combina L1 y L2 | 13 alpha × 5 l1_ratio |
| Random forest | Árboles en paralelo | 12 combinaciones aleatorias |
| Gradient boosting | Árboles en secuencia | 20 combinaciones aleatorias |
| LightGBM | Boosting por histogramas | 25 combinaciones aleatorias |

## 8. Resultados

Métricas en dólares sobre las 585 viviendas de prueba. El **R² ajustado** penaliza las 222 columnas que recibe cada modelo; el **MAPE** es apropiado porque ningún precio es cero.

| Modelo | R² | R² ajustado | MAE (USD) | MSE (USD²) | RMSE (USD) | MAPE | R² validación |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Elastic Net (elegido)** | **0,939** | **0,901** | **11.956** | **3,43 × 10⁸** | **18.512** | **7,6 %** | **0,944** |
| Ridge | 0,938 | 0,900 | 11.970 | 3,46 × 10⁸ | 18.606 | 7,6 % | 0,944 |
| LightGBM | 0,934 | 0,894 | 12.166 | 3,70 × 10⁸ | 19.225 | 7,6 % | 0,945 |
| Lasso | 0,939 | 0,901 | 11.996 | 3,45 × 10⁸ | 18.571 | 7,7 % | 0,944 |
| Gradient boosting | 0,934 | 0,894 | 12.034 | 3,70 × 10⁸ | 19.229 | 7,7 % | 0,943 |
| Regresión lineal | 0,939 | 0,902 | 11.978 | 3,41 × 10⁸ | 18.466 | 7,7 % | 0,938 |
| Random forest | 0,918 | 0,868 | 13.291 | 4,59 × 10⁸ | 21.420 | 8,7 % | 0,919 |

Los modelos están ordenados por error en validación cruzada, que es el criterio de elección.

**Por qué Elastic Net.** Tuvo el menor error en validación cruzada (RMSE del log 0,1083 ± 0,0109). Un bootstrap pareado en la prueba (1.000 remuestreos) muestra que empata con los otros lineales y con el boosting, y que solo random forest es peor de verdad (2.879 USD más de RMSE, IC 95 % de 1.121 a 4.758). Entre empatados se prefiere el lineal regularizado: entrena en menos de un segundo, sus coeficientes se pueden explicar y tiene la menor brecha entre entrenamiento (0,953) y prueba (0,939). Random forest y LightGBM superan 0,98 al entrenar, pero no predicen mejor.

![Generalización](reports/figures/08_generalizacion.png)

## 9. Diagnóstico

- **Entrenamiento, validación y prueba (Elastic Net):**

  | Etapa | R² | R² ajustado | MAE (USD) | RMSE (USD) | MAPE |
  |---|---:|---:|---:|---:|---:|
  | Entrenamiento | 0,953 | 0,948 | 11.886 | 17.281 | 7,0 % |
  | Validación cruzada (fuera de pliegue) | 0,944 | 0,938 | 12.853 | 18.771 | 7,7 % |
  | Prueba | 0,939 | 0,901 | 11.956 | 18.512 | 7,6 % |

  Las tres etapas están cerca: el modelo generaliza y no memoriza.
- **Precisión útil:** el 79 % de las estimaciones queda a ±10 % del precio real; 28 ventas (4,8 %) se alejan más del 20 % y son las que conviene revisar. El error mediano es 8.072 USD (4,8 %).
- **Residuos:** centrados en cero y sin tendencia. Las colas son más pesadas que una normal (curtosis en exceso 13,6, Shapiro-Wilk p < 0,001) por unas pocas ventas atípicas, como remates o ventas entre familiares. Hay heterocedasticidad leve (Breusch-Pagan p < 0,001) y no hay autocorrelación (Durbin-Watson 1,97). Para estimar precios esto no invalida el modelo, pero los intervalos clásicos de los coeficientes no deben tomarse al pie de la letra.
- **Por segmento:** el error se concentra en el 20 % más barato (MAPE 13,5 % frente a 5,6–6,7 % en el resto) y en barrios como Old Town (17,7 %) e IDOTRR (14,8 %).
- **Robustez temporal:** entrenando con 2006-2009 y prediciendo las 341 ventas de 2010, el R² es 0,930 y el MAPE 9,7 %.

![Real frente a estimado](reports/figures/09_real_vs_predicho.png)

![Residuos](reports/figures/10_residuos.png)

## 10. Interpretabilidad

El área habitable, la calidad general y el estado de conservación son las tres variables de las que más depende el modelo, tanto por permutación como por SHAP (el área habitable mueve en promedio ±7,8 % el precio estimado de cada casa). Les siguen el área total, la edad, el área del lote y el sótano terminado. El Lasso deja 121 de 222 columnas con efecto; entre los barrios, Crawford y Stone Brook suben el precio y Meadow Village lo baja, a igual tamaño y calidad.

![SHAP](reports/figures/14_shap.png)

## 11. Conclusiones e impacto

1. **El precio se puede predecir con solidez:** 93,9 % de la variación explicada en la prueba, sin datos de prueba en ninguna decisión.
2. **Más complejo no es mejor:** con buena preparación, un modelo lineal regularizado iguala al boosting y generaliza con menos brecha.
3. **Tasador automático:** con el 79 % de las estimaciones a ±10 %, sirve como primera valoración para fijar precios de lista o validar avalúos, y deja la revisión humana para el 5 % de casos que se alejan más del 20 %.
4. **Palancas de valor:** calidad de acabados, cocina y sótano terminado son las mejoras con más efecto sobre el precio.

### Despliegue: simulador web

El modelo elegido se desplegó en un [simulador](https://ivandiaz25.github.io/apps/tasador-viviendas/) (`app/index.html`): se cambian el barrio, el área, la calidad, la antigüedad o el equipamiento y el precio estimado se actualiza al instante, con su rango probable (percentiles 10 y 90 de los errores en validación cruzada) y el efecto de cada característica frente a una vivienda típica. Como Elastic Net es lineal, `src/exportar_simulador.py` exporta sus coeficientes y la preparación de datos a `app/parametros.js`, y `app/modelo.js` repite el cálculo en el navegador, sin servidor. El mismo script verifica que la réplica da el mismo precio que el modelo de Python en las 585 viviendas de prueba (diferencia máxima de 10⁻¹⁴ en el logaritmo del precio).

## 12. Limitaciones

Datos de una sola ciudad entre 2006 y 2010: el modelo debe reentrenarse con ventas recientes antes de usarse hoy. El error es mayor en las casas más baratas y en algunos barrios antiguos, donde conviene combinar la estimación con revisión humana.

## 13. Cómo ejecutarlo

```
pip install -r requirements.txt
python -m src.descargar_datos   # opcional: el CSV ya viene en data/
python -m src.analisis          # calidad de datos, EDA y figuras 01 a 06
python -m src.entrenar          # siete modelos, diagnóstico, interpretabilidad y figuras 07 a 14 (unos 15 minutos)
python -m src.exportar_simulador # parámetros del simulador web y verificación (requiere Node.js)
```

O abrir `notebooks/valoracion_viviendas_ames.ipynb`, que ejecuta el proceso completo con la interpretación de cada paso. El dashboard (`dashboard/index.html`) y el simulador (`app/index.html`) se abren directamente en el navegador.

### Estructura

```
data/            CSV de Ames Housing
notebooks/       notebook con el desarrollo completo
src/
  config.py          rutas, semilla y parámetros
  datos.py           carga, controles de calidad y limpieza
  caracteristicas.py variables nuevas, codificación ordinal, VIF y nombres en español
  modelos.py         preprocesamiento y catálogo de los siete modelos
  evaluacion.py      métricas en dólares, bootstrap y pruebas de supuestos
  entrenar.py        comparación, modelo final, diagnóstico e interpretabilidad
  exportar_simulador.py  exporta el modelo al simulador web y verifica la réplica
  analisis.py        EDA y datos del dashboard
  figuras.py         figuras del modelado
  estilo.py          estilo común de las figuras
models/          modelo elegido (Elastic Net)
dashboard/       dashboard de análisis (HTML + Plotly)
app/             simulador web del modelo (HTML + JavaScript, sin servidor)
reports/         figures/ y salidas/ (resultados, comparación de modelos y predicciones de prueba)
```

Código bajo licencia MIT. Los datos conservan la licencia de su fuente (sección 3).
