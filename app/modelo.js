// Réplica en JavaScript del modelo elegido (Elastic Net) para estimar precios en el navegador.
// Reproduce la ingeniería de características de src/caracteristicas.py (construir) y el pipeline de
// scikit-learn (imputación por mediana, StandardScaler y one-hot). Los parámetros salen de
// src/exportar_simulador.py, que también verifica que este cálculo coincide con el modelo de Python.
(function (raiz) {
  function derivadas(e) {
    const x = Object.assign({}, e);
    const n = (c) => (x[c] === null || x[c] === undefined || Number.isNaN(x[c]) ? 0 : x[c]);
    x.area_total = n("Total Bsmt SF") + n("1st Flr SF") + n("2nd Flr SF");
    x.banos_totales = n("Full Bath") + 0.5 * n("Half Bath") + n("Bsmt Full Bath") + 0.5 * n("Bsmt Half Bath");
    x.edad_venta = Math.max(0, n("Yr Sold") - n("Year Built"));
    x.anos_desde_remodelacion = Math.max(0, n("Yr Sold") - n("Year Remod/Add"));
    x.porche_total = n("Open Porch SF") + n("Enclosed Porch") + n("3Ssn Porch") + n("Screen Porch") + n("Wood Deck SF");
    x.calidad_x_area = n("Overall Qual") * n("Gr Liv Area");
    x.log_area_habitable = Math.log1p(n("Gr Liv Area"));
    x.log_area_lote = Math.log1p(n("Lot Area"));
    x.tiene_garaje = n("Garage Area") > 0 ? 1 : 0;
    x.tiene_sotano = n("Total Bsmt SF") > 0 ? 1 : 0;
    x.tiene_chimenea = n("Fireplaces") > 0 ? 1 : 0;
    x.tiene_segundo_piso = n("2nd Flr SF") > 0 ? 1 : 0;
    x.remodelada = n("Year Remod/Add") > n("Year Built") ? 1 : 0;
    x.nueva = x["Sale Type"] === "New" ? 1 : 0;
    return x;
  }

  // Devuelve el logaritmo del precio estimado
  function logPrecio(e, P) {
    const x = derivadas(e);
    let z = P.intercepto;
    for (const [c, p] of Object.entries(P.num)) {
      let v = x[c];
      if (v === null || v === undefined || Number.isNaN(v)) v = p.mediana;
      z += p.coef * (v - p.media) / p.escala;
    }
    for (const [c, p] of Object.entries(P.cat)) {
      let v = x[c];
      if (v === null || v === undefined) v = p.moda;
      z += (v in p.coefs) ? p.coefs[v] : p.otro;
    }
    return z;
  }

  const api = { derivadas, logPrecio, precio: (e, P) => Math.exp(logPrecio(e, P)) };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else raiz.ModeloPrecio = api;
})(this);
