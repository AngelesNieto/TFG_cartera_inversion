# TFG: predicción de rendimientos y optimización de carteras con ETFs

Trabajo de Fin de Grado (Economía y Negocios Internacionales).
Línea de trabajo: Métodos estadísticos de Análisis de Datos.
Tutor: Luis Rivera · Depósito previsto: 12 de febrero de 2027.

**Pregunta central:** ¿mejoran las predicciones de rendimientos obtenidas con aprendizaje automático (XGBoost) las carteras de Markowitz frente a los métodos tradicionales?

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `src/` | Scripts en Python (descarga de datos, modelos, backtesting) |
| `notebooks/` | Cuadernos Jupyter de exploración y resultados |
| `data/` | Datos descargados (CSV) |
| `figures/` | Gráficos para la memoria |
| `docs/` | Propuesta, notas y reuniones con el tutor |

## Puesta en marcha

```bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/descargar_datos_etfs.py
```

Ejecuta el script siempre desde la raíz del repositorio para que los datos se guarden en `data/`.

## Datos

- Ocho ETFs (SPY, EFA, EEM, IEF, LQD, VNQ, GLD, DBC): precios ajustados de Yahoo Finance.
- Tipo libre de riesgo y variables macro: FRED.
- Frecuencia mensual, febrero de 2007 a noviembre de 2026.

## Estado

- [ ] Fase 1 (14-20 dic): comprobar la descarga de datos
- [ ] Fase 2 (21 dic - 4 ene): datos y marco teórico
- [ ] Fase 3 (5-18 ene): modelos de predicción
- [ ] Fase 4 (19-28 ene): optimización y backtesting
- [ ] Fase 5 (29 ene - 5 feb): resultados y redacción
- [ ] Fase 6 (6-12 feb): revisión y depósito
