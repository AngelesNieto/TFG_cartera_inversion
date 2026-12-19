"""Variables explicativas y primer modelo de prediccion (fase 3 del plan).

Predice el rendimiento del mes siguiente de cada ETF con XGBoost y lo compara
con la referencia habitual: la media historica de cada ETF.

Validacion walk-forward con ventana expansiva:
  - Las variables en el mes t usan solo informacion disponible hasta t.
  - Para predecir el mes t+1 se entrena solo con filas cuyo objetivo ya se
    conocia en t (sin sesgo de anticipacion).
  - Primera ventana de entrenamiento: 60 meses.

Uso (desde la raiz del repositorio):
    python src/modelo_prediccion.py

Genera:
    data/variables_modelo.csv    panel de variables y objetivo
    data/predicciones.csv        prediccion de XGBoost, media historica y real
    data/metricas_prediccion.csv metricas por ETF y global
    figures/ganancia_acumulada_xgboost.png
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

DATA = Path("data")
FIGS = Path("figures")
FIGS.mkdir(exist_ok=True)

INICIO_MUESTRA = "2007-02-01"  # primer mes con todas las variables disponibles
VENTANA_INICIAL = 60  # meses de entrenamiento antes de la primera prediccion

PARAMS = dict(
    n_estimators=200,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=1,
)


def construir_variables(rend: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Panel (mes, ETF) con variables en t y el rendimiento de t+1 como objetivo."""
    macro = macro.copy()
    macro["vix_cambio"] = macro["vix"].pct_change()
    macro = macro[["letras_3m", "pendiente_10y_3m", "vix", "vix_cambio"]]

    filas = []
    for etf in rend.columns:
        r = rend[etf]
        f = pd.DataFrame(index=rend.index)
        f["etf"] = etf
        f["rend_t"] = r  # rendimiento del propio mes t
        f["rend_t1"] = r.shift(1)
        f["mom_3"] = (1 + r).rolling(3).apply(np.prod, raw=True) - 1
        f["mom_6"] = (1 + r).rolling(6).apply(np.prod, raw=True) - 1
        f["mom_12"] = (1 + r).rolling(12).apply(np.prod, raw=True) - 1
        f["vol_6"] = r.rolling(6).std()
        f["vol_12"] = r.rolling(12).std()
        f = f.join(macro)
        f["objetivo"] = r.shift(-1)  # rendimiento del mes siguiente
        filas.append(f)

    panel = pd.concat(filas)
    panel = panel[panel.index >= INICIO_MUESTRA]
    panel.index.name = "fecha"
    return panel


def matriz_x(df: pd.DataFrame, etfs: list[str]) -> pd.DataFrame:
    x = df.drop(columns=["etf", "objetivo"])
    for e in etfs:  # una columna por ETF (identificador del activo)
        x[f"es_{e}"] = (df["etf"] == e).astype(float)
    return x


def walk_forward(panel: pd.DataFrame) -> pd.DataFrame:
    etfs = sorted(panel["etf"].unique())
    fechas = sorted(panel.index.unique())
    salida = []

    for i in range(VENTANA_INICIAL, len(fechas) - 1):
        t = fechas[i]
        # Entrenamiento: filas hasta t-1 (su objetivo, el mes t, ya se conoce)
        train = panel[panel.index < t].dropna(subset=["objetivo"])
        test = panel[panel.index == t]

        modelo = XGBRegressor(**PARAMS)
        modelo.fit(matriz_x(train, etfs), train["objetivo"])
        pred_xgb = modelo.predict(matriz_x(test, etfs))

        # Referencia: media historica del ETF con el mismo conjunto de entrenamiento
        media = train.groupby("etf")["objetivo"].mean()

        out = pd.DataFrame(
            {
                "fecha_prediccion": t,
                "etf": test["etf"].values,
                "pred_xgb": pred_xgb,
                "pred_media": test["etf"].map(media).values,
                "real": test["objetivo"].values,
            }
        )
        salida.append(out)

    res = pd.concat(salida, ignore_index=True)
    # La fecha del rendimiento predicho es el mes siguiente a la de la prediccion
    res["fecha_objetivo"] = pd.to_datetime(res["fecha_prediccion"]) + pd.offsets.MonthEnd(1)
    return res[["fecha_prediccion", "fecha_objetivo", "etf", "pred_xgb", "pred_media", "real"]]


def diebold_mariano(d: pd.Series) -> tuple[float, float]:
    """Contraste de igual precision: d = perdida(referencia) - perdida(modelo)."""
    n = len(d)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    p = math.erfc(abs(t) / math.sqrt(2))  # dos colas, aproximacion normal
    return t, p


def metricas(res: pd.DataFrame) -> pd.DataFrame:
    filas = {}
    for nombre, g in list(res.groupby("etf")) + [("GLOBAL", res)]:
        e_x = g["real"] - g["pred_xgb"]
        e_m = g["real"] - g["pred_media"]
        # Diferencial de perdida cuadratica (media por fecha para el global)
        d = (e_m**2 - e_x**2).groupby(g["fecha_objetivo"]).mean()
        t, p = diebold_mariano(d)
        filas[nombre] = {
            "n": len(g),
            "RMSE_xgb": math.sqrt((e_x**2).mean()),
            "RMSE_media": math.sqrt((e_m**2).mean()),
            "MAE_xgb": e_x.abs().mean(),
            "MAE_media": e_m.abs().mean(),
            "R2_fuera_muestra": 1 - (e_x**2).sum() / (e_m**2).sum(),
            "acierto_signo_xgb": (np.sign(g["pred_xgb"]) == np.sign(g["real"])).mean(),
            "acierto_signo_media": (np.sign(g["pred_media"]) == np.sign(g["real"])).mean(),
            "DM_t": t,
            "DM_p": p,
        }
    return pd.DataFrame(filas).T.round(4)


def grafico(res: pd.DataFrame) -> None:
    d = ((res["real"] - res["pred_media"]) ** 2 - (res["real"] - res["pred_xgb"]) ** 2)
    acumulado = d.groupby(res["fecha_objetivo"]).mean().cumsum()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(acumulado.index, acumulado.values, linewidth=1.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(
        "Ganancia acumulada de XGBoost frente a la media historica\n"
        "(error cuadratico acumulado de la media menos el de XGBoost; por encima de 0 gana XGBoost)"
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "ganancia_acumulada_xgboost.png", dpi=150)
    plt.close(fig)


def main() -> None:
    rend = pd.read_csv(DATA / "rendimientos.csv", index_col=0, parse_dates=True)
    macro = pd.read_csv(DATA / "macro_mensual.csv", index_col=0, parse_dates=True)

    panel = construir_variables(rend, macro)
    panel.to_csv(DATA / "variables_modelo.csv")
    print(f"Panel: {len(panel)} filas, {panel['etf'].nunique()} ETFs, "
          f"{panel.index.min():%Y-%m} a {panel.index.max():%Y-%m}")
    print(f"Valores faltantes en variables: {int(panel.drop(columns='objetivo').isna().sum().sum())}")

    print("\nEntrenando con ventana expansiva (walk-forward)...")
    res = walk_forward(panel)
    res.to_csv(DATA / "predicciones.csv", index=False)
    print(f"Predicciones fuera de muestra: {res['fecha_objetivo'].nunique()} meses "
          f"({res['fecha_objetivo'].min():%Y-%m} a {res['fecha_objetivo'].max():%Y-%m})")

    tabla = metricas(res)
    tabla.to_csv(DATA / "metricas_prediccion.csv")
    print("\n=== Metricas fuera de muestra: XGBoost frente a la media historica ===")
    print(tabla.to_string())
    print("\nR2 fuera de muestra > 0: XGBoost mejora a la media historica.")
    print("DM_p < 0,05: la diferencia de error es estadisticamente significativa.")

    grafico(res)
    print("\nGrafico guardado en figures/.")


if __name__ == "__main__":
    main()
