"""Descarga y comprobacion de datos para el TFG.

Uso:
    pip install yfinance pandas
    python descargar_datos_etfs.py

Genera en la carpeta data/:
    precios_mensuales.csv   precios ajustados al cierre de cada mes
    rendimientos.csv        rendimientos mensuales simples
    macro_mensual.csv       variables macro y tipo libre de riesgo (FRED)
"""
import os
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

TICKERS = ["SPY", "EFA", "EEM", "IEF", "LQD", "VNQ", "GLD", "DBC"]
INICIO = "2006-01-01"
FIN = "2026-12-01"  # exclusivo: el ultimo mes completo es noviembre de 2026

# Series de FRED: tipo libre de riesgo, pendiente de la curva, VIX e IPC
FRED = {
    "TB3MS": "letras_3m",
    "T10Y2Y": "pendiente_10y_2y",
    "VIXCLS": "vix",
    "CPIAUCSL": "ipc",
}

# Alternativa si FRED no responde: indices de Yahoo Finance (sin inflacion)
YAHOO_MACRO = {"^IRX": "letras_3m", "^TNX": "bono_10y", "^VIX": "vix"}

DATA = Path("data")
DATA.mkdir(exist_ok=True)


def descargar_precios() -> pd.DataFrame:
    diarios = yf.download(
        TICKERS, start=INICIO, end=FIN, auto_adjust=True, progress=False
    )["Close"]
    diarios = diarios[TICKERS]
    mensuales = diarios.groupby(diarios.index.to_period("M")).last()
    mensuales.index = mensuales.index.to_timestamp("M")
    return mensuales


def _a_mensual(s: pd.Series) -> pd.Series:
    s = s[(s.index >= INICIO) & (s.index < FIN)]
    mensual = s.groupby(s.index.to_period("M")).mean()
    mensual.index = mensual.index.to_timestamp("M")
    return mensual


def descargar_fred(serie: str) -> pd.Series:
    """Descarga una serie de FRED. Usa la API si existe FRED_API_KEY."""
    clave = os.environ.get("FRED_API_KEY")
    if clave:
        url = "https://api.stlouisfed.org/fred/series/observations"
        params = {"series_id": serie, "api_key": clave, "file_type": "json"}
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        obs = resp.json()["observations"]
        s = pd.Series(
            {pd.Timestamp(o["date"]): pd.to_numeric(o["value"], errors="coerce") for o in obs}
        )
        return _a_mensual(s.astype(float))

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={serie}"
    ultimo_error = None
    for intento in range(3):
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            resp.raise_for_status()
            df = pd.read_csv(
                StringIO(resp.text), index_col=0, parse_dates=True, na_values="."
            )
            return _a_mensual(df.iloc[:, 0].astype(float))
        except requests.RequestException as e:
            ultimo_error = e
            time.sleep(2 * (intento + 1))
    raise ultimo_error


def descargar_macro_yahoo() -> pd.DataFrame:
    diarios = yf.download(
        list(YAHOO_MACRO), start=INICIO, end=FIN, auto_adjust=False, progress=False
    )["Close"]
    macro = pd.DataFrame({nombre: _a_mensual(diarios[tk].dropna()) for tk, nombre in YAHOO_MACRO.items()})
    macro["pendiente_10y_3m"] = macro["bono_10y"] - macro["letras_3m"]
    return macro


def descargar_macro() -> pd.DataFrame:
    try:
        macro = pd.DataFrame({nombre: descargar_fred(s) for s, nombre in FRED.items()})
        macro["inflacion_interanual"] = macro["ipc"].pct_change(12) * 100
        print("Variables macro descargadas de FRED.")
    except Exception as e:  # FRED bloquea o no responde en algunas redes
        print(f"AVISO: FRED no responde ({type(e).__name__}). Uso Yahoo Finance.")
        print("       Esta alternativa no incluye inflacion (IPC).")
        macro = descargar_macro_yahoo()
    return macro


def main() -> None:
    print("Descargando precios de Yahoo Finance...")
    precios = descargar_precios()
    precios.to_csv(DATA / "precios_mensuales.csv")

    rendimientos = precios.pct_change().dropna(how="all")
    rendimientos.to_csv(DATA / "rendimientos.csv")

    print("\n=== Comprobacion de los ETFs ===")
    resumen = pd.DataFrame(
        {
            "primer_dato": precios.apply(lambda c: c.first_valid_index()),
            "ultimo_dato": precios.apply(lambda c: c.last_valid_index()),
            "meses": precios.count(),
            "faltantes": precios.isna().sum(),
        }
    )
    resumen["primer_dato"] = resumen["primer_dato"].dt.strftime("%Y-%m")
    resumen["ultimo_dato"] = resumen["ultimo_dato"].dt.strftime("%Y-%m")
    print(resumen.to_string())

    print("\nDescargando variables macro...")
    macro = descargar_macro()
    macro.to_csv(DATA / "macro_mensual.csv")

    print("\n=== Comprobacion de las variables macro ===")
    print(macro.describe().loc[["count", "min", "max"]].round(2).to_string())

    print("\nListo. Archivos guardados en la carpeta data/.")
    print("Revisa que cada ETF tenga datos desde 2006-2007 y 0 faltantes.")


if __name__ == "__main__":
    main()
