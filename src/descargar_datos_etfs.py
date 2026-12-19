"""Descarga y comprobacion de datos para el TFG.

Uso:
    pip install yfinance pandas
    python descargar_datos_etfs.py

Genera en la carpeta data/:
    precios_mensuales.csv   precios ajustados al cierre de cada mes
    rendimientos.csv        rendimientos mensuales simples
    macro_mensual.csv       variables macro y tipo libre de riesgo (FRED)
"""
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


def descargar_fred(serie: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={serie}"
    # FRED rechaza la cabecera por defecto de pandas (403): se envia un User-Agent
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text), index_col=0, parse_dates=True, na_values=".")
    s = df.iloc[:, 0].astype(float)
    s = s[(s.index >= INICIO) & (s.index < FIN)]
    mensual = s.groupby(s.index.to_period("M")).mean()
    mensual.index = mensual.index.to_timestamp("M")
    return mensual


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

    print("\nDescargando variables macro de FRED...")
    macro = pd.DataFrame(
        {nombre: descargar_fred(serie) for serie, nombre in FRED.items()}
    )
    macro["inflacion_interanual"] = macro["ipc"].pct_change(12) * 100
    macro.to_csv(DATA / "macro_mensual.csv")

    print("\n=== Comprobacion de las variables macro ===")
    print(macro.describe().loc[["count", "min", "max"]].round(2).to_string())

    print("\nListo. Archivos guardados en la carpeta data/.")
    print("Revisa que cada ETF tenga datos desde 2006-2007 y 0 faltantes.")


if __name__ == "__main__":
    main()
