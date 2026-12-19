"""Estadistica descriptiva de los ETFs (fase 2 del plan).

Uso (desde la raiz del repositorio):
    python src/estadistica_descriptiva.py

Lee data/rendimientos.csv y data/macro_mensual.csv y genera:
    data/resumen_descriptivo.csv   tabla con las medidas por ETF
    data/correlaciones.csv         matriz de correlaciones
    figures/crecimiento_acumulado.png
    figures/correlaciones.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("data")
FIGS = Path("figures")
FIGS.mkdir(exist_ok=True)

# El analisis empieza en febrero de 2007 (60 meses de entrenamiento -> 2012)
INICIO = "2007-02-01"


def cargar() -> tuple[pd.DataFrame, pd.DataFrame]:
    rend = pd.read_csv(DATA / "rendimientos.csv", index_col=0, parse_dates=True)
    macro = pd.read_csv(DATA / "macro_mensual.csv", index_col=0, parse_dates=True)
    return rend[rend.index >= INICIO], macro


def revisar_calidad(rend: pd.DataFrame) -> None:
    print("=== Revision de calidad ===")
    print(f"Periodo: {rend.index[0]:%Y-%m} a {rend.index[-1]:%Y-%m} ({len(rend)} meses)")
    print(f"Faltantes por ETF:\n{rend.isna().sum().to_string()}")
    ceros = rend.where(rend == 0).stack().dropna()
    if len(ceros):
        print("\nRendimientos exactamente iguales a 0 (posible dato repetido):")
        print(ceros.to_string())
    atipicos = rend.where(rend.abs() > 0.20).stack().dropna()
    print("\nRendimientos mensuales superiores al 20% en valor absoluto:")
    print(atipicos.round(3).to_string() if len(atipicos) else "ninguno")


def resumen(rend: pd.DataFrame, rf_mensual: pd.Series) -> pd.DataFrame:
    exceso = rend.sub(rf_mensual.reindex(rend.index).ffill(), axis=0)
    crecimiento = (1 + rend.fillna(0)).cumprod()
    caida = crecimiento / crecimiento.cummax() - 1
    tabla = pd.DataFrame(
        {
            "rent_anual_%": ((1 + rend.mean()) ** 12 - 1) * 100,
            "vol_anual_%": rend.std() * np.sqrt(12) * 100,
            "sharpe": exceso.mean() / rend.std() * np.sqrt(12),
            "drawdown_max_%": caida.min() * 100,
            "asimetria": rend.skew(),
            "curtosis_exceso": rend.kurt(),
            "peor_mes_%": rend.min() * 100,
            "mejor_mes_%": rend.max() * 100,
        }
    )
    return tabla.round(2)


def graficos(rend: pd.DataFrame, corr: pd.DataFrame) -> None:
    crecimiento = (1 + rend.fillna(0)).cumprod() * 100
    fig, ax = plt.subplots(figsize=(10, 5.5))
    crecimiento.plot(ax=ax, logy=True, linewidth=1.4)
    ax.set_title("Crecimiento acumulado de 100 invertidos (escala logaritmica)")
    ax.set_xlabel("")
    ax.set_ylabel("Valor de la inversion")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "crecimiento_acumulado.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns)
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "black")
    ax.set_title("Correlaciones de los rendimientos mensuales")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIGS / "correlaciones.png", dpi=150)
    plt.close(fig)


def main() -> None:
    rend, macro = cargar()
    revisar_calidad(rend)

    # Tipo libre de riesgo mensual a partir de las letras a 3 meses (% anual)
    rf = (1 + macro["letras_3m"] / 100) ** (1 / 12) - 1

    tabla = resumen(rend, rf)
    print("\n=== Resumen descriptivo (febrero 2007 - noviembre 2026) ===")
    print(tabla.to_string())
    tabla.to_csv(DATA / "resumen_descriptivo.csv")

    corr = rend.corr().round(2)
    print("\n=== Correlaciones ===")
    print(corr.to_string())
    corr.to_csv(DATA / "correlaciones.csv")

    graficos(rend, corr)
    print("\nGraficos guardados en figures/.")


if __name__ == "__main__":
    main()
