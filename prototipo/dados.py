"""Dados e construção das amostras (secção 4.3 do relatório).

Contém exatamente a lógica do notebook 4.3: janela de L horas de consumo + calendário
da hora a prever (hora em seno/coseno), alvo = consumo na hora t+H, sem informação futura.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
CSV_DADOS = RAIZ / "dados" / "electrical_demand.csv"
CSV_SPLITS = RAIZ / "dados" / "data_splits.csv"

USAR_DIA_SEMANA = False  # desativado: o ciclo semanal de 2020 está desalinhado com o calendário (ver 4.3)


def carregar_serie(edificio: str, caminho: Path = CSV_DADOS) -> pd.Series:
    df = pd.read_csv(caminho, parse_dates=["data_hora"])
    g = df[df["edificio"] == edificio].set_index("data_hora").sort_index()
    if g.empty:
        raise ValueError(f"Edifício '{edificio}' não existe no ficheiro de dados.")
    serie = g["consumo"].astype("float64")
    assert serie.index.is_monotonic_increasing and serie.index.is_unique
    return serie


def edificios_disponiveis(caminho: Path = CSV_DADOS) -> list:
    return sorted(pd.read_csv(caminho, usecols=["edificio"])["edificio"].unique())


def caracteristicas_calendario(ts) -> np.ndarray:
    hora = np.asarray(ts.hour)
    cols = [np.sin(2 * np.pi * hora / 24), np.cos(2 * np.pi * hora / 24)]
    if USAR_DIA_SEMANA:
        dia = np.asarray(ts.day_of_week)
        cols += [np.sin(2 * np.pi * dia / 7), np.cos(2 * np.pi * dia / 7), (dia >= 5).astype("float64")]
    return np.column_stack(cols)


def construir_amostras(serie: pd.Series, L: int = 168, H: int = 1) -> dict:
    y = serie.to_numpy(dtype="float64")
    ts = serie.index
    n, m = len(y), L + H - 1
    n_amostras = n - L - H + 1
    assert n_amostras > 0, "série demasiado curta para esta janela"
    idx_alvo = np.arange(L + H - 1, n)
    X_hist = y[np.arange(n_amostras)[:, None] + np.arange(L)[None, :]]
    passo = np.diff(ts.values) == np.timedelta64(1, "h")
    falhas = np.concatenate([[0], np.cumsum(~passo)])
    sem_salto = (falhas[m: m + n_amostras] - falhas[:n_amostras]) == 0
    return {
        "X_hist": X_hist[sem_salto].copy(),
        "X_cal": caracteristicas_calendario(ts[idx_alvo][sem_salto]),
        "y": y[idx_alvo][sem_salto],
        "t_alvo": ts[idx_alvo][sem_salto],
        "descartadas": int((~sem_salto).sum()),
    }


def janela_ate(serie: pd.Series, t: pd.Timestamp, L: int = 168):
    """Entradas para prever a hora t+1 usando só valores até t (sem precisar do consumo em t+1).

    Devolve (X_hist (1, L), X_cal (1, k), t_prev) ou levanta ValueError se faltar histórico contínuo.
    """
    t = pd.Timestamp(t)
    if t not in serie.index:
        raise ValueError(f"Instante {t} não existe na série.")
    pos = serie.index.get_loc(t)
    if pos + 1 < L:
        raise ValueError("Histórico insuficiente para a janela.")
    janela = serie.iloc[pos - L + 1: pos + 1]
    if not (np.diff(janela.index.values) == np.timedelta64(1, "h")).all():
        raise ValueError("A janela atravessa um salto temporal.")
    t_prev = t + pd.Timedelta(hours=1)
    return janela.to_numpy()[None, :], caracteristicas_calendario(pd.DatetimeIndex([t_prev])), t_prev


def carregar_splits(caminho: Path = CSV_SPLITS) -> pd.DataFrame:
    s = pd.read_csv(caminho, parse_dates=["Start", "End"])
    return s


def mascara_split(t_alvo, splits: pd.DataFrame, nome: str) -> np.ndarray:
    r = splits.loc[splits["Split"] == nome].iloc[0]
    t = pd.DatetimeIndex(t_alvo)
    return np.asarray((t >= r["Start"]) & (t <= r["End"]))
