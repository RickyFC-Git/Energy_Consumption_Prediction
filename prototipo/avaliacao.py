"""Métricas e análise de erros (secção 4.6 do relatório)."""
import numpy as np
import pandas as pd

BASELINES = {
    "Persistência (hora anterior)": -1,
    "Mesma hora do dia anterior": -24,
    "Mesma hora da semana anterior": -168,
}


def mae(y, p): return float(np.mean(np.abs(y - p)))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def r2(y, p): return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))


def previsoes_baseline(X_hist: np.ndarray) -> dict:
    """Baselines para H=1: usam só valores até t (últimas colunas da janela)."""
    return {nome: X_hist[:, idx] for nome, idx in BASELINES.items()}


def tabela_metricas(y: np.ndarray, previsoes: dict, limiar_pico: float | None = None) -> pd.DataFrame:
    linhas = []
    for nome, p in previsoes.items():
        l = {"Modelo": nome, "MAE (kWh)": mae(y, p), "RMSE (kWh)": rmse(y, p), "R²": r2(y, p),
             "Viés (kWh)": float(np.mean(p - y))}
        if limiar_pico is not None:
            pk = y >= limiar_pico
            l["MAE em picos (kWh)"] = mae(y[pk], p[pk]) if pk.any() else np.nan
            l["Picos subestimados (%)"] = float(100 * np.mean(p[pk] < y[pk])) if pk.any() else np.nan
        linhas.append(l)
    return pd.DataFrame(linhas)


def tabela_erros(t, y, p) -> pd.DataFrame:
    df = pd.DataFrame({"data_hora": pd.DatetimeIndex(t), "observado": y, "previsto": p})
    df["erro"] = df["previsto"] - df["observado"]          # >0 sobrestimação, <0 subestimação
    df["erro_abs"] = df["erro"].abs()
    df["tipo"] = np.where(df["erro"] > 0, "Sobrestimação", "Subestimação")
    return df


def episodios_erro(df: pd.DataFrame, limiar: float, folga_h: int = 2) -> pd.DataFrame:
    """Agrupa horas com |erro| >= limiar em episódios (horas separadas por <= folga_h juntam-se)."""
    alto = df[df["erro_abs"] >= limiar]
    if alto.empty:
        return pd.DataFrame(columns=["Início", "Fim", "Duração (h)", "Erro máx. (kWh)", "Erro médio (kWh)",
                                     "Tipo dominante", "Observado máx. (kWh)"])
    t = alto["data_hora"]
    grupo = (t.diff() > pd.Timedelta(hours=folga_h)).cumsum()
    linhas = []
    for _, g in alto.groupby(grupo.values):
        linhas.append({
            "Início": g["data_hora"].min(), "Fim": g["data_hora"].max(),
            "Duração (h)": int((g["data_hora"].max() - g["data_hora"].min()) / pd.Timedelta(hours=1)) + 1,
            "Erro máx. (kWh)": float(g.loc[g["erro_abs"].idxmax(), "erro"]),
            "Erro médio (kWh)": float(g["erro"].mean()),
            "Tipo dominante": "Subestimação" if (g["erro"] < 0).mean() >= 0.5 else "Sobrestimação",
            "Observado máx. (kWh)": float(g["observado"].max()),
        })
    return pd.DataFrame(linhas).sort_values("Erro máx. (kWh)", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def erro_por_hora(df: pd.DataFrame) -> pd.DataFrame:
    g = df.assign(hora=df["data_hora"].dt.hour).groupby("hora")
    return pd.DataFrame({"MAE": g["erro_abs"].mean(), "Viés": g["erro"].mean()}).reset_index()
