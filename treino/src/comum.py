"""Funções partilhadas pelos scripts de treino (MLP e LSTM).

Leitura dos dados preparados (secção 4.2), construção das amostras (secção 4.3),
divisão cronológica 70/15/15, referências (baselines), métricas e análise de erros.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")                      # gera os gráficos em ficheiro, sem janela
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

USAR_DIA_SEMANA = False                    # dia da semana desativado
CALENDARIO = ["hora_sin", "hora_cos"] + (
    ["dia_sem_sin", "dia_sem_cos", "fim_de_semana"] if USAR_DIA_SEMANA else []
)
PERSISTENCIA = "Persistência (hora anterior)"
NOMES_BASELINES = {
    PERSISTENCIA: 1,                       # y_t
    "Mesma hora do dia anterior": 24,      # y_{t-23}
    "Mesma hora da semana anterior": 168,  # y_{t-167}
}


# ----------------------------------------------------------------------------- caminhos
def raiz_repositorio(inicio=None):
    """Sobe nas pastas até encontrar a raiz do repositório (a que contém 'dataset')."""
    p = Path(inicio or Path(__file__).resolve().parent)
    while not (p / "dataset").exists():
        if p.parent == p:
            raise FileNotFoundError("Não encontrei a pasta 'dataset'. Corre o script dentro do repositório.")
        p = p.parent
    return p


def pasta_resultados():
    """Pasta treino/resultados/, onde ficam todos os resultados do treino."""
    return Path(__file__).resolve().parents[1] / "resultados"


def caminho_dados(dados=None):
    """CSV preparado na secção 4.2 (por omissão dataset/final/electrical_demand.csv)."""
    if dados:
        return Path(dados)
    return raiz_repositorio() / "dataset" / "final" / "electrical_demand.csv"


# ----------------------------------------------------------------------------- dados
def carregar_serie(edificio, dados=None):
    """Lê o CSV preparado e devolve (série de consumo, tabela completa do edifício)."""
    caminho = caminho_dados(dados)
    df = pd.read_csv(caminho, parse_dates=["data_hora"])
    g = df.loc[df["edificio"] == edificio].set_index("data_hora").sort_index()
    if g.empty:
        raise ValueError(f"Não há dados para o edifício '{edificio}' em {caminho}.")
    serie = g["consumo"].astype("float64")
    assert serie.index.is_monotonic_increasing, "série fora de ordem"
    assert serie.index.is_unique, "série com datas repetidas"
    return serie, g


def caracteristicas_calendario(ts):
    """Variáveis de calendário dos carimbos temporais da hora a prever."""
    hora = np.asarray(ts.hour)
    cols = [np.sin(2 * np.pi * hora / 24), np.cos(2 * np.pi * hora / 24)]
    if USAR_DIA_SEMANA:
        dia = np.asarray(ts.day_of_week)
        cols += [np.sin(2 * np.pi * dia / 7), np.cos(2 * np.pi * dia / 7), (dia >= 5).astype("float64")]
    return np.column_stack(cols)


def construir_amostras(serie, L=168, H=1):
    """Transforma a série horária em amostras (histórico, calendário) -> alvo.

    Amostra i:  X_hist = y[i : i+L]   (só valores até ao instante t = i+L-1)
                X_cal  = calendário da hora do alvo, y[i+L+H-1]
                y      = y[i+L+H-1]
    Amostras cuja janela, ou o alvo, atravessam um salto temporal != 1 h são descartadas.
    """
    y = serie.to_numpy(dtype="float64")
    ts = serie.index
    n, m = len(y), L + H - 1
    n_amostras = n - L - H + 1
    assert n_amostras > 0, "série demasiado curta para esta janela"

    idx_alvo = np.arange(L + H - 1, n)
    X_hist = y[np.arange(n_amostras)[:, None] + np.arange(L)[None, :]]
    alvo = y[idx_alvo]

    passo = np.diff(ts.values) == np.timedelta64(1, "h")
    falhas = np.concatenate([[0], np.cumsum(~passo)])
    sem_salto = (falhas[m: m + n_amostras] - falhas[:n_amostras]) == 0

    return {
        "X_hist": X_hist[sem_salto].copy(),
        "X_cal": caracteristicas_calendario(ts[idx_alvo][sem_salto]),
        "y": alvo[sem_salto],
        "t_alvo": ts[idx_alvo][sem_salto],
        "descartadas": int((~sem_salto).sum()),
    }


# ----------------------------------------------------------------------------- verificações
def verificar_alinhamento(am, g, L, H):
    """A última posição da janela tem de ser consumo_hora_anterior e a posição L-24 consumo_dia_anterior (4.2)."""
    if H != 1 or L < 24:
        return
    if not {"consumo_hora_anterior", "consumo_dia_anterior"}.issubset(g.columns):
        print("Aviso: o CSV não tem as colunas de 4.2; verificação de alinhamento ignorada.")
        return
    ref = g.loc[am["t_alvo"], ["consumo_hora_anterior", "consumo_dia_anterior"]].to_numpy()
    assert np.allclose(am["X_hist"][:, L - 1], ref[:, 0]), "lag de 1 h não coincide com 4.2"
    assert np.allclose(am["X_hist"][:, L - 24], ref[:, 1]), "lag de 24 h não coincide com 4.2"
    print("OK: janela coerente com consumo_hora_anterior e consumo_dia_anterior de 4.2")


def teste_sem_fuga(serie, L, H, n_testes=10, semente=0):
    """Corrompe o futuro e confirma que as entradas das amostras anteriores não mudam."""
    rng = np.random.default_rng(semente)
    base = construir_amostras(serie, L, H)
    n = len(serie)
    for _ in range(n_testes):
        j0 = int(rng.integers(int(0.2 * n), int(0.9 * n)))
        t0 = serie.index[j0]
        alterada = serie.copy()
        alterada.iloc[j0:] = alterada.iloc[j0:] + 1000.0
        novo = construir_amostras(alterada, L, H)

        assert (novo["t_alvo"] == base["t_alvo"]).all()
        passado = (base["t_alvo"] - pd.Timedelta(hours=H)) < t0
        assert np.array_equal(base["X_hist"][passado], novo["X_hist"][passado]), f"fuga no histórico (j0={t0})"
        assert np.array_equal(base["X_cal"], novo["X_cal"]), "o calendário não pode depender do consumo"
        k = np.flatnonzero(base["t_alvo"] == t0)
        if len(k):
            assert base["y"][k[0]] != novo["y"][k[0]]
            assert np.array_equal(base["X_hist"][k[0]], novo["X_hist"][k[0]])
    print(f"OK: {n_testes} testes, nenhuma entrada depende de valores posteriores ao instante da previsão")


def preparar(edificio, L=168, H=1, dados=None, verificar=True):
    """Carrega os dados, constrói as amostras e corre as verificações da secção 4.3."""
    serie, g = carregar_serie(edificio, dados)
    am = construir_amostras(serie, L, H)
    print(f"{edificio}: {len(serie)} registos | amostras: {len(am['y'])} "
          f"(descartadas por salto temporal: {am['descartadas']})")
    if verificar:
        verificar_alinhamento(am, g, L, H)
        teste_sem_fuga(serie, L, H)
    return am


# ----------------------------------------------------------------------------- divisão
def dividir(n, treino=0.70, validacao=0.15):
    """Índices de corte da divisão cronológica (por ordem do carimbo do alvo)."""
    fim_treino = int(n * treino)
    fim_val = int(n * (treino + validacao))
    return slice(0, fim_treino), slice(fim_treino, fim_val), slice(fim_val, n)


def resumo_divisao(t_alvo, cortes):
    linhas = []
    for nome, s in zip(["Train", "Validation", "Test"], cortes):
        t = t_alvo[s]
        linhas.append({"Split": nome, "Rows": len(t), "Start": t.min(), "End": t.max()})
    tr, va, te = (t_alvo[s] for s in cortes)
    assert tr.max() < va.min() and va.max() < te.min(), "a divisão não é cronológica"
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------------- métricas
def metricas(y_true, y_pred, nome):
    return {
        "Model": nome,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def previsoes_baselines(X_hist):
    """Previsões das três referências a partir da janela (ordenada do mais antigo para o mais recente)."""
    return {nome: X_hist[:, -lag] for nome, lag in NOMES_BASELINES.items() if lag <= X_hist.shape[1]}


def tabela_metricas(y_true, previsoes):
    """MAE, RMSE e R2 de cada previsão e o ganho em relação à persistência (skill = 1 - MAE / MAE_persistência).

    O R2 depende da variância de cada conjunto, por isso não deve ser comparado entre validação e teste; o skill
    compara cada modelo com a referência mais simples no mesmo período.
    """
    t = pd.DataFrame([metricas(y_true, p, nome) for nome, p in previsoes.items()])
    if PERSISTENCIA in previsoes:
        mae_p = mean_absolute_error(y_true, previsoes[PERSISTENCIA])
        rmse_p = float(np.sqrt(mean_squared_error(y_true, previsoes[PERSISTENCIA])))
        t["Skill_MAE"] = 1 - t["MAE"] / mae_p
        t["Skill_RMSE"] = 1 - t["RMSE"] / rmse_p
    return t


# ----------------------------------------------------------------------------- análise de erros
def analise_erros(t_alvo, y_true, y_pred, limiar_pico, X_hist=None):
    """Erro com sinal (positivo = sobrestimação), picos e erro por hora do dia."""
    erro = y_pred - y_true
    pico = y_true >= limiar_pico
    sobre, sub = erro > 0, erro < 0
    resumo = {
        "bias": float(erro.mean()),
        "mediana_erro": float(np.median(erro)),
        "horas_sobrestimacao": int(sobre.sum()),
        "pct_sobrestimacao": float(100 * sobre.mean()),
        "horas_subestimacao": int(sub.sum()),
        "pct_subestimacao": float(100 * sub.mean()),
        "limiar_pico": float(limiar_pico),
        "horas_pico_teste": int(pico.sum()),
        "mae_picos": float(mean_absolute_error(y_true[pico], y_pred[pico])) if pico.any() else None,
        "rmse_picos": float(np.sqrt(mean_squared_error(y_true[pico], y_pred[pico]))) if pico.any() else None,
        "bias_picos": float(erro[pico].mean()) if pico.any() else None,
        "pct_picos_subestimados": float(100 * (erro[pico] < 0).mean()) if pico.any() else None,
        "mae_fora_picos": float(mean_absolute_error(y_true[~pico], y_pred[~pico])),
    }
    t = pd.DatetimeIndex(t_alvo)
    detalhe = pd.DataFrame({
        "data_hora": t,
        "dia_semana": t.day_name(),
        "hora": t.hour,
        "actual": y_true,
        "previsto": y_pred,
        "error": erro,
        "absolute_error": np.abs(erro),
    })
    if X_hist is not None:
        for nome, lag in NOMES_BASELINES.items():
            detalhe[f"lag_{lag}"] = X_hist[:, -lag]
    por_hora = detalhe.groupby("hora").agg(
        MAE=("absolute_error", "mean"), Bias=("error", "mean"), Consumo_Medio=("actual", "mean"))
    return resumo, detalhe, por_hora


def grafico_erros(pasta, nome_modelo, t, y_true, y_pred, por_hora, limiar_pico, ficheiro):
    """Observado vs. previsto, distribuição dos erros, erro por hora e semana do pico máximo."""
    erro = y_pred - y_true
    t = pd.DatetimeIndex(t)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    ax = axes[0, 0]
    ax.scatter(y_true, y_pred, alpha=0.35, s=14)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, "r--", lw=1.5, label="Ideal (y = x)")
    ax.axvline(limiar_pico, color="orange", ls=":", label=f"Limiar de pico ({limiar_pico:.1f})")
    ax.set(title="Consumo observado vs. previsto (teste)", xlabel="Observado (kWh)", ylabel=f"Previsto - {nome_modelo} (kWh)")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.hist(erro, bins=50, color="steelblue", edgecolor="black", alpha=0.8)
    ax.axvline(0, color="red", ls="--", lw=1.5, label="Erro = 0")
    ax.axvline(erro.mean(), color="darkorange", lw=1.5, label=f"Bias = {erro.mean():+.2f}")
    ax.set(title="Distribuição dos erros (previsto - observado)", xlabel="Erro (kWh)", ylabel="Horas")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.bar(por_hora.index - 0.18, por_hora["MAE"], width=0.36, label="MAE")
    ax.bar(por_hora.index + 0.18, por_hora["Bias"], width=0.36, label="Bias")
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Erro médio por hora do dia", xlabel="Hora do dia", ylabel="kWh")
    ax.set_xticks(range(0, 24, 2)); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    i = int(np.argmax(y_true))
    a, b = max(0, i - 72), min(len(y_true), i + 96)
    ax.plot(t[a:b], y_true[a:b], label="Observado", lw=1.6)
    ax.plot(t[a:b], y_pred[a:b], label="Previsto", lw=1.4, alpha=0.9)
    ax.axhline(limiar_pico, color="orange", ls=":", label="Limiar de pico")
    ax.set(title="Semana do pico máximo (teste)", xlabel="Data/hora", ylabel="kWh")
    ax.legend(); ax.grid(alpha=0.3)
    ax.tick_params(axis="x", labelrotation=30)

    fig.tight_layout()
    fig.savefig(Path(pasta) / ficheiro, dpi=150)
    plt.close(fig)


def grafico_curvas(pasta, treino, validacao, titulo, ficheiro):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(1, len(treino) + 1), treino, label="Treino")
    ax.plot(range(1, len(validacao) + 1), validacao, label="Validação")
    ax.set(xlabel="Época", ylabel="MSE (escala normalizada)", title=titulo)
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(pasta) / ficheiro, dpi=150)
    plt.close(fig)


def grafico_observado_previsto(pasta, t, y_true, previsoes, horas, titulo, ficheiro):
    """Primeiras 'horas' do teste: observado, modelo e persistência."""
    t = pd.DatetimeIndex(t)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t[:horas], y_true[:horas], label="Observado", lw=1.6, color="black")
    for nome, p in previsoes.items():
        ax.plot(t[:horas], p[:horas], label=nome, lw=1.2, alpha=0.85)
    ax.set(title=titulo, ylabel="Consumo (kWh)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(Path(pasta) / ficheiro, dpi=150)
    plt.close(fig)


def guardar_json(caminho, dados):
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, indent=2, ensure_ascii=False, default=str)


def mostrar(titulo, df):
    print(f"\n=== {titulo} ===")
    num = df.select_dtypes("number").columns
    print(df.assign(**{c: df[c].round(4) for c in num}).to_string(index=False))
