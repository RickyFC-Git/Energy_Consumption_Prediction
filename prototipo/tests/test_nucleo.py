"""Testes do núcleo. Correr a partir de prototipo/:  python -m pytest tests -q   (ou python tests/test_nucleo.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dados, modelos, avaliacao  # noqa: E402


def test_reproduz_previsoes_lstm_do_notebook():
    """O LSTM em NumPy tem de reproduzir as previsões de teste guardadas pelo treino (PyTorch, semente guardada)."""
    m = modelos.descobrir_modelos()["abr_lstm_168h"]
    am = dados.construir_amostras(dados.carregar_serie("ABR"), 168, 1)
    te = dados.mascara_split(am["t_alvo"], dados.carregar_splits(), "Test")
    pred = m.prever(am["X_hist"][te], am["X_cal"][te])
    ref = pd.read_csv(Path(__file__).parent / "lstm_abr_168h_previsoes_teste.csv", parse_dates=["data_hora"])
    assert (ref["data_hora"].values == am["t_alvo"][te].values).all()
    assert np.abs(pred - ref["LSTM"].values).max() < 1e-3
    assert abs(np.abs(pred - am["y"][te]).mean() - 3.3116) < 1e-3          # MAE do teste (semente 42)


def test_splits_tem_o_tamanho_esperado():
    am = dados.construir_amostras(dados.carregar_serie("ABR"), 168, 1)
    sp = dados.carregar_splits()
    for nome, n in [("Train", 12028), ("Validation", 2578), ("Test", 2578)]:
        assert dados.mascara_split(am["t_alvo"], sp, nome).sum() == n


def test_sem_fuga_de_informacao():
    """Corromper o futuro não pode alterar as entradas de instantes anteriores."""
    serie = dados.carregar_serie("ABR")
    base = dados.construir_amostras(serie, 168, 1)
    j0 = 9000
    alt = serie.copy(); alt.iloc[j0:] += 1000.0
    novo = dados.construir_amostras(alt, 168, 1)
    passado = (base["t_alvo"] - pd.Timedelta(hours=1)) < serie.index[j0]
    assert np.array_equal(base["X_hist"][passado], novo["X_hist"][passado])


def test_proxima_hora_igual_ao_lote():
    """Prever um só instante (sem conhecer t+1) dá o mesmo que a previsão em lote."""
    m = modelos.descobrir_modelos()["abr_lstm_168h"]
    serie = dados.carregar_serie("ABR")
    am = dados.construir_amostras(serie, 168, 1)
    i = 15000
    lote = m.prever(am["X_hist"][i:i + 1], am["X_cal"][i:i + 1])[0]
    t = am["t_alvo"][i] - pd.Timedelta(hours=1)
    xh, xc, t_prev = dados.janela_ate(serie, t, 168)
    assert t_prev == am["t_alvo"][i]
    assert abs(m.prever(xh, xc)[0] - lote) < 1e-6


def test_episodios_de_erro():
    t = pd.date_range("2020-10-01", periods=10, freq="h")
    df = avaliacao.tabela_erros(t, np.ones(10) * 50, np.array([50, 40, 38, 50, 50, 50, 50, 70, 50, 50.0]))
    ep = avaliacao.episodios_erro(df, limiar=8)
    assert len(ep) == 2
    assert ep.iloc[0]["Erro máx. (kWh)"] == 20.0 and ep.iloc[0]["Tipo dominante"] == "Sobrestimação"
    assert ep.iloc[1]["Erro máx. (kWh)"] == -12.0 and ep.iloc[1]["Duração (h)"] == 2


def test_mlp_reproduz_previsoes_do_treino():
    m = modelos.descobrir_modelos()["abr_mlp_168h"]
    am = dados.construir_amostras(dados.carregar_serie("ABR"), 168, 1)
    te = dados.mascara_split(am["t_alvo"], dados.carregar_splits(), "Test")
    ref = pd.read_csv(Path(__file__).parent / "mlp_abr_168h_previsoes_teste.csv", parse_dates=["data_hora"])
    pred = m.prever(am["X_hist"][te], am["X_cal"][te])
    assert (ref["data_hora"].values == am["t_alvo"][te].values).all()
    assert np.abs(pred - ref["MLP"].values).max() < 1e-3
    assert abs(np.abs(pred - am["y"][te]).mean() - 2.9383) < 1e-3          # MAE do teste (semente 42)


def test_mlp_forward_numpy():
    rng = np.random.default_rng(0)
    p = {"W0": rng.normal(size=(5, 4)).astype("f"), "b0": rng.normal(size=4).astype("f"),
         "W1": rng.normal(size=(4, 1)).astype("f"), "b1": rng.normal(size=1).astype("f")}
    x = rng.normal(size=(3, 5)).astype("f")
    esperado = np.maximum(x @ p["W0"] + p["b0"], 0) @ p["W1"] + p["b1"]
    assert np.allclose(modelos.mlp_forward(x, p), esperado)


if __name__ == "__main__":
    for nome, f in list(globals().items()):
        if nome.startswith("test_"):
            try:
                f(); print("OK", nome)
            except BaseException as e:
                print("SALTADO" if type(e).__name__ == "Skipped" else "FALHOU", nome, e)
