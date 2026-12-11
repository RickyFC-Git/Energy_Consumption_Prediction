"""Modelos treinados, aplicados em NumPy puro.

O protótipo não precisa de PyTorch nem de TensorFlow: os pesos dos modelos são exportados para
ficheiros .npz (ver tools/) e a inferência é feita aqui. Cada modelo vive numa pasta
modelos/<id>/ com config.json, pesos.npz e scalers.npz. Para acrescentar um modelo
(outro edifício, MLP, CNN...) basta exportar essa pasta; a aplicação descobre-a sozinha.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PASTA_MODELOS = Path(__file__).resolve().parent / "modelos"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lstm_forward(x: np.ndarray, aux: np.ndarray, p: dict) -> np.ndarray:
    """LSTM do PyTorch (batch_first, portas i,f,g,o) + cabeça densa.

    x: (N, T, F) sequência; aux: (N, k) calendário de t+1, concatenado à última saída da LSTM antes da cabeça
    (cabeca.0: Linear(unidades + k, 32) -> ReLU -> cabeca.2: Linear(32, 1)). Dropout só existe no treino.
    """
    seq = x.astype(np.float32)
    N, T, _ = seq.shape
    camadas = len([k for k in p if k.startswith("lstm.weight_ih_l")])
    for k in range(camadas):
        w_ih, w_hh = p[f"lstm.weight_ih_l{k}"], p[f"lstm.weight_hh_l{k}"]
        b = p[f"lstm.bias_ih_l{k}"] + p[f"lstm.bias_hh_l{k}"]
        H = w_hh.shape[1]
        h = np.zeros((N, H), np.float32)
        c = np.zeros((N, H), np.float32)
        saida = np.empty((N, T, H), np.float32)
        proj = seq @ w_ih.T + b  # (N, T, 4H), calculado de uma vez
        for t in range(T):
            z = proj[:, t, :] + h @ w_hh.T
            i, f, g, o = np.split(z, 4, axis=1)
            c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
            h = _sigmoid(o) * np.tanh(c)
            saida[:, t, :] = h
        seq = saida
    ultimo = np.concatenate([seq[:, -1, :], aux.astype(np.float32)], axis=1)
    a = np.maximum(ultimo @ p["cabeca.0.weight"].T + p["cabeca.0.bias"], 0.0)
    return a @ p["cabeca.2.weight"].T + p["cabeca.2.bias"]


def mlp_forward(x: np.ndarray, p: dict) -> np.ndarray:
    """MLP denso com ReLU nas camadas ocultas e saída linear. Pesos: W0,b0,W1,b1,... (Keras: kernel já (in,out))."""
    a = x.astype(np.float32)
    n = len([k for k in p if k.startswith("W")])
    for i in range(n):
        a = a @ p[f"W{i}"] + p[f"b{i}"]
        if i < n - 1:
            a = np.maximum(a, 0.0)
    return a


@dataclass
class Modelo:
    id: str
    nome: str
    edificio: str
    tipo: str            # "lstm" | "mlp"
    lookback: int
    pesos: dict
    scalers: dict
    pasta: Path
    meta: dict

    def _entradas(self, X_hist: np.ndarray, X_cal: np.ndarray):
        """Devolve (x, aux) como no treino (treino/src/nucleo.py): uma só média e desvio do consumo."""
        s = self.scalers
        lags = ((X_hist - float(s["y_mean"])) / float(s["y_scale"])).astype(np.float32)
        cal = X_cal.astype(np.float32)
        if self.tipo == "mlp":
            return np.hstack([lags, cal]), None          # [L consumos normalizados, sin e cos da hora de t+1]
        # lstm: cada passo leva [consumo, sin e cos da hora desse passo]; sin/cos da hora de t+1 vão para a cabeça
        L = lags.shape[1]
        hora_alvo = np.rint(np.arctan2(cal[:, 0], cal[:, 1]) * 24 / (2 * np.pi)).astype(int) % 24
        horas = (hora_alvo[:, None] - (L - np.arange(L))[None, :]) % 24          # H = 1
        ang = 2 * np.pi * horas / 24
        seq = np.stack([lags, np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
        return seq, cal

    def prever(self, X_hist: np.ndarray, X_cal: np.ndarray, lote: int = 4096) -> np.ndarray:
        """Previsão em kWh (já desnormalizada) para cada linha."""
        saidas = []
        for i in range(0, len(X_hist), lote):
            x, aux = self._entradas(X_hist[i:i + lote], X_cal[i:i + lote])
            y = lstm_forward(x, aux, self.pesos) if self.tipo == "lstm" else mlp_forward(x, self.pesos)
            saidas.append(y.ravel())
        y = np.concatenate(saidas).astype(np.float64)
        return y * float(self.scalers["y_scale"]) + float(self.scalers["y_mean"])


def carregar_modelo(pasta: Path) -> Modelo:
    cfg = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
    pesos = dict(np.load(pasta / cfg.get("pesos", "pesos.npz")))
    scalers = dict(np.load(pasta / cfg.get("scalers", "scalers.npz")))
    return Modelo(id=pasta.name, nome=cfg["nome"], edificio=cfg["edificio"], tipo=cfg["tipo"],
                  lookback=int(cfg["lookback"]), pesos=pesos, scalers=scalers, pasta=pasta, meta=cfg)


def descobrir_modelos(pasta: Path = PASTA_MODELOS) -> dict:
    """Todos os modelos exportados: {id: Modelo}."""
    out = {}
    for cfg in sorted(pasta.glob("*/config.json")):
        m = carregar_modelo(cfg.parent)
        out[m.id] = m
    return out
