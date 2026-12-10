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


def lstm_forward(x: np.ndarray, p: dict, camadas: int = 2) -> np.ndarray:
    """LSTM do PyTorch (batch_first, ordem das portas i,f,g,o) + cabeça densa 64->32->1. x: (N, T, F)."""
    seq = x.astype(np.float32)
    N, T, _ = seq.shape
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
    ultimo = seq[:, -1, :]
    a = np.maximum(ultimo @ p["head.0.weight"].T + p["head.0.bias"], 0.0)
    return a @ p["head.2.weight"].T + p["head.2.bias"]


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

    def _entradas(self, X_hist: np.ndarray, X_cal: np.ndarray) -> np.ndarray:
        s = self.scalers
        if self.tipo == "lstm":
            # sequência (N, L, 1 + k): consumo normalizado (por coluna) + calendário repetido em todos os passos
            lags = (X_hist - s["lag_mean"]) / s["lag_scale"]
            cal = np.repeat(X_cal[:, None, :], lags.shape[1], axis=1)
            return np.concatenate([lags[..., None], cal], axis=-1)
        # mlp: vetor [lags, calendário] normalizado com o scaler de entrada
        x = np.hstack([X_hist, X_cal])
        return (x - s["in_mean"]) / s["in_scale"]

    def prever(self, X_hist: np.ndarray, X_cal: np.ndarray, lote: int = 4096) -> np.ndarray:
        """Previsão em kWh (já desnormalizada) para cada linha."""
        saidas = []
        for i in range(0, len(X_hist), lote):
            x = self._entradas(X_hist[i:i + lote], X_cal[i:i + lote])
            y = lstm_forward(x, self.pesos) if self.tipo == "lstm" else mlp_forward(x, self.pesos)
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
