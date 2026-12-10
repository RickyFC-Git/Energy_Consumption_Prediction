"""Núcleo comum do treino: entradas, arquiteturas (MLP e LSTM) e ciclo de treino em PyTorch.

Os dois modelos usam exatamente o mesmo procedimento (otimizador Adam, perda MSE, lotes de 64 baralhados dentro
do treino, paragem antecipada na validação, sementes), para que a comparação dependa só da arquitetura.

Entradas (a partir das amostras da secção 4.3: janela de L horas de consumo até t e hora do alvo t+1):
  - MLP:  vetor [consumo normalizado das L horas, sin(hora de t+1), cos(hora de t+1)]          -> (N, L + 2)
  - LSTM: sequência de L passos; em cada passo [consumo normalizado, sin(hora desse passo), cos(hora desse passo)]
          -> (N, L, 3); a hora de t+1 (sin, cos) entra uma vez, junto da cabeça densa -> (N, 2)

Normalização: um único par (média, desvio padrão) do consumo, ajustado só nos dados de ajuste (treino, ou
treino + validação no modelo final), aplicado às janelas e ao alvo. O seno e o cosseno já estão em [-1, 1].
"""
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

TAMANHO_LOTE = 64

# Grelhas de procura: a mesma estrutura para os dois modelos (configuração original, taxa de aprendizagem menor,
# maior capacidade com mais regularização, modelo mais pequeno). A primeira é a usada por omissão.
GRELHAS = {
    "mlp": {
        "A (64-32, lr 1e-3)": {"camadas": [64, 32], "dropout": 0.0, "lr": 1e-3, "weight_decay": 0.0},
        "B (64-32, lr 1e-4)": {"camadas": [64, 32], "dropout": 0.0, "lr": 1e-4, "weight_decay": 0.0},
        "C (128-64, dropout 0.2)": {"camadas": [128, 64], "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4},
        "D (32, lr 1e-3)": {"camadas": [32], "dropout": 0.0, "lr": 1e-3, "weight_decay": 0.0},
    },
    "lstm": {
        "A (2x64, lr 1e-3)": {"camadas": 2, "unidades": 64, "dropout": 0.2, "lr": 1e-3, "weight_decay": 0.0},
        "B (2x64, lr 1e-4)": {"camadas": 2, "unidades": 64, "dropout": 0.2, "lr": 1e-4, "weight_decay": 0.0},
        "C (2x64, dropout 0.3)": {"camadas": 2, "unidades": 64, "dropout": 0.3, "lr": 1e-4, "weight_decay": 1e-4},
        "D (1x32, lr 1e-3)": {"camadas": 1, "unidades": 32, "dropout": 0.0, "lr": 1e-3, "weight_decay": 0.0},
    },
}
NOMES = {"mlp": "MLP", "lstm": "LSTM"}


# ----------------------------------------------------------------------------- entradas
class Escala:
    """Normalização do consumo com uma só média e um só desvio padrão."""

    def __init__(self, valores):
        self.media = float(np.mean(valores))
        self.dp = float(np.std(valores)) or 1.0

    def aplicar(self, x):
        return ((np.asarray(x) - self.media) / self.dp).astype(np.float32)

    def inverter(self, z):
        return np.asarray(z, dtype=np.float64) * self.dp + self.media

    def como_dict(self):
        return {"media": self.media, "desvio_padrao": self.dp}


def horas_da_janela(t_alvo, L, H=1):
    """Hora do dia de cada passo da janela: o passo j corresponde ao instante t_alvo - (L + H - 1 - j) horas."""
    hora_alvo = np.asarray(t_alvo.hour)
    atraso = (L + H - 1) - np.arange(L)
    return (hora_alvo[:, None] - atraso[None, :]) % 24


def entradas(tipo, am, idx, escala, L, H=1):
    """Devolve (X, X_aux) para as amostras idx. X_aux é a hora de t+1 (só usada pela LSTM)."""
    lags = escala.aplicar(am["X_hist"][idx])
    cal = am["X_cal"][idx].astype(np.float32)
    if tipo == "mlp":
        return np.hstack([lags, cal]).astype(np.float32), np.zeros((len(lags), 0), np.float32)
    horas = horas_da_janela(am["t_alvo"][idx], L, H)
    ang = 2 * np.pi * horas / 24
    seq = np.stack([lags, np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
    return seq, cal


# ----------------------------------------------------------------------------- arquiteturas
class MLP(nn.Module):
    def __init__(self, n_entradas, camadas, dropout):
        super().__init__()
        blocos, n = [], n_entradas
        for u in camadas:
            blocos += [nn.Linear(n, u), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            n = u
        blocos.append(nn.Linear(n, 1))
        self.rede = nn.Sequential(*blocos)

    def forward(self, x, aux):
        return self.rede(x)


class LSTM(nn.Module):
    def __init__(self, n_caracteristicas, n_aux, camadas, unidades, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_caracteristicas, unidades, num_layers=camadas, batch_first=True,
                            dropout=dropout if camadas > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.cabeca = nn.Sequential(nn.Linear(unidades + n_aux, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, aux):
        saida, _ = self.lstm(x)
        return self.cabeca(torch.cat([self.drop(saida[:, -1, :]), aux], dim=1))


def construir(tipo, cfg, X, X_aux):
    if tipo == "mlp":
        return MLP(X.shape[1], cfg["camadas"], cfg["dropout"])
    return LSTM(X.shape[2], X_aux.shape[1], cfg["camadas"], cfg["unidades"], cfg["dropout"])


def n_parametros(modelo):
    return int(sum(p.numel() for p in modelo.parameters() if p.requires_grad))


# ----------------------------------------------------------------------------- treino
def fixar_semente(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)


def _mse(modelo, X, A, y, lote=1024):
    criterio = nn.MSELoss(reduction="sum")
    modelo.eval()
    soma = 0.0
    with torch.no_grad():
        for i in range(0, len(X), lote):
            soma += criterio(modelo(X[i:i + lote], A[i:i + lote]), y[i:i + lote]).item()
    return soma / len(X)


def treinar(tipo, cfg, semente, treino, validacao=None, epocas=100, paciencia=10, n_epocas_fixo=None,
            verbose=False):
    """Treina um modelo.

    treino / validacao: tuplos (X, X_aux, y_normalizado).
    - Com validação: paragem antecipada (paciência `paciencia`) e reposição dos pesos da melhor época.
    - Sem validação: treina exatamente `n_epocas_fixo` épocas (usado no modelo final, com treino + validação).
    """
    fixar_semente(semente)
    X, A, y = (torch.from_numpy(np.ascontiguousarray(v)) for v in treino)
    y = y.reshape(-1, 1)
    modelo = construir(tipo, cfg, treino[0], treino[1])
    otimizador = torch.optim.Adam(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterio = nn.MSELoss()
    carregador = DataLoader(TensorDataset(X, A, y), batch_size=TAMANHO_LOTE, shuffle=True,
                            generator=torch.Generator().manual_seed(semente))
    if validacao is not None:
        Xv, Av, yv = (torch.from_numpy(np.ascontiguousarray(v)) for v in validacao)
        yv = yv.reshape(-1, 1)
    total = n_epocas_fixo if validacao is None else epocas

    historico = {"treino": [], "validacao": []}
    melhor, melhor_estado, melhor_epoca, sem_melhoria = float("inf"), None, 0, 0
    t0 = time.perf_counter()
    for epoca in range(1, total + 1):
        modelo.train()
        soma = 0.0
        for xb, ab, yb in carregador:
            otimizador.zero_grad()
            perda = criterio(modelo(xb, ab), yb)
            perda.backward()
            otimizador.step()
            soma += perda.item() * len(xb)
        historico["treino"].append(soma / len(X))
        if validacao is None:
            historico["validacao"].append(np.nan)
            continue
        v = _mse(modelo, Xv, Av, yv)
        historico["validacao"].append(v)
        if verbose:
            print(f"    época {epoca:3d} | MSE treino {historico['treino'][-1]:.5f} | MSE validação {v:.5f}")
        if v < melhor:
            melhor, melhor_epoca, sem_melhoria = v, epoca, 0
            melhor_estado = {k: t.clone() for k, t in modelo.state_dict().items()}
        else:
            sem_melhoria += 1
            if sem_melhoria >= paciencia:
                break
    segundos = time.perf_counter() - t0
    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    else:
        melhor_epoca = total
    return {"modelo": modelo, "historico": historico, "melhor_epoca": melhor_epoca,
            "epocas": len(historico["treino"]), "segundos": segundos, "parametros": n_parametros(modelo)}


def prever(modelo, X, A, escala, lote=1024):
    """Previsões em kWh e tempo de inferência (s)."""
    modelo.eval()
    X, A = torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(np.ascontiguousarray(A))
    t0 = time.perf_counter()
    with torch.no_grad():
        z = torch.cat([modelo(X[i:i + lote], A[i:i + lote]) for i in range(0, len(X), lote)]).numpy().ravel()
    return escala.inverter(z), time.perf_counter() - t0


def cfg_para_texto(cfg):
    return json.dumps(cfg, sort_keys=True)
