"""Exporta um modelo treinado com treino/src/treinar.py (MLP ou LSTM, PyTorch) para o formato do protótipo (NumPy).

Não precisa de PyTorch instalado. Lê treino/resultados/<edificio>_<modelo>_<L>h/{modelo.pt, config.json}.

Uso (a partir da pasta prototipo/):
    python tools/exportar_modelo.py --pasta ../treino/resultados/abr_lstm_168h --saida modelos/abr_lstm_168h
    python tools/exportar_modelo.py --pasta ../treino/resultados/abr_mlp_168h  --saida modelos/abr_mlp_168h
"""
import argparse
import json
import pickle
import re
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np


def ler_state_dict_pt(caminho: Path) -> dict:
    """Lê um ficheiro .pt (state_dict) sem usar PyTorch."""
    z = zipfile.ZipFile(caminho)
    raiz = z.namelist()[0].split("/")[0]
    dtypes = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64}

    class _Storage:
        def __init__(self, nome): self.dtype = dtypes[nome]

    def _rebuild(storage, offset, size, stride, *args):
        n = int(np.prod(size)) if len(size) else 1
        arr = np.frombuffer(storage.dados, dtype=storage.dtype, count=offset + n)[offset:offset + n]
        return arr.reshape(size).copy()

    class U(pickle.Unpickler):
        def find_class(self, modulo, nome):
            if modulo == "torch._utils" and nome == "_rebuild_tensor_v2":
                return _rebuild
            if modulo == "torch" and nome.endswith("Storage"):
                return nome
            if modulo == "collections" and nome == "OrderedDict":
                return OrderedDict
            return super().find_class(modulo, nome)

        def persistent_load(self, pid):
            _, tipo, chave, _loc, _n = pid
            s = _Storage(tipo)
            s.dados = z.read(f"{raiz}/data/{chave}")
            return s

    sd = U(z.open(f"{raiz}/data.pkl")).load()
    return {k: np.asarray(v, dtype=np.float32) for k, v in sd.items()}


def converter_pesos(tipo: str, sd: dict) -> dict:
    if tipo == "lstm":
        return dict(sd)                      # nomes do PyTorch (lstm.*, cabeca.*), usados tal e qual
    # MLP: nn.Sequential com Linear/ReLU/Dropout -> W{i} (entrada, saída) e b{i}
    idx = sorted({int(m.group(1)) for k in sd if (m := re.match(r"rede\.(\d+)\.weight$", k))})
    pesos = {}
    for i, k in enumerate(idx):
        pesos[f"W{i}"] = sd[f"rede.{k}.weight"].T.copy()
        pesos[f"b{i}"] = sd[f"rede.{k}.bias"]
    return pesos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", required=True, help="pasta de resultados do treino (com modelo.pt e config.json)")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--nome", default=None, help="nome mostrado na aplicação (por omissão, MLP ou LSTM + janela)")
    a = ap.parse_args()
    pasta, saida = Path(a.pasta), Path(a.saida)
    f_cfg = next(f for f in (pasta / "config.json", pasta / "config_treino.json") if f.exists())
    cfg = json.loads(f_cfg.read_text(encoding="utf-8"))
    tipo, L = cfg["modelo"], int(cfg["janela_horas"])
    saida.mkdir(parents=True, exist_ok=True)

    pesos = converter_pesos(tipo, ler_state_dict_pt(pasta / "modelo.pt"))
    n = cfg["normalizacao_modelo_final"]
    np.savez(saida / "pesos.npz", **pesos)
    np.savez(saida / "scalers.npz", y_mean=np.array(n["media"]), y_scale=np.array(n["desvio_padrao"]),
             limiar_pico=np.array(cfg["limiar_pico"]))
    (saida / "config.json").write_text(json.dumps({
        "nome": a.nome or f"{tipo.upper()} ({L} h)", "edificio": cfg["edificio"], "tipo": tipo, "lookback": L,
        "pesos": "pesos.npz", "scalers": "scalers.npz",
        "configuracao": cfg["configuracao"], "parametros": cfg["parametros_treinaveis"],
        "semente": cfg["semente_guardada"], "epocas_modelo_final": cfg["epocas_modelo_final"],
        "treinado_com": "treino + validação",
        "entradas": cfg["entradas"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Exportado para", saida, "| tensores:", {k: v.shape for k, v in pesos.items()})


if __name__ == "__main__":
    main()
