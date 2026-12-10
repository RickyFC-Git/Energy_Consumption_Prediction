"""Exporta um LSTM treinado em PyTorch (state_dict .pt) para o formato do protótipo (NumPy).

Não precisa de PyTorch instalado. Os scalers do treino NÃO estavam guardados no .pt, por isso são
reconstruídos aqui da mesma forma que no notebook (StandardScaler por coluna, ajustado só ao treino).

Uso (a partir da pasta prototipo/):
    python tools/exportar_lstm.py --edificio ABR --pt modelos/abr_lstm_168h/original/lstm_abr_168h_model.pt \
        --saida modelos/abr_lstm_168h --nome "LSTM (168 h)"
"""
import argparse
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dados  # noqa: E402


def ler_state_dict_pt(caminho: Path) -> dict:
    """Lê um ficheiro .pt (state_dict) sem usar PyTorch."""
    z = zipfile.ZipFile(caminho)
    nomes = z.namelist()
    raiz = nomes[0].split("/")[0]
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
                from collections import OrderedDict
                return OrderedDict
            return super().find_class(modulo, nome)

        def persistent_load(self, pid):
            _, tipo, chave, _loc, _n = pid
            s = _Storage(tipo)
            s.dados = z.read(f"{raiz}/data/{chave}")
            return s

    sd = U(z.open(f"{raiz}/data.pkl")).load()
    return {k: np.asarray(v, dtype=np.float32) for k, v in sd.items()}


def ajustar_scalers_lstm(edificio: str, L: int) -> dict:
    serie = dados.carregar_serie(edificio)
    am = dados.construir_amostras(serie, L=L, H=1)
    tr = dados.mascara_split(am["t_alvo"], dados.carregar_splits(), "Train")
    lag = am["X_hist"][tr]
    y = am["y"][tr]
    lag_scale = lag.std(axis=0)
    lag_scale[lag_scale == 0] = 1.0
    return {
        "lag_mean": lag.mean(axis=0), "lag_scale": lag_scale,
        "y_mean": np.array(y.mean()), "y_scale": np.array(y.std()),
        "limiar_pico": np.array(np.quantile(y, 0.90)),   # percentil 90 do consumo de TREINO (picos)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edificio", required=True)
    ap.add_argument("--pt", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--nome", default="LSTM")
    ap.add_argument("--lookback", type=int, default=168)
    a = ap.parse_args()
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)
    pesos = ler_state_dict_pt(Path(a.pt))
    np.savez(saida / "pesos.npz", **pesos)
    np.savez(saida / "scalers.npz", **ajustar_scalers_lstm(a.edificio, a.lookback))
    (saida / "config.json").write_text(json.dumps({
        "nome": a.nome, "edificio": a.edificio, "tipo": "lstm", "lookback": a.lookback,
        "pesos": "pesos.npz", "scalers": "scalers.npz",
        "arquitetura": "LSTM 2 camadas, 64 unidades, dropout 0.2, cabeça 64-32-1",
        "entradas": "168 passos x [consumo normalizado, hora_sin, hora_cos]",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Exportado para", saida, "| tensores:", {k: v.shape for k, v in pesos.items()})


if __name__ == "__main__":
    main()
