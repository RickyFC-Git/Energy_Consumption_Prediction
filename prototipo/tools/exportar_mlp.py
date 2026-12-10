"""Exporta um MLP treinado em Keras (.keras) para o formato do protótipo (NumPy). Não precisa de TensorFlow.

Usa a pasta que o notebook do MLP gera (abr_mlp_168h_results/: modelo .keras + input_scaler.joblib + target_scaler.joblib).

    python tools/exportar_mlp.py --edificio ABR --pasta_resultados abr_mlp_168h_results \
        --saida modelos/abr_mlp_168h --nome "MLP (168 h)"

Ordem das entradas do modelo: 168 consumos (do mais antigo ao mais recente) + hora_sin + hora_cos.
Requer: h5py, joblib, scikit-learn.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import h5py
import joblib
import numpy as np


def ler_pesos_keras(caminho: Path) -> dict:
    z = zipfile.ZipFile(caminho)
    cfg = json.loads(z.read("config.json"))
    densas = [l for l in cfg["config"]["layers"] if l["class_name"] == "Dense"]
    f = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")
    pesos = {}
    for i in range(len(densas)):
        nome = "dense" if i == 0 else f"dense_{i}"
        pesos[f"W{i}"] = np.array(f[f"layers/{nome}/vars/0"], dtype=np.float32)   # (entrada, saída)
        pesos[f"b{i}"] = np.array(f[f"layers/{nome}/vars/1"], dtype=np.float32)
    ativ = [l["config"]["activation"] for l in densas]
    assert ativ[:-1] == ["relu"] * (len(ativ) - 1) and ativ[-1] == "linear", f"ativações não suportadas: {ativ}"
    return pesos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edificio", required=True)
    ap.add_argument("--pasta_resultados", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--nome", default="MLP")
    ap.add_argument("--lookback", type=int, default=168)
    a = ap.parse_args()
    res, saida = Path(a.pasta_resultados), Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)

    pesos = ler_pesos_keras(next(res.glob("*.keras")))
    np.savez(saida / "pesos.npz", **pesos)
    sx, sy = joblib.load(res / "input_scaler.joblib"), joblib.load(res / "target_scaler.joblib")
    np.savez(saida / "scalers.npz", in_mean=sx.mean_, in_scale=sx.scale_,
             y_mean=np.array(sy.mean_[0]), y_scale=np.array(sy.scale_[0]))
    camadas = [pesos["W0"].shape[0]] + [pesos[f"b{i}"].shape[0] for i in range(len(pesos) // 2)]
    (saida / "config.json").write_text(json.dumps({
        "nome": a.nome, "edificio": a.edificio, "tipo": "mlp", "lookback": a.lookback,
        "pesos": "pesos.npz", "scalers": "scalers.npz",
        "arquitetura": "MLP " + "-".join(map(str, camadas)) + ", ReLU, saída linear",
        "entradas": f"{a.lookback} consumos + hora_sin + hora_cos",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Exportado para", saida, "| camadas:", camadas)


if __name__ == "__main__":
    main()
