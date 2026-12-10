"""Compara configurações da LSTM usando APENAS o conjunto de validação.

O teste não é usado aqui: a configuração escolhida (menor MSE de validação) é depois treinada com várias
sementes em treinar_lstm.py e só então avaliada no teste.

Uso:
    python src/procurar_lstm.py
"""
import argparse

import pandas as pd

import comum
from treinar_lstm import dados_lstm, treinar_uma_vez

CONFIGURACOES = {
    "A (original)": {"camadas": 2, "unidades": 64, "dropout": 0.2, "lr": 1e-3, "weight_decay": 0.0},
    "B (lr menor)": {"camadas": 2, "unidades": 64, "dropout": 0.2, "lr": 1e-4, "weight_decay": 0.0},
    "C (mais regularização)": {"camadas": 2, "unidades": 64, "dropout": 0.3, "lr": 1e-4, "weight_decay": 1e-4},
    "D (mais pequena)": {"camadas": 1, "unidades": 32, "dropout": 0.0, "lr": 1e-4, "weight_decay": 1e-4},
    "E (mais pequena, lr original)": {"camadas": 1, "unidades": 32, "dropout": 0.0, "lr": 1e-3, "weight_decay": 1e-4},
}


def main():
    ap = argparse.ArgumentParser(description="Procura da configuração da LSTM na validação.")
    ap.add_argument("--edificio", default="ABR", choices=["ABR", "C", "ICSTM"])
    ap.add_argument("--lookback", type=int, default=168)
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--paciencia", type=int, default=10)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--dados", default=None)
    a = ap.parse_args()

    d = dados_lstm(a.edificio, a.lookback, 1, a.dados)
    am, (_, va, _) = d["am"], d["cortes"]
    y = am["y"]

    linhas = []
    for nome, cfg in CONFIGURACOES.items():
        print(f"\n=== {nome}: {cfg} ===")
        r = treinar_uma_vez(d, cfg, a.semente, a.epocas, a.paciencia, verbose=False)
        m = comum.metricas(y[va], r["val_pred"], nome)
        linhas.append({"configuracao": nome, **cfg, "parametros": r["params"], "melhor_epoca": r["best_epoch"],
                       "epocas": r["epochs"], "tempo_treino_s": round(r["training_seconds"], 1),
                       "val_MSE_normalizado": r["best_val"], "val_MAE": m["MAE"], "val_RMSE": m["RMSE"],
                       "val_R2": m["R2"]})
        print(f"melhor época {r['best_epoch']} de {r['epochs']} | MSE validação {r['best_val']:.5f} "
              f"| MAE validação {m['MAE']:.4f} | {r['training_seconds']:.0f} s")

    tabela = pd.DataFrame(linhas).sort_values("val_MSE_normalizado")
    comum.mostrar("Configurações ordenadas pelo erro de validação", tabela)
    pasta = comum.raiz_repositorio() / "resultados"
    pasta.mkdir(exist_ok=True)
    tabela.to_csv(pasta / f"procura_lstm_{a.edificio.lower()}_{a.lookback}h.csv", index=False)
    print(f"\nEscolhida: {tabela.iloc[0]['configuracao']}")


if __name__ == "__main__":
    main()
