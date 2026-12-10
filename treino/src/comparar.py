"""Comparação final entre os modelos treinados e as referências (secção 4.4: desempenho, generalização e custo).

Lê treino/resultados/<edificio>_<modelo>_<L>h/ de cada modelo já treinado com treinar.py e grava:
  - comparacao_<edificio>_<L>h.csv: métricas de teste (média ± desvio padrão entre sementes), skill em relação à
    persistência, diferença validação/teste, parâmetros e tempos de treino e de inferência;
  - comparacao_<edificio>_<L>h.png: observado vs. previsto (duas semanas) e MAE por hora do dia.

Uso:
    python treino/src/comparar.py
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import comum
import nucleo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edificio", default="ABR", choices=["ABR", "C", "ICSTM"])
    ap.add_argument("--lookback", type=int, default=168)
    a = ap.parse_args()
    raiz = comum.pasta_resultados()
    pastas = {t: raiz / f"{a.edificio.lower()}_{t}_{a.lookback}h" for t in nucleo.NOMES}
    pastas = {t: p for t, p in pastas.items() if (p / "metricas_por_semente.csv").exists()}
    if not pastas:
        raise SystemExit("Nenhum modelo treinado encontrado. Corre primeiro treinar.py.")

    previsoes = {t: pd.read_csv(p / "previsoes_teste.csv", parse_dates=["data_hora"]) for t, p in pastas.items()}
    ref = next(iter(previsoes.values()))
    y = ref["observado"].to_numpy()
    mae_p = float(np.mean(np.abs(y - ref[comum.PERSISTENCIA])))
    rmse_p = float(np.sqrt(np.mean((y - ref[comum.PERSISTENCIA]) ** 2)))

    linhas = []
    for nome in comum.NOMES_BASELINES:
        m = comum.metricas(y, ref[nome].to_numpy(), nome)
        linhas.append({"Modelo": nome, "MAE": m["MAE"], "RMSE": m["RMSE"], "R2": m["R2"],
                       "Skill_MAE": 1 - m["MAE"] / mae_p, "Skill_RMSE": 1 - m["RMSE"] / rmse_p})
    for t, p in pastas.items():
        ps = pd.read_csv(p / "metricas_por_semente.csv")
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        linhas.append({
            "Modelo": nucleo.NOMES[t],
            "MAE": ps["test_MAE"].mean(), "MAE_dp": ps["test_MAE"].std(),
            "RMSE": ps["test_RMSE"].mean(), "RMSE_dp": ps["test_RMSE"].std(),
            "R2": ps["test_R2"].mean(), "R2_dp": ps["test_R2"].std(),
            "Skill_MAE": 1 - ps["test_MAE"].mean() / mae_p, "Skill_RMSE": 1 - ps["test_RMSE"].mean() / rmse_p,
            "MAE_sem_reajuste": ps["test_MAE_sem_reajuste"].mean(),
            "val_MAE": ps["val_MAE"].mean(),
            "parametros": cfg["parametros_treinaveis"], "configuracao": json.dumps(cfg["configuracao"]),
            "epocas_final_media": ps["melhor_epoca"].mean(),
            "tempo_treino_s_medio": (ps["tempo_selecao_s"] + ps["tempo_final_s"]).mean(),
            "inferencia_teste_ms": ps["inferencia_teste_ms"].mean(),
        })
    tabela = pd.DataFrame(linhas)
    comum.mostrar(f"Teste ({a.edificio}, {a.lookback} h): modelos (média de sementes) e referências", tabela)
    tabela.to_csv(raiz / f"comparacao_{a.edificio.lower()}_{a.lookback}h.csv", index=False)

    # ---------------------------------------------------------------- gráfico
    t = pd.DatetimeIndex(ref["data_hora"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8))
    n = 24 * 14
    ax1.plot(t[:n], y[:n], color="black", lw=1.6, label="Observado")
    ax1.plot(t[:n], ref[comum.PERSISTENCIA][:n], lw=1, alpha=0.7, label="Persistência")
    for tipo, df in previsoes.items():
        ax1.plot(t[:n], df[nucleo.NOMES[tipo]][:n], lw=1.2, label=nucleo.NOMES[tipo])
    ax1.set(title="Primeiras duas semanas do teste", ylabel="Consumo (kWh)")
    ax1.legend(); ax1.grid(alpha=0.3)
    hora = t.hour
    series = {"Persistência": ref[comum.PERSISTENCIA]} | {nucleo.NOMES[k]: d[nucleo.NOMES[k]] for k, d in previsoes.items()}
    largura = 0.8 / len(series)
    for i, (nome, p) in enumerate(series.items()):
        mae_h = pd.Series(np.abs(y - p.to_numpy())).groupby(hora).mean()
        ax2.bar(mae_h.index + (i - (len(series) - 1) / 2) * largura, mae_h.values, width=largura, label=nome)
    ax2.set(title="MAE por hora do dia (teste)", xlabel="Hora do dia", ylabel="MAE (kWh)")
    ax2.set_xticks(range(24)); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(raiz / f"comparacao_{a.edificio.lower()}_{a.lookback}h.png", dpi=150)
    print(f"\nGravado em {raiz}")


if __name__ == "__main__":
    main()
