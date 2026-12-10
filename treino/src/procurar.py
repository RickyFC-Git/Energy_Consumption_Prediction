"""Procura de hiperparâmetros na VALIDAÇÃO, igual para o MLP e para a LSTM.

Cada configuração da grelha (nucleo.GRELHAS) é treinada com várias sementes (por omissão 42, 1, 2), com
paragem antecipada na validação. As configurações são ordenadas pelo MAE MÉDIO de validação (kWh).
O teste não é usado aqui. O treinar.py lê a configuração escolhida do ficheiro gravado.

Uso (a partir da raiz do repositório):
    python treino/src/procurar.py --modelo mlp
    python treino/src/procurar.py --modelo lstm
Resultado: treino/resultados/procura_<modelo>_<edificio>_<L>h.csv (e _por_semente.csv)
"""
import argparse

import numpy as np
import pandas as pd

import comum
import nucleo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, choices=["mlp", "lstm"])
    ap.add_argument("--edificio", default="ABR", choices=["ABR", "C", "ICSTM"])
    ap.add_argument("--lookback", type=int, default=168)
    ap.add_argument("--epocas", type=int, default=100, help="número máximo de épocas")
    ap.add_argument("--paciencia", type=int, default=10, help="paciência da paragem antecipada")
    ap.add_argument("--sementes", default="42,1,2", help="sementes separadas por vírgulas")
    ap.add_argument("--dados", default=None, help="CSV preparado (por omissão dataset/final/electrical_demand.csv)")
    a = ap.parse_args()
    L, sementes = a.lookback, [int(x) for x in a.sementes.split(",")]

    am = comum.preparar(a.edificio, L, 1, a.dados)
    tr, va, _ = comum.dividir(len(am["y"]))
    escala = nucleo.Escala(am["y"][tr])
    treino = (*nucleo.entradas(a.modelo, am, tr, escala, L), escala.aplicar(am["y"][tr]))
    validacao = (*nucleo.entradas(a.modelo, am, va, escala, L), escala.aplicar(am["y"][va]))
    y_va = am["y"][va]
    mae_persist = float(np.mean(np.abs(y_va - am["X_hist"][va][:, -1])))
    print(f"Modelo: {a.modelo.upper()} | sementes: {sementes} | MAE da persistência na validação: {mae_persist:.4f}")

    linhas, por_execucao = [], []
    for nome, cfg in nucleo.GRELHAS[a.modelo].items():
        print(f"\n=== {nome}: {cfg} ===")
        res = []
        for s in sementes:
            r = nucleo.treinar(a.modelo, cfg, s, treino, validacao, a.epocas, a.paciencia)
            p, _ = nucleo.prever(r["modelo"], validacao[0], validacao[1], escala)
            m = comum.metricas(y_va, p, nome)
            res.append({"semente": s, "melhor_epoca": r["melhor_epoca"], "epocas": r["epocas"],
                        "tempo_treino_s": r["segundos"], "val_MAE": m["MAE"], "val_RMSE": m["RMSE"],
                        "val_R2": m["R2"]})
            por_execucao.append({"configuracao": nome, **res[-1]})
            print(f"  semente {s}: melhor época {r['melhor_epoca']:3d} de {r['epocas']:3d} | MAE validação "
                  f"{m['MAE']:.4f} | RMSE {m['RMSE']:.4f} | {r['segundos']:.0f} s")
        df = pd.DataFrame(res)
        linha = {"configuracao": nome, "config": nucleo.cfg_para_texto(cfg), "parametros": r["parametros"],
                 "n_sementes": len(sementes), "melhor_epoca_mediana": float(df["melhor_epoca"].median()),
                 "tempo_treino_s_medio": round(df["tempo_treino_s"].mean(), 1)}
        for c in ["val_MAE", "val_RMSE", "val_R2"]:
            linha[f"{c}_media"] = df[c].mean()
            linha[f"{c}_dp"] = df[c].std(ddof=1) if len(df) > 1 else np.nan
        linha["val_skill_MAE"] = 1 - linha["val_MAE_media"] / mae_persist
        linhas.append(linha)
        print(f"  média: MAE validação {linha['val_MAE_media']:.4f} ± {linha['val_MAE_dp']:.4f} "
              f"| skill vs persistência {linha['val_skill_MAE']:+.3f}")

    tabela = pd.DataFrame(linhas).sort_values("val_MAE_media").reset_index(drop=True)
    comum.mostrar(f"{a.modelo.upper()}: configurações ordenadas pelo MAE médio de validação",
                  tabela.drop(columns="config"))
    pasta = comum.pasta_resultados()
    pasta.mkdir(parents=True, exist_ok=True)
    base = f"procura_{a.modelo}_{a.edificio.lower()}_{L}h"
    tabela.to_csv(pasta / f"{base}.csv", index=False)
    pd.DataFrame(por_execucao).to_csv(pasta / f"{base}_por_semente.csv", index=False)

    melhor = tabela.iloc[0]
    print(f"\nEscolhida: {melhor['configuracao']} (lida automaticamente por treinar.py)")
    if len(tabela) > 1:
        dif = tabela.iloc[1]["val_MAE_media"] - melhor["val_MAE_media"]
        if dif < melhor["val_MAE_dp"]:
            print(f"Nota: a diferença para '{tabela.iloc[1]['configuracao']}' ({dif:.4f} kWh) é menor do que o desvio "
                  f"padrão entre sementes; as duas são praticamente equivalentes na validação.")
    print(f"Gravado em {pasta / (base + '.csv')}")


if __name__ == "__main__":
    main()
