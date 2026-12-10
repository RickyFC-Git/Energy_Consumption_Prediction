"""Treino e avaliação final de um modelo (MLP ou LSTM), com o mesmo protocolo para os dois.

Protocolo, para cada semente (por omissão 42, 1, 2, 3, 4):
  1. Seleção: treino no conjunto de TREINO com paragem antecipada na VALIDAÇÃO -> melhor época e métricas de
     validação.
  2. Modelo final: novo treino, com a mesma semente, em TREINO + VALIDAÇÃO durante exatamente esse número de
     épocas (a normalização é reajustada a esses dados). Assim o modelo vê os dados mais recentes antes do teste.
  3. Avaliação: o modelo final é avaliado uma única vez no TESTE.
O teste nunca é usado para escolher nada. As métricas são resumidas em média e desvio padrão entre sementes.
O modelo guardado é o da semente com menor MAE de validação no passo 1.

A configuração vem de treino/resultados/procura_<modelo>_<edificio>_<L>h.csv (procurar.py), se existir; senão,
usa a primeira da grelha em nucleo.GRELHAS. Pode ser substituída com --config '{"lr": 0.001, ...}'.

Uso (a partir da raiz do repositório):
    python treino/src/treinar.py --modelo mlp
    python treino/src/treinar.py --modelo lstm
Resultados em treino/resultados/<edificio>_<modelo>_<L>h/.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

import comum
import nucleo


def config_escolhida(modelo, edificio, L):
    f = comum.pasta_resultados() / f"procura_{modelo}_{edificio.lower()}_{L}h.csv"
    if f.exists():
        tabela = pd.read_csv(f)
        if "config" not in tabela or "val_MAE_media" not in tabela:
            raise SystemExit(f"{f} está num formato antigo. Apaga-o ou volta a correr procurar.py --modelo {modelo}.")
        melhor = tabela.sort_values("val_MAE_media").iloc[0]
        return json.loads(melhor["config"]), f"{f.name}: {melhor['configuracao']}"
    nome, cfg = next(iter(nucleo.GRELHAS[modelo].items()))
    return dict(cfg), f"por omissão ({nome}); procurar.py ainda não foi corrido"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, choices=["mlp", "lstm"])
    ap.add_argument("--edificio", default="ABR", choices=["ABR", "C", "ICSTM"])
    ap.add_argument("--lookback", type=int, default=168, help="horas de histórico na janela (L)")
    ap.add_argument("--epocas", type=int, default=100, help="número máximo de épocas (passo 1)")
    ap.add_argument("--paciencia", type=int, default=10, help="paciência da paragem antecipada (passo 1)")
    ap.add_argument("--sementes", default="42,1,2,3,4", help="sementes separadas por vírgulas")
    ap.add_argument("--config", default=None, help="JSON com hiperparâmetros que substituem os escolhidos")
    ap.add_argument("--dados", default=None, help="CSV preparado (por omissão dataset/final/electrical_demand.csv)")
    ap.add_argument("--saida", default=None, help="pasta de resultados")
    a = ap.parse_args()

    tipo, L, H = a.modelo, a.lookback, 1
    nome_modelo = nucleo.NOMES[tipo]
    sementes = [int(x) for x in a.sementes.split(",")]
    cfg, origem = config_escolhida(tipo, a.edificio, L)
    if a.config:
        cfg.update(json.loads(a.config))
        origem += f" + --config {a.config}"
    nome = f"{a.edificio.lower()}_{tipo}_{L}h"
    pasta = comum.Path(a.saida) if a.saida else comum.pasta_resultados() / nome
    pasta.mkdir(parents=True, exist_ok=True)
    print(f"Modelo: {nome_modelo} | configuração: {cfg}\n  origem: {origem}\n  sementes: {sementes}")

    # ---------------------------------------------------------------- dados (4.3) e divisão cronológica
    am = comum.preparar(a.edificio, L, H, a.dados)
    X_hist, y, t_alvo = am["X_hist"], am["y"], am["t_alvo"]
    tr, va, te = cortes = comum.dividir(len(y))
    trva = slice(tr.start, va.stop)
    divisao = comum.resumo_divisao(t_alvo, cortes)
    comum.mostrar("Divisão cronológica", divisao)

    esc_sel = nucleo.Escala(y[tr])                     # passo 1: normalização ajustada só no treino
    esc_fin = nucleo.Escala(y[trva])                   # passo 2: ajustada em treino + validação
    sel_tr = (*nucleo.entradas(tipo, am, tr, esc_sel, L), esc_sel.aplicar(y[tr]))
    sel_va = (*nucleo.entradas(tipo, am, va, esc_sel, L), esc_sel.aplicar(y[va]))
    sel_te = nucleo.entradas(tipo, am, te, esc_sel, L)
    fin_tr = (*nucleo.entradas(tipo, am, trva, esc_fin, L), esc_fin.aplicar(y[trva]))
    fin_te = nucleo.entradas(tipo, am, te, esc_fin, L)

    # ---------------------------------------------------------------- treino com cada semente
    execucoes, linhas = {}, []
    for s in sementes:
        print(f"\n--- semente {s} ---")
        r_sel = nucleo.treinar(tipo, cfg, s, sel_tr, sel_va, a.epocas, a.paciencia)
        p_va, _ = nucleo.prever(r_sel["modelo"], sel_va[0], sel_va[1], esc_sel)
        p_te_sel, _ = nucleo.prever(r_sel["modelo"], *sel_te, esc_sel)
        r_fin = nucleo.treinar(tipo, cfg, s, fin_tr, None, n_epocas_fixo=r_sel["melhor_epoca"])
        p_te, t_inf = nucleo.prever(r_fin["modelo"], *fin_te, esc_fin)
        execucoes[s] = {"sel": r_sel, "fin": r_fin, "p_va": p_va, "p_te": p_te, "p_te_sel": p_te_sel,
                        "t_inf": t_inf}
        mv, mt, ms = (comum.metricas(y[va], p_va, ""), comum.metricas(y[te], p_te, ""),
                      comum.metricas(y[te], p_te_sel, ""))
        linhas.append({"semente": s, "melhor_epoca": r_sel["melhor_epoca"], "epocas_selecao": r_sel["epocas"],
                       "tempo_selecao_s": round(r_sel["segundos"], 1), "tempo_final_s": round(r_fin["segundos"], 1),
                       "inferencia_teste_ms": round(1000 * t_inf, 2),
                       "val_MAE": mv["MAE"], "val_RMSE": mv["RMSE"], "val_R2": mv["R2"],
                       "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_R2": mt["R2"],
                       "test_MAE_sem_reajuste": ms["MAE"], "test_RMSE_sem_reajuste": ms["RMSE"]})
        print(f"  melhor época {r_sel['melhor_epoca']} de {r_sel['epocas']} | validação MAE {mv['MAE']:.4f} "
              f"| teste MAE {mt['MAE']:.4f} (sem reajuste {ms['MAE']:.4f}) "
              f"| {r_sel['segundos']:.0f} s + {r_fin['segundos']:.0f} s")
    por_semente = pd.DataFrame(linhas)
    resumo = por_semente.drop(columns="semente").agg(["mean", "std"]).T
    print("\n=== Média e desvio padrão entre sementes ===")
    print(resumo.round(4).to_string())

    # ---------------------------------------------------------------- execução guardada: melhor validação
    s_ref = min(execucoes, key=lambda s: comum.metricas(y[va], execucoes[s]["p_va"], "")["MAE"])
    e = execucoes[s_ref]
    print(f"\nExecução guardada (menor MAE de validação): semente {s_ref}")

    base_va, base_te = comum.previsoes_baselines(X_hist[va]), comum.previsoes_baselines(X_hist[te])
    comp_val = comum.tabela_metricas(y[va], {**base_va, nome_modelo: e["p_va"]})
    comp_te = comum.tabela_metricas(y[te], {**base_te, f"{nome_modelo} (sem reajuste)": e["p_te_sel"],
                                            nome_modelo: e["p_te"]})
    comum.mostrar("Validação (modelo do passo 1)", comp_val)
    comum.mostrar("Teste", comp_te)

    # ---------------------------------------------------------------- análise de erros (4.6)
    limiar_pico = float(np.quantile(y[trva], 0.90))     # picos definidos com dados anteriores ao teste
    erros, detalhe, por_hora = comum.analise_erros(t_alvo[te], y[te], e["p_te"], limiar_pico, X_hist[te])
    print(f"\nBias {erros['bias']:+.3f} | sobrestimação em {erros['pct_sobrestimacao']:.1f}% das horas "
          f"| MAE nos picos {erros['mae_picos']:.3f} | picos subestimados {erros['pct_picos_subestimados']:.1f}%")
    comum.mostrar("Horas do dia com maior MAE", por_hora.sort_values("MAE", ascending=False).head(6).reset_index())

    # ---------------------------------------------------------------- guardar
    torch.save(e["fin"]["modelo"].state_dict(), pasta / "modelo.pt")
    divisao.to_csv(pasta / "divisao.csv", index=False)
    por_semente.to_csv(pasta / "metricas_por_semente.csv", index=False)
    resumo.to_csv(pasta / "metricas_media_dp.csv")
    comp_val.to_csv(pasta / "comparacao_validacao.csv", index=False)
    comp_te.to_csv(pasta / "comparacao_teste.csv", index=False)
    previsoes = pd.DataFrame({"data_hora": t_alvo[te], "observado": y[te], **base_te, nome_modelo: e["p_te"]})
    for s in sementes:
        previsoes[f"{nome_modelo}_semente_{s}"] = execucoes[s]["p_te"]
    previsoes.to_csv(pasta / "previsoes_teste.csv", index=False)
    detalhe.sort_values("absolute_error", ascending=False).head(20).to_csv(pasta / "maiores_erros.csv", index=False)
    por_hora.to_csv(pasta / "erro_por_hora.csv")
    pd.DataFrame(e["sel"]["historico"]).rename_axis("epoca").to_csv(pasta / "historico_treino.csv")

    comum.guardar_json(pasta / "config.json", {
        "modelo": tipo, "edificio": a.edificio, "alvo": "consumo (kWh) na hora t+1",
        "janela_horas": L, "horizonte_horas": H,
        "entradas": ("vetor [consumo normalizado de t-L+1..t, sin e cos da hora de t+1]" if tipo == "mlp" else
                     "sequência de L passos [consumo normalizado, sin e cos da hora do passo]; "
                     "sin e cos da hora de t+1 juntos à última saída da LSTM, antes da cabeça densa"),
        "configuracao": cfg, "origem_configuracao": origem, "parametros_treinaveis": e["fin"]["parametros"],
        "normalizacao_modelo_final": {**esc_fin.como_dict(),
                                      "ajustada_em": "treino + validação", "aplicada_a": "janela e alvo"},
        "otimizador": "Adam", "perda": "MSE (escala normalizada)", "tamanho_lote": nucleo.TAMANHO_LOTE,
        "baralhar_lotes": True, "epocas_max_selecao": a.epocas, "paciencia": a.paciencia,
        "epocas_modelo_final": e["sel"]["melhor_epoca"], "sementes": sementes, "semente_guardada": s_ref,
        "divisao": "cronológica 70/15/15 pelo instante do alvo",
        "limiar_pico": limiar_pico, "resumo_erros": erros,
        "metricas_media_dp": resumo.round(4).to_dict(), "torch": torch.__version__,
    })

    comum.grafico_curvas(pasta, e["sel"]["historico"]["treino"], e["sel"]["historico"]["validacao"],
                         f"{nome_modelo}: curvas de aprendizagem ({a.edificio}, {L} h, semente {s_ref})",
                         "curvas_aprendizagem.png")
    comum.grafico_observado_previsto(pasta, t_alvo[te], y[te],
                                     {nome_modelo: e["p_te"], "Persistência": base_te[comum.PERSISTENCIA]},
                                     24 * 14, "Primeiras duas semanas do teste", "teste_observado_previsto.png")
    comum.grafico_erros(pasta, nome_modelo, t_alvo[te], y[te], e["p_te"], por_hora, limiar_pico,
                        "teste_analise_erros.png")
    print(f"\nResultados guardados em: {pasta}")


if __name__ == "__main__":
    main()
