"""Treino e avaliação do MLP (versão em script do notebook ABR_MLP_168h.ipynb).

Uso (a partir de qualquer pasta do repositório):
    python src/treinar_mlp.py
    python src/treinar_mlp.py --edificio C --epocas 100
    python src/treinar_mlp.py --sementes 42 --sem_baralhar     # reproduz o notebook original

Com várias sementes, o modelo é treinado uma vez por semente e as métricas são resumidas em média e desvio
padrão. O modelo, as previsões e os gráficos guardados são os da semente com menor erro de VALIDAÇÃO.

Resultados em resultados/<edificio>_mlp_<L>h_results/ (modelo .keras, scalers, métricas, previsões e gráficos),
com os mesmos nomes de ficheiros do notebook, para poderem ser exportados para o protótipo.
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import comum


def main():
    ap = argparse.ArgumentParser(description="Treina o MLP para prever o consumo na hora seguinte.")
    ap.add_argument("--edificio", default="ABR", choices=["ABR", "C", "ICSTM"])
    ap.add_argument("--lookback", type=int, default=168, help="horas de histórico na janela (L)")
    ap.add_argument("--epocas", type=int, default=100, help="número máximo de épocas")
    ap.add_argument("--paciencia", type=int, default=10, help="paciência do early stopping")
    ap.add_argument("--dados", default=None, help="CSV preparado (por omissão dataset/final/electrical_demand.csv)")
    ap.add_argument("--saida", default=None, help="pasta de resultados")
    ap.add_argument("--sementes", default="42,1,2,3,4", help="sementes separadas por vírgulas")
    ap.add_argument("--sem_baralhar", action="store_true",
                    help="não baralhar os lotes no treino (como no notebook original)")
    a = ap.parse_args()
    sementes = [int(x) for x in a.sementes.split(",")]
    baralhar = not a.sem_baralhar

    L, H = a.lookback, 1
    nome = f"{a.edificio.lower()}_mlp_{L}h"
    pasta = comum.Path(a.saida) if a.saida else comum.raiz_repositorio() / "resultados" / f"{nome}_results"
    pasta.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- dados e amostras (4.3)
    am = comum.preparar(a.edificio, L, H, a.dados)
    X_hist, X_cal, y, t_alvo = am["X_hist"], am["X_cal"], am["y"], am["t_alvo"]
    X_mlp = np.hstack([X_hist, X_cal])                       # (N, L + 2)

    # ---------------------------------------------------------------- divisão cronológica 70/15/15
    tr, va, te = comum.dividir(len(y))
    split_summary = comum.resumo_divisao(t_alvo, (tr, va, te))
    comum.mostrar("Divisão cronológica", split_summary)

    # ---------------------------------------------------------------- normalização (só treino)
    input_scaler, target_scaler = StandardScaler(), StandardScaler()
    X_train = input_scaler.fit_transform(X_mlp[tr]).astype("float32")
    X_val = input_scaler.transform(X_mlp[va]).astype("float32")
    X_test = input_scaler.transform(X_mlp[te]).astype("float32")
    y_train = target_scaler.fit_transform(y[tr].reshape(-1, 1)).astype("float32")
    y_val = target_scaler.transform(y[va].reshape(-1, 1)).astype("float32")

    # ---------------------------------------------------------------- modelo e treino (uma vez por semente)
    import tensorflow as tf                                     # importado aqui para o --help ser rápido

    def treinar_uma_vez(semente):
        tf.keras.utils.set_random_seed(semente)
        modelo = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(X_train.shape[1],)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1),
        ])
        modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=a.paciencia, restore_best_weights=True)
        t0 = time.perf_counter()
        hist = modelo.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=a.epocas,
                          batch_size=64, shuffle=baralhar, callbacks=[es], verbose=0)
        segundos = time.perf_counter() - t0

        def prever(X):
            return target_scaler.inverse_transform(modelo.predict(X, verbose=0)).ravel()
        t_inf = time.perf_counter()
        p_test = prever(X_test)
        return {"model": modelo, "history": hist.history, "training_seconds": segundos,
                "inference_seconds": time.perf_counter() - t_inf,
                "best_val": float(min(hist.history["val_loss"])),
                "best_epoch": int(np.argmin(hist.history["val_loss"])) + 1,
                "epochs": len(hist.history["loss"]), "val_pred": prever(X_val), "test_pred": p_test}

    execucoes, linhas = {}, []
    for s in sementes:
        r = treinar_uma_vez(s)
        execucoes[s] = r
        mv, mt = comum.metricas(y[va], r["val_pred"], "MLP"), comum.metricas(y[te], r["test_pred"], "MLP")
        linhas.append({"semente": s, "melhor_epoca": r["best_epoch"], "epocas": r["epochs"],
                       "tempo_treino_s": round(r["training_seconds"], 1),
                       "val_MAE": mv["MAE"], "val_RMSE": mv["RMSE"], "val_R2": mv["R2"],
                       "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_R2": mt["R2"]})
        print(f"semente {s}: melhor época {r['best_epoch']} | validação MAE {mv['MAE']:.4f} "
              f"| teste MAE {mt['MAE']:.4f} | {r['training_seconds']:.1f} s")
    por_semente = pd.DataFrame(linhas)
    resumo_sementes = por_semente.drop(columns="semente").agg(["mean", "std"]).T
    print("\n=== Média e desvio padrão ===")
    print(resumo_sementes.round(4).to_string())

    # execução de referência: a de menor erro de validação
    s_ref = min(execucoes, key=lambda k: execucoes[k]["best_val"])
    r = execucoes[s_ref]
    mlp, history = r["model"], r["history"]
    training_seconds, inference_seconds = r["training_seconds"], r["inference_seconds"]
    melhor_epoca, mlp_val, mlp_test = r["best_epoch"], r["val_pred"], r["test_pred"]
    print(f"\nExecução guardada (menor erro de validação): semente {s_ref}")

    val_pred = {**comum.previsoes_baselines(X_hist[va]), "MLP": mlp_val}
    test_pred = {**comum.previsoes_baselines(X_hist[te]), "MLP": mlp_test}
    validation_results = comum.tabela_metricas(y[va], val_pred)
    test_results = comum.tabela_metricas(y[te], test_pred)
    comum.mostrar("Validação", validation_results)
    comum.mostrar("Teste", test_results)

    # ---------------------------------------------------------------- análise de erros e picos
    peak_threshold = float(np.quantile(y[tr], 0.90))         # limiar definido só com o treino
    resumo, detalhe, por_hora = comum.analise_erros(t_alvo[te], y[te], mlp_test, peak_threshold, X_hist[te])
    peak_mask = y[te] >= peak_threshold
    peak_results = pd.DataFrame([
        {"Model": n, "Peak MAE": float(np.mean(np.abs(p[peak_mask] - y[te][peak_mask])))}
        for n, p in test_pred.items()
    ]) if peak_mask.any() else None
    print(f"\nBias: {resumo['bias']:+.4f} | limiar de pico: {peak_threshold:.4f} "
          f"| horas de pico no teste: {resumo['horas_pico_teste']}")
    if peak_results is not None:
        comum.mostrar("MAE nas horas de pico", peak_results)
    comum.mostrar("Horas do dia com maior MAE", por_hora.sort_values("MAE", ascending=False).head(6).reset_index())

    # ---------------------------------------------------------------- guardar resultados
    mlp.save(pasta / f"{nome}.keras")
    joblib.dump(input_scaler, pasta / "input_scaler.joblib")
    joblib.dump(target_scaler, pasta / "target_scaler.joblib")

    split_summary.to_csv(pasta / "data_splits.csv", index=False)
    validation_results.to_csv(pasta / "validation_metrics.csv", index=False)
    test_results.to_csv(pasta / "test_metrics.csv", index=False)

    test_output = pd.DataFrame({"actual": y[te], **test_pred}, index=t_alvo[te])
    test_output.index.name = "data_hora"
    test_output["error"] = test_output["MLP"] - test_output["actual"]
    test_output["absolute_error"] = test_output["error"].abs()
    test_output.to_csv(pasta / "test_predictions.csv")
    test_output.nlargest(10, "absolute_error").to_csv(pasta / "largest_test_errors.csv")
    if peak_results is not None:
        peak_results.to_csv(pasta / "peak_metrics.csv", index=False)
    por_hora.to_csv(pasta / "error_by_hour.csv")
    pd.DataFrame(history).to_csv(pasta / "training_history.csv", index=False)
    por_semente.to_csv(pasta / "metricas_por_semente.csv", index=False)
    resumo_sementes.to_csv(pasta / "metricas_media_dp.csv")

    feature_names = [f"consumption_lag_{lag}h" for lag in range(L, 0, -1)] + list(comum.CALENDARIO)
    comum.guardar_json(pasta / "experiment_config.json", {
        "building": a.edificio,
        "target_column": "consumo",
        "lookback_hours": L,
        "forecast_horizon_hours": H,
        "feature_order": feature_names,
        "hidden_layers": [64, 32],
        "activation": "relu",
        "output_activation": "linear",
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "loss": "mse",
        "batch_size": 64,
        "shuffle": baralhar,
        "seeds": sementes,
        "saved_seed": s_ref,
        "max_epochs": a.epocas,
        "early_stopping_patience": a.paciencia,
        "restore_best_weights": True,
        "epochs_completed": len(history["loss"]),
        "best_epoch": melhor_epoca,
        "trainable_parameters": int(mlp.count_params()),
        "training_seconds": training_seconds,
        "test_inference_seconds": inference_seconds,
        "split": "chronological 70/15/15 by target timestamp",
        "scaling": "StandardScaler fitted on training inputs and targets only",
        "gap_handling": "Exclude samples crossing timestamp gaps, as in section 4.3",
        "evaluation": "Rolling one-hour-ahead with observed past consumption",
        "peak_threshold": peak_threshold,
        "peak_test_hours": int(peak_mask.sum()),
        "error_summary": resumo,
        "metrics_mean_std_over_seeds": resumo_sementes.round(4).to_dict(),
        "tensorflow_version": tf.__version__,
    })

    comum.grafico_curvas(pasta, history["loss"], history["val_loss"],
                         f"MLP — curvas de aprendizagem ({a.edificio}, {L} h)", "learning_curves.png")
    comum.grafico_observado_previsto(pasta, t_alvo[te], y[te],
                                     {"MLP": mlp_test, "Persistência": test_pred["Previous-hour baseline"]},
                                     168, "Primeira semana do teste", "test_observed_vs_predicted.png")
    comum.grafico_erros(pasta, "MLP", t_alvo[te], y[te], mlp_test, por_hora, peak_threshold,
                        "test_error_analysis.png")

    print(f"\nResultados guardados em: {pasta}")


if __name__ == "__main__":
    main()
