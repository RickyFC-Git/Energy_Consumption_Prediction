"""Treino e avaliação da LSTM (versão em script do notebook lstm_abr_168h.ipynb).

Uso (a partir de qualquer pasta do repositório):
    python src/treinar_lstm.py                              # configuração escolhida na validação, 5 sementes
    python src/treinar_lstm.py --sementes 42                # uma só execução
    python src/treinar_lstm.py --lr 0.001 --dropout 0.2     # configuração original do notebook

Com várias sementes, o modelo é treinado uma vez por semente e as métricas são resumidas em média e desvio padrão.
Os ficheiros do modelo, as previsões e os gráficos são os da semente com menor erro de VALIDAÇÃO.
Resultados em resultados/<edificio>_lstm_<L>h/.
"""
import argparse
import random
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import comum

# Configuração escolhida na validação com procurar_lstm.py (ver resultados/procura_lstm_*.csv)
CONFIG_PADRAO = {"camadas": 2, "unidades": 64, "dropout": 0.2, "lr": 1e-4, "weight_decay": 0.0}


def dados_lstm(edificio="ABR", L=168, H=1, dados=None, verificar=True):
    """Amostras, divisão cronológica, normalização (só treino) e sequências (N, L, 3)."""
    am = comum.preparar(edificio, L, H, dados, verificar)
    X_hist, X_cal, y, t_alvo = am["X_hist"], am["X_cal"], am["y"], am["t_alvo"]
    cortes = comum.dividir(len(y))
    tr, va, te = cortes

    scaler_lags, scaler_y = StandardScaler(), StandardScaler()
    lags = {"tr": scaler_lags.fit_transform(X_hist[tr]),
            "va": scaler_lags.transform(X_hist[va]),
            "te": scaler_lags.transform(X_hist[te])}
    y_tr = scaler_y.fit_transform(y[tr].reshape(-1, 1)).astype(np.float32)
    y_va = scaler_y.transform(y[va].reshape(-1, 1)).astype(np.float32)

    def make_sequences(lags_2d, cal_2d):
        """(N, L) + (N, 2) -> (N, L, 3): em cada passo, o consumo desse instante e a hora (sin/cos) do alvo."""
        seq_time = np.repeat(cal_2d[:, np.newaxis, :], repeats=lags_2d.shape[1], axis=1)
        return np.concatenate([lags_2d[..., np.newaxis], seq_time], axis=-1).astype(np.float32)

    return {
        "am": am, "cortes": cortes, "scaler_lags": scaler_lags, "scaler_y": scaler_y,
        "X_tr": make_sequences(lags["tr"], X_cal[tr]), "X_va": make_sequences(lags["va"], X_cal[va]),
        "X_te": make_sequences(lags["te"], X_cal[te]), "y_tr": y_tr, "y_va": y_va,
    }


def treinar_uma_vez(d, cfg, semente, epocas=80, paciencia=12, verbose=True):
    """Treina a LSTM uma vez e devolve o modelo, o histórico e as previsões (em kWh) de validação e teste."""
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class ConsumoLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers, dropout):
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                                batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1, :]))

    model = ConsumoLSTM(d["X_tr"].shape[2], cfg["unidades"], cfg["camadas"], cfg["dropout"]).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    gerador = torch.Generator().manual_seed(semente)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(d["X_tr"]), torch.from_numpy(d["y_tr"])),
                              batch_size=64, shuffle=True, generator=gerador)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(d["X_va"]), torch.from_numpy(d["y_va"])),
                            batch_size=256, shuffle=False)

    best_val, best_state, sem_melhoria, melhor_epoca = float("inf"), None, 0, 0
    history = {"train_loss": [], "val_loss": []}
    t0 = time.perf_counter()
    for epoca in range(1, epocas + 1):
        model.train()
        soma = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            soma += loss.item() * len(xb)
        train_loss = soma / len(d["X_tr"])

        model.eval()
        soma = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                soma += criterion(model(xb.to(device)), yb.to(device)).item() * len(xb)
        val_loss = soma / len(d["X_va"])
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val, melhor_epoca, sem_melhoria = val_loss, epoca, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            sem_melhoria += 1
        if verbose:
            print(f"  época {epoca:02d} | MSE treino: {train_loss:.5f} | MSE validação: {val_loss:.5f}")
        if sem_melhoria >= paciencia:
            break
    training_seconds = time.perf_counter() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    with torch.no_grad():
        val_scaled = model(torch.from_numpy(d["X_va"]).to(device)).cpu().numpy()
        t_inf = time.perf_counter()
        test_scaled = model(torch.from_numpy(d["X_te"]).to(device)).cpu().numpy()
        inference_seconds = time.perf_counter() - t_inf

    return {
        "model": model, "history": history, "best_val": best_val, "best_epoch": melhor_epoca,
        "epochs": len(history["train_loss"]), "training_seconds": training_seconds,
        "inference_seconds": inference_seconds, "device": str(device),
        "params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "val_pred": d["scaler_y"].inverse_transform(val_scaled).ravel(),
        "test_pred": d["scaler_y"].inverse_transform(test_scaled).ravel(),
    }


def main():
    ap = argparse.ArgumentParser(description="Treina a LSTM para prever o consumo na hora seguinte.")
    ap.add_argument("--edificio", default="ABR", choices=["ABR", "C", "ICSTM"])
    ap.add_argument("--lookback", type=int, default=168, help="horas de histórico na janela (L)")
    ap.add_argument("--epocas", type=int, default=80, help="número máximo de épocas")
    ap.add_argument("--paciencia", type=int, default=12, help="paciência do early stopping")
    ap.add_argument("--camadas", type=int, default=CONFIG_PADRAO["camadas"])
    ap.add_argument("--unidades", type=int, default=CONFIG_PADRAO["unidades"])
    ap.add_argument("--dropout", type=float, default=CONFIG_PADRAO["dropout"])
    ap.add_argument("--lr", type=float, default=CONFIG_PADRAO["lr"], help="taxa de aprendizagem")
    ap.add_argument("--weight_decay", type=float, default=CONFIG_PADRAO["weight_decay"])
    ap.add_argument("--sementes", default="42,1,2,3,4", help="sementes separadas por vírgulas")
    ap.add_argument("--dados", default=None, help="CSV preparado (por omissão dataset/final/electrical_demand.csv)")
    ap.add_argument("--saida", default=None, help="pasta de resultados")
    a = ap.parse_args()

    import torch
    L = a.lookback
    nome = f"{a.edificio.lower()}_lstm_{L}h"
    raiz = comum.raiz_repositorio()
    pasta = comum.Path(a.saida) if a.saida else raiz / "resultados" / nome
    pasta.mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(a, k) for k in ["camadas", "unidades", "dropout", "lr", "weight_decay"]}
    sementes = [int(s) for s in a.sementes.split(",")]
    print("Configuração:", cfg, "| sementes:", sementes)

    d = dados_lstm(a.edificio, L, 1, a.dados)
    am, (tr, va, te) = d["am"], d["cortes"]
    X_hist, y, t_alvo = am["X_hist"], am["y"], am["t_alvo"]
    split_summary = comum.resumo_divisao(t_alvo, d["cortes"])
    comum.mostrar("Divisão cronológica", split_summary)

    # ---------------------------------------------------------------- treino com cada semente
    execucoes, linhas = {}, []
    for s in sementes:
        print(f"\n--- semente {s} ---")
        r = treinar_uma_vez(d, cfg, s, a.epocas, a.paciencia)
        execucoes[s] = r
        mv, mt = comum.metricas(y[va], r["val_pred"], "LSTM"), comum.metricas(y[te], r["test_pred"], "LSTM")
        linhas.append({"semente": s, "melhor_epoca": r["best_epoch"], "epocas": r["epochs"],
                       "tempo_treino_s": round(r["training_seconds"], 1),
                       "val_MAE": mv["MAE"], "val_RMSE": mv["RMSE"], "val_R2": mv["R2"],
                       "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_R2": mt["R2"]})
        print(f"  melhor época: {r['best_epoch']} | validação MAE {mv['MAE']:.4f} | teste MAE {mt['MAE']:.4f}")
    por_semente = pd.DataFrame(linhas)
    resumo_sementes = por_semente.drop(columns="semente").agg(["mean", "std"]).T
    comum.mostrar("Resultados por semente", por_semente)
    print("\n=== Média e desvio padrão ===")
    print(resumo_sementes.round(4).to_string())

    # ---------------------------------------------------------------- execução de referência: melhor validação
    s_ref = min(execucoes, key=lambda s: execucoes[s]["best_val"])
    r = execucoes[s_ref]
    print(f"\nExecução guardada (menor erro de validação): semente {s_ref}")
    lstm_val, lstm_test = r["val_pred"], r["test_pred"]

    nome_modelo = f"LSTM ({L}h)"
    val_comp = comum.tabela_metricas(y[va], comum.previsoes_baselines(X_hist[va]))
    test_comp = comum.tabela_metricas(y[te], comum.previsoes_baselines(X_hist[te]))
    pasta_mlp = raiz / "resultados" / f"{a.edificio.lower()}_mlp_{L}h_results"
    extra_val, extra_test = [], []
    for ficheiro, destino in [("validation_metrics.csv", extra_val), ("test_metrics.csv", extra_test)]:
        f = pasta_mlp / ficheiro
        if f.exists():
            linha = pd.read_csv(f).query("Model == 'MLP'")
            if len(linha):
                destino.append({**linha.iloc[0].to_dict(), "Model": f"MLP ({L}h)"})
    val_comp = pd.concat([val_comp, pd.DataFrame(extra_val),
                          pd.DataFrame([comum.metricas(y[va], lstm_val, nome_modelo)])], ignore_index=True)
    test_comp = pd.concat([test_comp, pd.DataFrame(extra_test),
                           pd.DataFrame([comum.metricas(y[te], lstm_test, nome_modelo)])], ignore_index=True)
    comum.mostrar("Comparação na validação", val_comp)
    comum.mostrar("Comparação no teste", test_comp)

    peak_threshold = float(np.percentile(y[tr], 90))
    resumo, detalhe, por_hora = comum.analise_erros(t_alvo[te], y[te], lstm_test, peak_threshold, X_hist[te])
    print(f"\nBias: {resumo['bias']:+.4f} | sobrestimação: {resumo['pct_sobrestimacao']:.1f}% das horas "
          f"| MAE nos picos: {resumo['mae_picos']:.4f} | picos subestimados: {resumo['pct_picos_subestimados']:.1f}%")
    comum.mostrar("Horas do dia com maior MAE", por_hora.sort_values("MAE", ascending=False).head(6).reset_index())

    # ---------------------------------------------------------------- guardar resultados
    torch.save(r["model"].state_dict(), pasta / f"{nome}_model.pt")
    joblib.dump(d["scaler_lags"], pasta / f"{nome}_scaler_lags.joblib")
    joblib.dump(d["scaler_y"], pasta / f"{nome}_scaler_y.joblib")
    split_summary.to_csv(pasta / "data_splits.csv", index=False)
    por_semente.to_csv(pasta / f"{nome}_metricas_por_semente.csv", index=False)
    resumo_sementes.to_csv(pasta / f"{nome}_metricas_media_dp.csv")
    pd.DataFrame({"timestamp": t_alvo[te], "y_true": y[te], "y_pred_lstm": lstm_test}).to_csv(
        pasta / f"{nome}_test_predictions.csv", index=False)
    val_comp.to_csv(pasta / f"{nome}_validation_comparison.csv", index=False)
    test_comp.to_csv(pasta / f"{nome}_test_comparison.csv", index=False)
    detalhe.sort_values("absolute_error", ascending=False).head(20).to_csv(
        pasta / f"{nome}_largest_test_errors.csv", index=False)
    por_hora.to_csv(pasta / f"{nome}_error_by_hour.csv")
    pd.DataFrame(r["history"]).to_csv(pasta / f"{nome}_training_history.csv", index=False)

    comum.guardar_json(pasta / f"{nome}_experiment_config.json", {
        "building": a.edificio, "target": "consumo", "model": "LSTM",
        "forecast_horizon_hours": 1, "lookback_hours": L, "input_shape": list(d["X_tr"].shape[1:]),
        "architecture": {"lstm_layers": cfg["camadas"], "hidden_size": cfg["unidades"], "dropout": cfg["dropout"],
                         "dense_head": [32, 1], "trainable_parameters": r["params"]},
        "optimizer": "Adam", "learning_rate": cfg["lr"], "weight_decay": cfg["weight_decay"],
        "lr_scheduler": "ReduceLROnPlateau(factor=0.5, patience=5)", "loss": "MSELoss", "batch_size": 64,
        "max_epochs": a.epocas, "early_stopping_patience": a.paciencia,
        "seeds": sementes, "saved_seed": s_ref, "best_epoch": r["best_epoch"], "epochs_completed": r["epochs"],
        "best_val_mse_scaled": float(r["best_val"]), "training_seconds": round(r["training_seconds"], 2),
        "test_inference_seconds": round(r["inference_seconds"], 6), "device": r["device"],
        "split_method": "chronological 70/15/15 by target timestamp",
        "scaling": "StandardScaler fitted exclusively on Train",
        "peak_threshold": peak_threshold, "error_summary": resumo,
        "metrics_mean_std_over_seeds": resumo_sementes.round(4).to_dict(),
        "torch_version": torch.__version__,
    })

    comum.grafico_curvas(pasta, r["history"]["train_loss"], r["history"]["val_loss"],
                         f"LSTM — curvas de aprendizagem ({a.edificio}, {L} h)", f"{nome}_learning_curves.png")
    comum.grafico_observado_previsto(pasta, t_alvo[te], y[te],
                                     {"LSTM": lstm_test, "Persistência": X_hist[te][:, -1]},
                                     24 * 14, "Primeiras duas semanas do teste", f"{nome}_test_observed_vs_predicted.png")
    comum.grafico_erros(pasta, "LSTM", t_alvo[te], y[te], lstm_test, por_hora, peak_threshold,
                        f"{nome}_test_error_analysis.png")
    print(f"\nResultados guardados em: {pasta}")


if __name__ == "__main__":
    main()
