# Protótipo: previsão do consumo elétrico na hora seguinte (secção 5 do enunciado)

Aplicação interativa (Streamlit) que aplica os modelos treinados ao consumo horário de eletricidade dos edifícios
ABR, C e ICSTM e mostra: previsão para a hora seguinte, observado vs. previsto, métricas contra as referências
(baselines) e períodos com erro elevado. A inferência é feita em NumPy: **não precisa de PyTorch nem de TensorFlow**.

## Executar

```
conda create -n redes python=3.12 -y
conda activate redes
pip install -r requirements.txt
streamlit run app.py
```

Abre em http://localhost:8501. Para correr os testes: `python -m pytest tests -q` (ou `python tests/test_nucleo.py`).

## Estrutura

| Ficheiro / pasta | Função | 
|---|---|
| `app.py` | Interface (barra lateral: edifício, modelos, período; separadores: observado vs. previsto, métricas, erros) |
| `dados.py` | Leitura do CSV e construção das amostras da secção 4.3 (janela de 168 h + hora cíclica de t+1) |
| `modelos.py` | Modelos em NumPy (LSTM e MLP) e descoberta automática das pastas em `modelos/` |
| `avaliacao.py` | MAE, RMSE, R², baselines, episódios de erro elevado, erro por hora, picos |
| `tools/exportar_lstm.py` | Converte um `.pt` do PyTorch (sem precisar de PyTorch) e reconstrói os scalers do treino |
| `tools/exportar_mlp.py` | Converte o `.keras` + scalers `.joblib` do MLP (lê os pesos com `h5py`, sem TensorFlow) |
| `dados/` | `electrical_demand.csv` (saída da secção 4.2) e `data_splits.csv` (70/15/15 cronológico) |
| `modelos/<id>/` | `config.json`, `pesos.npz`, `scalers.npz` de cada modelo (+ `original/` com os ficheiros do treino) |
| `tests/` | Reprodução das previsões do notebook, ausência de fuga de informação, lógica de erros |

## Acrescentar um modelo (outro edifício, MLP, CNN...)

1. Treinar e guardar pesos e scalers (o notebook do MLP já os guarda).
2. Exportar para uma pasta nova em `modelos/`:
   - LSTM: `python tools/exportar_lstm.py --edificio C --pt <modelo.pt> --saida modelos/c_lstm_168h --nome "LSTM (168 h)"`
   - MLP: `python tools/exportar_mlp.py --edificio ABR --pasta_resultados abr_mlp_168h_results --saida modelos/abr_mlp_168h --nome "MLP (168 h)"`
3. Reabrir a aplicação: o modelo aparece sozinho. Para validar, copiar para `tests/` as previsões de teste do notebook
   (`mlp_abr_168h_test_predictions.csv`, já incluído para o ABR) e correr os testes.

Para um tipo de rede novo (1D-CNN, GRU...), acrescentar a função de inferência em `modelos.py` (uma função `*_forward`
e um ramo em `Modelo.prever`).

## Modelos incluídos

| Modelo | Edifício | Validação | Teste (MAE / RMSE / R²) |
|---|---|---|---|
| LSTM (168 h) | ABR | reproduz o notebook (dif. máx. 1e-5 kWh) | 3,254 / 5,313 / 0,873 |
| MLP (168 h) | ABR | reproduz o notebook (dif. máx. 2e-5 kWh) | 3,542 / 4,823 / 0,895 |
| Persistência (referência) | todos | | 3,225 / 5,851 / 0,846 |

## Notas importantes

- Cada previsão usa só o consumo até t e a hora do dia de t+1 (ver 4.3). Dia da semana desativado (o ciclo semanal de 2020
  está desalinhado com o calendário).
- Os scalers do LSTM não estavam guardados no `.pt`; foram reconstruídos com o conjunto de treino (as previsões de teste
  do notebook são reproduzidas com diferença máxima de 1e-5 kWh).
- O período de **teste** só deve ser usado para a avaliação final; escolher modelos ou hiperparâmetros com ele invalida a avaliação.
