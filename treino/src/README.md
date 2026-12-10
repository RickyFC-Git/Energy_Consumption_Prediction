# Scripts de treino (MLP e LSTM)

Versão em `.py` dos notebooks `notebooks/ABR_MLP_168h.ipynb` e `notebooks/lstm_abr_168h.ipynb`.
Fazem os mesmos passos: construção das amostras da secção 4.3 (janela de 168 h + hora de t+1 em seno/cosseno),
verificações (alinhamento com 4.2 e ausência de fuga de informação), divisão cronológica 70/15/15, normalização
ajustada só no treino, treino com early stopping, comparação com as três referências e análise de erros.

Em relação aos notebooks, têm três melhorias:
1. **Várias sementes:** cada modelo é treinado 5 vezes (sementes 42, 1, 2, 3, 4) e as métricas são resumidas em
   média e desvio padrão. O modelo guardado é o da semente com **menor erro de validação** (o teste nunca é usado
   para escolher).
2. **MLP com os lotes baralhados** dentro do treino (`shuffle=True`), como já acontecia na LSTM.
3. **LSTM com hiperparâmetros escolhidos na validação** (`procurar_lstm.py`): taxa de aprendizagem 0,0001.

| Ficheiro | Função |
|---|---|
| `comum.py` | Leitura dos dados, amostras, verificações, divisão, métricas, baselines, análise de erros e gráficos |
| `treinar_mlp.py` | MLP (TensorFlow/Keras) |
| `procurar_lstm.py` | Compara 5 configurações da LSTM **só na validação** |
| `treinar_lstm.py` | LSTM (PyTorch), com a configuração escolhida |

## Instalar

```
pip install numpy pandas scikit-learn matplotlib joblib tensorflow torch
```

## Correr

A partir da raiz do repositório (ou de qualquer subpasta), por esta ordem:

```
python src/treinar_mlp.py        # ~1 min
python src/procurar_lstm.py      # ~10 min (opcional: só para refazer a escolha da LSTM)
python src/treinar_lstm.py       # ~15-20 min em CPU
```

Correr o MLP antes da LSTM: assim o script da LSTM junta as métricas do MLP na tabela comparativa.

Opções úteis:

| Opção | Por omissão | Descrição |
|---|---|---|
| `--edificio` | `ABR` | `ABR`, `C` ou `ICSTM` |
| `--lookback` | `168` | horas de histórico na janela |
| `--epocas` | `100` (MLP) / `80` (LSTM) | número máximo de épocas |
| `--paciencia` | `10` (MLP) / `12` (LSTM) | paciência do early stopping |
| `--sementes` | `42,1,2,3,4` | sementes separadas por vírgulas |
| `--sem_baralhar` | — | (MLP) não baralhar os lotes, como no notebook original |
| `--lr`, `--dropout`, `--camadas`, `--unidades`, `--weight_decay` | ver `treinar_lstm.py` | (LSTM) hiperparâmetros |
| `--dados` | `dataset/final/electrical_demand.csv` | CSV preparado na secção 4.2 |
| `--saida` | `resultados/...` | pasta de resultados |

Para reproduzir os notebooks originais:
`python src/treinar_mlp.py --sementes 42 --sem_baralhar` e `python src/treinar_lstm.py --sementes 42 --lr 0.001`.

## Resultados

Ficam em `resultados/<edificio>_mlp_<L>h_results/` e `resultados/<edificio>_lstm_<L>h/`:
métricas por semente e média/desvio padrão, modelo escolhido, scalers, métricas de validação e teste, previsões do
teste, maiores erros, erro por hora do dia, histórico de treino, configuração da experiência
(`*experiment_config.json`, com o resumo da análise de erros) e gráficos (curvas de aprendizagem, observado vs.
previsto e análise de erros). A procura da LSTM fica em `resultados/procura_lstm_<edificio>_<L>h.csv`.

Os nomes dos ficheiros do MLP são os mesmos do notebook, por isso a pasta pode ser exportada diretamente para o
protótipo com `prototipo/tools/exportar_mlp.py --pasta_resultados resultados/abr_mlp_168h_results ...`.
