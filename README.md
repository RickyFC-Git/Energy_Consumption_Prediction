# Previsão do Consumo Energético de Edifícios para Apoio à Gestão Inteligente

Projeto Final da Unidade Curricular **Redes Neuronais e Aprendizagem Profunda**

Licenciatura em Inteligência Artificial e Ciência de Dados — Universidade da Beira Interior (UBI)

Ano letivo 2026/2027

Previsão do consumo elétrico de um edifício universitário na hora seguinte, com modelos de aprendizagem profunda.

Este repositório reúne:

- a **análise exploratória e a preparação** dos dados de consumo e produção de energia;
- o **treino e a avaliação** de dois modelos (MLP e LSTM), comparados com modelos de referência simples;
- um **protótipo interativo** em Streamlit para visualizar as previsões e os erros.

---

## Objetivo

Desenvolver uma solução baseada em aprendizagem profunda capaz de prever o consumo elétrico de um edifício a partir
dos seus dados históricos, e avaliar de que forma essa previsão pode apoiar a gestão energética. O trabalho procura
responder às seguintes questões:

- Existem padrões diários, semanais ou sazonais no consumo energético?
- Que variáveis temporais ajudam a explicar o consumo?
- Que modelos apresentam melhor desempenho na previsão?
- Em que períodos ocorrem os maiores erros de previsão?
- Como pode a previsão apoiar a gestão energética de um edifício?

## Dados

Conjunto de dados públicos **University campus buildings electrical and thermal demand and generation**, disponibilizado
no Zenodo no âmbito do projeto europeu **E-LAND** ([DOI: 10.5281/zenodo.7371390](https://doi.org/10.5281/zenodo.7371390)).
Os dados dizem respeito ao campus da Universidade Valahia de Târgovişte (Roménia).

| Tipo | Ficheiros | Período | Unidade |
|---|---|---|---|
| Consumo elétrico | `UVTgv_elec_{ABR,C,ICSTM}_2019_2020.csv` | 2019 e 2020 | kWh por hora |
| Consumo térmico | `UVTgv_heat_{ABR,C}_2019_2020.csv`, `UVTgv_heat_demand_building_ICSTM_2019.csv` | 2019 e 2020 | kWh por hora |
| Produção fotovoltaica | `PV_01.csv`, `PV_02.csv`, `PV_rooftop_1337_specannualyield.csv` | 2019 | kWh/kWp |
| Produção solar térmica | `Solar_Thermal.csv` | 2021 | fator de capacidade (0–1) |
| Produção eólica | `Wind.csv` | 2021 | fator de capacidade (0–1) |

Cada ficheiro anual tem 8760 registos horários e não inclui data nem hora. As datas foram reconstruídas pela ordem das
linhas, a partir de 1 de janeiro às 00:00. Como 2020 é bissexto mas também tem 8760 registos, considera-se que o dia
29 de fevereiro não está incluído.

Os cinco tipos de dados foram analisados, mas a previsão foca-se no **consumo elétrico do edifício ABR**: tem dois
anos completos, sem valores em falta nem horas com consumo nulo, e uma relação forte com o consumo das horas anteriores.

## Estrutura do repositório

```
Energy_Consumption_Prediction/
├── dataset/                        # dados e enunciado do projeto (Projeto PCEEAGI.pdf)
│   ├── UVTgv_OD/originais_zenodo/  # ficheiros tal como vêm do Zenodo (um por edifício, tipo e ano)
│   ├── UVTgv_OD/demand/            # consumo elétrico e térmico, com 2019 e 2020 juntos num ficheiro por edifício
│   ├── UVTgv_OD/production/        # produção (fotovoltaica, solar térmica, eólica)
│   └── final/                      # dados preparados (saída da secção 4.2), ex.: electrical_demand.csv
├── notebooks/
│   ├── eda/                        # análise exploratória e preparação dos dados (um notebook por tipo de energia)
│   └── problema/                   # definição do problema de previsão
├── treino/
│   ├── src/                        # scripts de treino e avaliação (MLP e LSTM)
│   └── resultados/                 # modelos, métricas, previsões e gráficos de cada modelo
├── prototipo/                      # aplicação Streamlit (secção 5 do enunciado)
├── relatorio/                      # relatório em LaTeX (UBIMain.tex, capítulos, figuras, bibliografia)
│   └── scripts/                    # scripts que geram figuras do relatório (ex.: prisma.py)
├── requirements.txt                # dependências do protótipo e dos testes
└── relatorio_final_PCEEAGI.pdf     # relatório final (PDF compilado de relatorio/)
```

## Metodologia

| Etapa | Secção do enunciado | Descrição |
|---|---|---|
| Análise exploratória | 4.1 | Qualidade dos dados, distribuição, evolução temporal, padrões diários, semanais e sazonais, autocorrelação |
| Preparação dos dados | 4.2 | Verificação da ordem e periodicidade, tratamento de zeros, identificação de valores atípicos (assinalados, não removidos) |
| Definição do problema | 4.3 | Alvo $y_{t+1}$; entradas: consumo das últimas 168 h e hora do dia de $t+1$ em seno e cosseno; teste automático de ausência de fuga de informação |
| Modelos | 4.4 | MLP (2 camadas densas, 128 e 64, dropout 0,2) e LSTM (2 camadas de 64 unidades, dropout 0,2, taxa de aprendizagem 1e-4), com hiperparâmetros escolhidos na validação; referências: persistência, mesma hora do dia anterior e da semana anterior |
| Protocolo experimental | 4.5 | Divisão cronológica 70/15/15; normalização ajustada só nos dados usados para treinar cada modelo; paragem antecipada na validação; modelo final treinado de novo em treino + validação; 5 sementes; teste usado só na avaliação final |
| Avaliação | 4.6 | MAE, RMSE e R², erros nos picos, sobrestimação e subestimação, períodos com maior erro |

Divisão cronológica das amostras do edifício ABR:

| Conjunto | Amostras | Início | Fim |
|---|---|---|---|
| Treino | 12 028 | 2019-01-08 00:00 | 2020-05-31 03:00 |
| Validação | 2 578 | 2020-05-31 04:00 | 2020-09-15 13:00 |
| Teste | 2 578 | 2020-09-15 14:00 | 2020-12-31 23:00 |

## Resultados

Desempenho no conjunto de teste do edifício ABR (nos modelos, média ± desvio padrão em 5 sementes):

| Modelo | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|
| Persistência (hora anterior) | 3,225 | 5,851 | 0,846 |
| Mesma hora do dia anterior | 5,170 | 10,328 | 0,519 |
| Mesma hora da semana anterior | 5,860 | 9,354 | 0,606 |
| **MLP (168 h)** | **2,810 ± 0,095** | **4,206 ± 0,133** | **0,920 ± 0,005** |
| LSTM (168 h) | 3,286 ± 0,158 | 5,171 ± 0,264 | 0,879 ± 0,012 |

O MLP supera as três referências em todas as métricas e em todas as sementes: reduz o MAE em 13% e o RMSE em 28% em
relação à persistência. A LSTM tem um MAE praticamente igual ao da persistência, mas reduz o RMSE em 12%, e é muito mais
pesada (cerca de 426 s de treino, contra 6,5 s do MLP). Os maiores erros concentram-se nas manhãs de outubro de 2020,
quando o arranque da atividade foge ao habitual: a LSTM fica muito abaixo do consumo real quando ele sobe de repente
às 8h, e o MLP prevê a subida habitual em dias em que ela não acontece (por exemplo, 28/10, entre as 8h e as 10h).

## Reprodução

### Ambiente

```bash
conda create -n redes python=3.12 -y
conda activate redes
pip install -r requirements.txt                  # protótipo e testes
pip install matplotlib seaborn torch jupyter     # notebooks e treino
```

O mesmo ambiente serve para todas as partes do projeto.

### Análise e preparação dos dados (notebooks)

1. `notebooks/eda/Eletrical_Demand_EDA.ipynb` — análise exploratória e preparação do consumo elétrico; gera
   `dataset/final/electrical_demand.csv`.
2. `notebooks/eda/*.ipynb` (restantes) — análise exploratória dos outros tipos de energia (opcional para a previsão).
3. `notebooks/problema/4.3_Problem_Definition.ipynb` — construção das amostras e verificação da ausência de fuga de informação.

Os notebooks procuram a pasta `dataset/` a partir da pasta onde são abertos, por isso devem ser executados dentro do
repositório.

### Treino e avaliação dos modelos (`treino/`)

Os dois modelos (MLP e LSTM) estão em PyTorch e usam exatamente o mesmo procedimento: otimizador Adam, perda MSE,
lotes de 64 baralhados, paragem antecipada na validação e as mesmas sementes. A comparação depende só da arquitetura.

| Ficheiro | Função |
|---|---|
| `treino/src/comum.py` | Leitura dos dados, amostras da secção 4.3, verificações (alinhamento e ausência de fuga), divisão, métricas, referências, análise de erros e gráficos |
| `treino/src/nucleo.py` | Entradas de cada modelo, arquiteturas, grelhas de hiperparâmetros e ciclo de treino comum |
| `treino/src/procurar.py` | Procura de hiperparâmetros **só na validação** (mesma grelha para os dois modelos, 3 sementes por configuração) |
| `treino/src/treinar.py` | Treino final com 5 sementes e avaliação no teste |
| `treino/src/comparar.py` | Tabela e gráfico finais: modelos vs. referências, skill, parâmetros e tempos (custo computacional) |

Correr a partir da raiz do repositório, por esta ordem (precisa de `dataset/final/electrical_demand.csv`):

```bash
python treino/src/procurar.py --modelo mlp
python treino/src/treinar.py  --modelo mlp
python treino/src/procurar.py --modelo lstm     # ~1 h em CPU
python treino/src/treinar.py  --modelo lstm     # ~1 h em CPU
python treino/src/comparar.py
```

Protocolo de `treinar.py`, para cada semente (42, 1, 2, 3, 4):

1. **Seleção:** treino no conjunto de treino, com paragem antecipada na validação, para obter a melhor época.
2. **Modelo final:** novo treino em treino + validação durante esse número de épocas, com a normalização reajustada
   a esses dados. Assim o modelo vê os meses mais recentes (verão de 2020) antes do teste.
3. **Avaliação:** uma única avaliação no teste. As métricas são resumidas em média e desvio padrão entre sementes.

O teste nunca é usado para escolher nada. O modelo guardado é o da semente com menor MAE de validação.

Entradas:

- **MLP:** consumo das últimas 168 h e hora do dia de $t+1$ (seno e cosseno).
- **LSTM:** sequência de 168 passos, cada um com o consumo e a hora do dia desse passo. A hora de $t+1$ entra junto da
  cabeça densa.
- O consumo é normalizado com uma só média e um só desvio padrão.
- O dia da semana não é usado: em 2020, o ciclo semanal dos dados desloca-se ao longo do ano em relação ao calendário.

Resultados em `treino/resultados/`:

- `procura_<modelo>_<edificio>_168h.csv`: procura de hiperparâmetros.
- `<edificio>_<modelo>_168h/`: modelo (`modelo.pt` e `config.json`, com a normalização), métricas por semente e
  média/desvio padrão, comparação com as referências na validação e no teste, previsões, maiores erros, erro por hora,
  histórico de treino e gráficos.
- `comparacao_<edificio>_168h.csv` e `.png`: comparação final.

Opções comuns: `--edificio` (`ABR`, `C`, `ICSTM`), `--lookback` (168), `--epocas` (100), `--paciencia` (10),
`--sementes`. No `treinar.py`, `--config '{"lr": 0.001}'` substitui hiperparâmetros da configuração escolhida.

---

## Protótipo: previsão do consumo elétrico na hora seguinte

Aplicação interativa (Streamlit) que aplica os modelos treinados ao consumo horário de eletricidade dos edifícios ABR,
C e ICSTM e mostra a previsão para a hora seguinte, o consumo observado contra o previsto, as métricas contra os
modelos de referência (*baselines*) e os períodos com erro elevado. A inferência é feita em NumPy: **não precisa de
PyTorch nem de TensorFlow**.

### Executar

Com o ambiente criado em [Ambiente](#ambiente) (basta o `requirements.txt` da raiz):

```bash
conda activate redes
cd prototipo
streamlit run app.py
```

A aplicação abre em <http://localhost:8501>. Para correr os testes:

```bash
python -m pytest tests -q        # ou: python tests/test_nucleo.py
```

### Estrutura

| Ficheiro / pasta | Função |
|---|---|
| `app.py` | Interface (barra lateral: edifício, modelos, período; separadores: observado vs. previsto, métricas, erros) |
| `dados.py` | Leitura do CSV e construção das amostras (janela de 168 h + hora cíclica de $t+1$), igual a `treino/src/comum.py` |
| `modelos.py` | Modelos em NumPy (MLP e LSTM, com as mesmas entradas do treino) e descoberta automática das pastas em `modelos/` |
| `avaliacao.py` | MAE, RMSE, R², baselines, episódios de erro elevado, erro por hora, picos |
| `tools/exportar_modelo.py` | Converte um modelo de `treino/resultados/` (`modelo.pt` + `config.json`) para o formato do protótipo, sem precisar de PyTorch |
| `dados/` | `electrical_demand.csv` (cópia de `dataset/final/`) e `data_splits.csv` (divisão cronológica 70/15/15, a mesma do treino) |
| `modelos/<id>/` | `config.json`, `pesos.npz` e `scalers.npz` (média e desvio padrão do consumo e limiar de pico) de cada modelo |
| `tests/` | Reprodução das previsões de teste do treino, ausência de fuga de informação, previsão da hora seguinte, lógica de erros |

### Acrescentar ou atualizar um modelo

1. Treinar o modelo com `treino/src/treinar.py` (ver acima). O resultado fica em `treino/resultados/<edificio>_<modelo>_168h/`.
2. Exportar para uma pasta em `modelos/` (a partir de `prototipo/`):
   ```bash
   python tools/exportar_modelo.py --pasta ../treino/resultados/abr_mlp_168h  --saida modelos/abr_mlp_168h
   python tools/exportar_modelo.py --pasta ../treino/resultados/abr_lstm_168h --saida modelos/abr_lstm_168h
   ```
3. Reabrir a aplicação: o modelo aparece automaticamente. Para o validar, copiar `previsoes_teste.csv` da pasta de
   resultados para `tests/<modelo>_abr_168h_previsoes_teste.csv` e correr os testes.

Para um tipo de rede novo (1D-CNN, GRU...), acrescentar a função de inferência em `modelos.py` (uma função `*_forward`
e um ramo em `Modelo.prever`).

### Modelos incluídos

O protótipo usa o modelo guardado de cada arquitetura, que é o da semente com menor erro de validação (semente 42 nos
dois casos), treinado em treino + validação. Por isso, as métricas que a aplicação mostra no teste são as dessa semente
e não a média das 5 sementes apresentada em [Resultados](#resultados).

| Modelo | Edifício | Validação da exportação | Teste (MAE / RMSE / R²) |
|---|---|---|---|
| MLP (168 h) | ABR | Reproduz as previsões do treino (diferença máx. 1e-5 kWh) | 2,938 / 4,325 / 0,916 |
| LSTM (168 h) | ABR | Reproduz as previsões do treino (diferença máx. 1e-5 kWh) | 3,312 / 5,302 / 0,873 |
| Persistência (referência) | Todos | — | 3,225 / 5,851 / 0,846 |

### Notas importantes

- Cada previsão usa apenas o consumo até $t$ e a hora do dia de $t+1$. As variáveis de dia da semana estão desativadas
  (o ciclo semanal de 2020 está desalinhado com o calendário).
- Os modelos finais foram treinados com treino + validação, por isso só o período de **teste** mede a generalização.
  Escolher modelos ou hiperparâmetros com ele invalida a avaliação.

---

## Limitações

- Só existem modelos treinados para o edifício ABR; a aplicação suporta o C e o ICSTM, mas faltam os modelos.
- A previsão é feita apenas a 1 hora.
- O conjunto de dados não inclui meteorologia nem ocupação, por isso os modelos não antecipam dias de atividade anormal.
- O consumo muda de comportamento entre 2019 e 2020, e a validação e o teste estão ambos em 2020.
- Os dois modelos subestimam mais de metade das horas de pico de consumo.

## Autores

| Nome | Número |
|---|---|
| Adriana Abreu | 53672 |
| Elif Koken | 59274 |
| Leonor Rebola | 53663 |
| Ricardo Costa | 53732 |
| Vasco Trindade | 53698 |

## Licença e citação dos dados

Os dados pertencem ao projeto E-LAND e são distribuídos sob a licença
[Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).
Para os citar:

> University campus buildings electrical and thermal demand and generation (2022). Projeto E-LAND, Universidade Valahia
> de Târgovişte. Zenodo. <https://doi.org/10.5281/zenodo.7371390>