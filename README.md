# Previsão do Consumo Energético de Edifícios para Apoio à Gestão Inteligente

Projeto Prático da unidade curricular **Redes Neuronais e Aprendizagem Profunda**
Licenciatura em Inteligência Artificial e Ciência de Dados — Universidade da Beira Interior (UBI)
Ano letivo 2026/2027

Previsão do consumo elétrico de um edifício universitário na hora seguinte, com modelos de aprendizagem profunda.

Este repositório reúne:

- a **análise exploratória e a preparação** dos dados de consumo e produção de energia;
- o **treino e a avaliação** de dois modelos (MLP e LSTM), comparados com modelos de referência simples;
- um **protótipo interativo** em Streamlit para visualizar as previsões e os erros;
- o **relatório técnico** em LaTeX.
---

## Índice

1. [Objetivo](#objetivo)
2. [Dados](#dados)
3. [Estrutura do repositório](#estrutura-do-repositório)
4. [Metodologia](#metodologia)
5. [Resultados](#resultados)
6. [Reprodução dos notebooks](#reprodução-dos-notebooks)
7. [Protótipo: previsão do consumo elétrico na hora seguinte](#protótipo-previsão-do-consumo-elétrico-na-hora-seguinte)
8. [Relatório técnico](#relatório-técnico)
9. [Limitações](#limitações)
10. [Autores](#autores)
11. [Licença e citação dos dados](#licença-e-citação-dos-dados)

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
├── dataset/
│   ├── UVTgv_OD/demand/          # ficheiros originais de consumo (elétrico e térmico)
│   ├── UVTgv_OD/production/      # ficheiros originais de produção (fotovoltaica, solar térmica, eólica)
│   └── final/                    # dados preparados (saída da secção 4.2), ex.: electrical_demand.csv
├── notebooks/
│   ├── part_4.1/                 # análise exploratória e preparação dos dados (um notebook por tipo de energia)
│   ├── part_4.3/                 # definição do problema de previsão
│   ├── ABR_MLP_168h.ipynb        # treino e avaliação do MLP (edifício ABR)
│   ├── lstm_abr_168h.ipynb       # treino e avaliação da LSTM (edifício ABR)
│   └── resultados_lstm/          # modelo, scalers, métricas e previsões da LSTM
├── prototipo/                    # aplicação Streamlit (secção 5 do enunciado)
├── relatorio/                    # relatório técnico em LaTeX (UBIMain.tex)
├── src/                          # scripts auxiliares (ex.: diagrama PRISMA da revisão de literatura)
└── Projeto PCEEAGI.pdf           # enunciado do projeto
```

## Metodologia

| Etapa | Secção do enunciado | Descrição |
|---|---|---|
| Análise exploratória | 4.1 | Qualidade dos dados, distribuição, evolução temporal, padrões diários, semanais e sazonais, autocorrelação |
| Preparação dos dados | 4.2 | Verificação da ordem e periodicidade, tratamento de zeros, identificação de valores atípicos (assinalados, não removidos) |
| Definição do problema | 4.3 | Alvo $y_{t+1}$; entradas: consumo das últimas 168 h e hora do dia de $t+1$ em seno e cosseno; teste automático de ausência de fuga de informação |
| Modelos | 4.4 | MLP (2 camadas densas, 64 e 32) e LSTM (2 camadas de 64 unidades); referências: persistência, mesma hora do dia anterior e da semana anterior |
| Protocolo experimental | 4.5 | Divisão cronológica 70/15/15; normalização ajustada só no treino; paragem antecipada na validação; teste usado só na avaliação final |
| Avaliação | 4.6 | MAE, RMSE e R², erros nos picos, sobrestimação e subestimação, períodos com maior erro |

Divisão cronológica das amostras do edifício ABR:

| Conjunto | Amostras | Início | Fim |
|---|---|---|---|
| Treino | 12 028 | 2019-01-08 00:00 | 2020-05-31 03:00 |
| Validação | 2 578 | 2020-05-31 04:00 | 2020-09-15 13:00 |
| Teste | 2 578 | 2020-09-15 14:00 | 2020-12-31 23:00 |

## Resultados

Desempenho no conjunto de teste do edifício ABR:

| Modelo | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|
| Persistência (hora anterior) | 3,225 | 5,851 | 0,846 |
| Mesma hora do dia anterior | 5,170 | 10,328 | 0,519 |
| Mesma hora da semana anterior | 5,860 | 9,354 | 0,606 |
| LSTM (168 h) | 3,254 | 5,313 | 0,873 |
| MLP (168 h) | 3,542 | 4,823 | 0,895 |

Nenhum dos modelos supera a persistência em MAE, mas ambos reduzem o RMSE e aumentam o R², ou seja, cometem menos erros
grandes. A análise completa está no relatório técnico.

## Reprodução dos notebooks

### Ambiente

```bash
conda create -n redes python=3.12 -y
conda activate redes
pip install numpy pandas matplotlib seaborn scikit-learn joblib tensorflow torch jupyter
```

### Ordem de execução

1. `notebooks/part_4.1/Eletrical_Demand_EDA.ipynb` — análise exploratória e preparação do consumo elétrico; gera
   `dataset/final/electrical_demand.csv`.
2. `notebooks/part_4.1/*.ipynb` (restantes) — análise exploratória dos outros tipos de energia (opcional para a previsão).
3. `notebooks/part_4.3/4.3_Problem_Definition.ipynb` — construção das amostras e verificação da ausência de fuga de informação.
4. `notebooks/ABR_MLP_168h.ipynb` — treino e avaliação do MLP.
5. `notebooks/lstm_abr_168h.ipynb` — treino e avaliação da LSTM (usa as amostras da secção 4.3 e `data_splits.csv`).

Os notebooks procuram a pasta `dataset/` a partir da pasta onde são abertos, por isso devem ser executados dentro do
repositório. O notebook do MLP foi desenvolvido no Google Colab e pede o ficheiro `electrical_demand.csv` por upload.
Todos os modelos usam a semente 42.

---

## Protótipo: previsão do consumo elétrico na hora seguinte

*Secção 5 do enunciado.*

Aplicação interativa (Streamlit) que aplica os modelos treinados ao consumo horário de eletricidade dos edifícios ABR,
C e ICSTM e mostra a previsão para a hora seguinte, o consumo observado contra o previsto, as métricas contra os
modelos de referência (*baselines*) e os períodos com erro elevado. A inferência é feita em NumPy: **não precisa de
PyTorch nem de TensorFlow**.

### Executar

```bash
cd prototipo
conda create -n redes python=3.12 -y
conda activate redes
pip install -r requirements.txt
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
| `dados.py` | Leitura do CSV e construção das amostras da secção 4.3 (janela de 168 h + hora cíclica de $t+1$) |
| `modelos.py` | Modelos em NumPy (LSTM e MLP) e descoberta automática das pastas em `modelos/` |
| `avaliacao.py` | MAE, RMSE, R², baselines, episódios de erro elevado, erro por hora, picos |
| `tools/exportar_lstm.py` | Converte um `.pt` do PyTorch (sem precisar de PyTorch) e reconstrói os scalers do treino |
| `tools/exportar_mlp.py` | Converte o `.keras` e os scalers `.joblib` do MLP (lê os pesos com `h5py`, sem TensorFlow) |
| `dados/` | `electrical_demand.csv` (saída da secção 4.2) e `data_splits.csv` (divisão cronológica 70/15/15) |
| `modelos/<id>/` | `config.json`, `pesos.npz` e `scalers.npz` de cada modelo (e `original/` com os ficheiros do treino) |
| `tests/` | Reprodução das previsões dos notebooks, ausência de fuga de informação, lógica de erros |

### Acrescentar um modelo (outro edifício, MLP, CNN...)

1. Treinar e guardar os pesos e os scalers (o notebook do MLP já os guarda).
2. Exportar para uma pasta nova em `modelos/`:
   - LSTM:
     ```bash
     python tools/exportar_lstm.py --edificio C --pt <modelo.pt> --saida modelos/c_lstm_168h --nome "LSTM (168 h)"
     ```
   - MLP:
     ```bash
     python tools/exportar_mlp.py --edificio ABR --pasta_resultados abr_mlp_168h_results --saida modelos/abr_mlp_168h --nome "MLP (168 h)"
     ```
3. Reabrir a aplicação: o modelo aparece automaticamente. Para o validar, copiar para `tests/` as previsões de teste do
   notebook (`mlp_abr_168h_test_predictions.csv`, já incluído para o ABR) e correr os testes.

Para um tipo de rede novo (1D-CNN, GRU...), acrescentar a função de inferência em `modelos.py` (uma função `*_forward`
e um ramo em `Modelo.prever`).

### Modelos incluídos

| Modelo | Edifício | Validação da exportação | Teste (MAE / RMSE / R²) |
|---|---|---|---|
| LSTM (168 h) | ABR | Reproduz o notebook (diferença máx. 1e-5 kWh) | 3,254 / 5,313 / 0,873 |
| MLP (168 h) | ABR | Reproduz o notebook (diferença máx. 2e-5 kWh) | 3,542 / 4,823 / 0,895 |
| Persistência (referência) | Todos | — | 3,225 / 5,851 / 0,846 |

### Notas importantes

- Cada previsão usa apenas o consumo até $t$ e a hora do dia de $t+1$ (ver secção 4.3). As variáveis de dia da semana
  estão desativadas (o ciclo semanal de 2020 está desalinhado com o calendário).
- Os scalers da LSTM não estavam guardados no `.pt`; foram reconstruídos com o conjunto de treino (as previsões de teste
  do notebook são reproduzidas com uma diferença máxima de 1e-5 kWh).
- O período de **teste** só deve ser usado na avaliação final; escolher modelos ou hiperparâmetros com ele invalida a
  avaliação.

---

## Relatório técnico

O relatório está em `relatorio/UBIMain.tex` e usa a classe `UBIReport`. Deve ser compilado com LuaLaTeX e Biber, por
exemplo com:

```bash
cd relatorio
latexmk -lualatex UBIMain.tex
```

No VS Code (extensão LaTeX Workshop), usar a receita **latexmk (lualatex)**. Os ficheiros gerados na compilação
(`.aux`, `.log`, `.bbl`, `UBIMain.pdf`, etc.) estão no `.gitignore`.

## Limitações

- Só existem modelos treinados para o edifício ABR; a aplicação suporta o C e o ICSTM, mas faltam os modelos.
- A previsão é feita apenas a 1 hora.
- O conjunto de dados não inclui meteorologia nem ocupação.
- O consumo muda de comportamento entre 2019 e 2020, e a validação e o teste estão ambos em 2020.
- A LSTM atingiu o melhor erro de validação na primeira época, o que indica sobreajuste nas épocas seguintes.
- Cada modelo foi treinado uma única vez (semente 42), sem repetições.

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
