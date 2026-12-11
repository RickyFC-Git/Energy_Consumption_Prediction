# Previsão do Consumo Energético de Edifícios para Apoio à Gestão Inteligente

Projeto que usa **modelos de aprendizagem profunda** para prever o consumo elétrico de um edifício universitário **na hora seguinte**, a partir da última semana de consumo e da hora do dia.

Foram comparados dois modelos, um **MLP** e uma **LSTM**, com três referências simples: a **persistência** (repetir o consumo da hora anterior), a mesma hora do dia anterior e a mesma hora da semana anterior. \
Os dados são do campus da Universidade Valahia de Târgoviște (Roménia) e a previsão foi feita para o **edifício ABR**.

---

## Funcionalidades

- **Apresentação:** dashboard que mostra o trabalho por etapas (dados, análise exploratória, preparação, problema e modelos) e, no fim, dá acesso ao protótipo.
- **Protótipo:** aplicação que aplica os modelos treinados e mostra a previsão para a hora seguinte, o consumo observado contra o previsto, as métricas e as horas com mais erro.
- **Modelos:** MLP e LSTM em PyTorch, treinados com o mesmo procedimento. No protótipo correm em NumPy, sem precisar de PyTorch.
- A análise exploratória cobre os cinco tipos de dados (consumo elétrico e térmico, produção fotovoltaica, solar térmica e eólica), mas a previsão usa só o consumo elétrico.

## Resultados principais

Avaliação no conjunto de teste do ABR (15/09 a 31/12/2020, 2 578 horas). Nos modelos, média de 5 sementes:

| Modelo | MAE (kWh) | RMSE (kWh) | R² |
|---|---|---|---|
| **MLP** | **2,81** | **4,21** | **0,920** |
| LSTM | 3,29 | 5,17 | 0,879 |
| Persistência (hora anterior) | 3,23 | 5,85 | 0,846 |
| Mesma hora do dia anterior | 5,17 | 10,33 | 0,519 |
| Mesma hora da semana anterior | 5,86 | 9,35 | 0,606 |

O MLP é o melhor modelo: reduz o MAE em 13% e o RMSE em 28% face à persistência, e treina em segundos. A LSTM fica ao nível da persistência no MAE, mas reduz os erros grandes (RMSE). Os maiores erros estão na subida da manhã (8h–9h). Os resultados completos estão em `treino/resultados/` e no relatório.

## Estrutura do projeto

```
├── iniciar.py                  # arranca a apresentação e o protótipo ao mesmo tempo
├── requirements.txt            # bibliotecas necessárias
├── relatorio_final_PCEEAGI.pdf # relatório final
├── dataset/                    # dados do Zenodo e enunciado do projeto
│   ├── UVTgv_OD/               # dados originais (consumo e produção)
│   └── final/                  # dados preparados (ex.: electrical_demand.csv)
├── notebooks/
│   ├── eda/                    # 1. análise exploratória e preparação (um notebook por tipo de energia)
│   └── problema/               # 2. definição do problema
├── treino/
│   ├── src/                    # 3. procura, treino e comparação dos modelos
│   └── resultados/             # modelos, métricas, previsões e gráficos
├── prototipo/                  # aplicação com os modelos treinados (Streamlit)
├── apresentacao/               # dashboard de apresentação (Streamlit)
└── relatorio/                  # relatório em LaTeX
```

## Instalação

Requer **Python 3.10+**.

1. Instalar as dependências da apresentação e do protótipo:
   ```bash
   pip install -r requirements.txt
   ```

2. Para correr os notebooks e o treino, instalar também:
   ```bash
   pip install matplotlib seaborn torch jupyter
   ```

## Utilização

**Apresentação e protótipo** (a partir da raiz do projeto):
```bash
python iniciar.py
```

A apresentação abre em <http://localhost:8502> e o protótipo em <http://localhost:8501>. O botão no fim da página "Modelos" leva ao protótipo.

Também se podem abrir em separado:
```bash
cd prototipo && streamlit run app.py
cd apresentacao && streamlit run app.py --server.port 8502
```

**Reproduzir o trabalho**, pela ordem:
1. Correr os notebooks de `notebooks/eda/` (o do consumo elétrico gera `dataset/final/electrical_demand.csv`).
2. Correr `notebooks/problema/4.3_Problem_Definition.ipynb`.
3. Treinar e comparar os modelos:
   ```bash
   python treino/src/procurar.py --modelo mlp
   python treino/src/treinar.py  --modelo mlp
   python treino/src/procurar.py --modelo lstm
   python treino/src/treinar.py  --modelo lstm
   python treino/src/comparar.py
   ```

O `procurar.py` escolhe os hiperparâmetros na validação e o `treinar.py` treina o modelo final com 5 sementes e avalia-o no teste. A LSTM demora cerca de 1 hora em CPU. \
Para usar um modelo novo no protótipo, exporta-se com `prototipo/tools/exportar_modelo.py`.

## Dados

[University campus buildings electrical and thermal demand and generation](https://doi.org/10.5281/zenodo.7371390) (projeto europeu E-LAND, Zenodo): consumo elétrico e térmico horário de três edifícios (ABR, C e ICSTM) em 2019 e 2020, e produção fotovoltaica (2019), solar térmica e eólica (2021).

Os ficheiros não têm data nem hora, por isso as datas foram reconstruídas pela ordem das linhas. O 2020 também tem 8 760 registos, por isso considera-se que o 29 de fevereiro não está incluído. Os dados são distribuídos sob a licença [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Autores

Adriana Abreu, n.º 53672 \
Elif Koken, n.º 59274 \
Leonor Rebola, n.º 53663 \
Ricardo Costa, n.º 53732 \
Vasco Trindade, n.º 53698

Projeto final da Unidade Curricular de **Redes Neuronais e Aprendizagem Profunda** da Licenciatura em Inteligência Artificial e Ciência de Dados. \
Universidade da Beira Interior, 2026/2027.