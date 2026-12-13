"""Dashboard de apresentação do projeto PCEEAGI.

Correr a partir da raiz do repositório:  python iniciar.py
(ou:  cd apresentacao && streamlit run app.py --server.port 8502)
"""
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "dataset" / "final" / "electrical_demand.csv"
RES = RAIZ / "treino" / "resultados"
PROTOTIPO_URL = os.environ.get("PROTOTIPO_URL", "http://localhost:8501")

# Paleta: amarelo/âmbar para destaques, tons neutros quentes para o resto
AMARELO = "#D9A000"
AMBAR = "#A87400"          # números grandes (amarelo escuro, legível sobre o fundo creme)
AMARELO_CLARO = "#FBF1D3"
CASTANHO = "#3D3216"       # títulos
TEXTO = "#2E2A1F"
CINZA = "#7A7365"
BORDA = "#E6DCC3"
CARTAO = "#FFFEFA"
COR_EDIF = {"ABR": AMARELO, "C": "#5E5A50", "ICSTM": "#B9B2A3"}

st.set_page_config(page_title="Previsão do consumo · ABR", page_icon="⚡", layout="wide")

st.markdown(f"""
<style>
.block-container {{padding-top: 5.5rem; max-width: 1180px;}}
/* barra de navegação no topo, tipo site */
header[data-testid="stHeader"] {{background:#fff; height:64px; border-bottom:3px solid {AMARELO};
                                 box-shadow:0 2px 10px rgba(61,50,22,.05);}}
header[data-testid="stHeader"] [data-testid="stToolbar"] {{height:64px; align-items:center;}}
[data-testid="stTopNav"] {{gap:.35rem;}}
a[data-testid="stTopNavLink"] {{padding:.55rem 1rem; border-radius:8px;}}
a[data-testid="stTopNavLink"] p {{font-size:1.02rem; font-weight:500;}}
a[data-testid="stTopNavLink"]:hover {{background:{AMARELO_CLARO};}}
a[data-testid="stTopNavLink"][aria-current="page"] {{background:{AMARELO_CLARO};
                                                     box-shadow:inset 0 -3px 0 {AMARELO};}}
a[data-testid="stTopNavLink"][aria-current="page"] p {{font-weight:700; color:{AMBAR};}}
h1, h2, h3, h4, h5 {{color:{CASTANHO};}}
.titulo {{font-size:2.3rem; font-weight:700; color:{CASTANHO}; margin:0 0 .5rem 0; line-height:1.2;}}
.intro {{font-size:1.15rem; color:{CINZA}; line-height:1.65; max-width:920px;}}
.separador {{border:0; border-top:1px solid {BORDA}; margin:1.6rem 0 1.5rem 0;}}
.seccao {{font-size:1.6rem; font-weight:600; color:{CASTANHO}; margin:.2rem 0 1rem 0;}}
.subtitulo {{font-size:1.1rem; font-weight:600; color:{CASTANHO}; margin-bottom:.3rem;}}
.achado {{background:{CARTAO}; border:1px solid {BORDA}; border-radius:8px; padding:1.2rem 1.25rem; min-height:220px;}}
.achado .valor {{font-size:2.15rem; font-weight:700; color:{AMBAR}; line-height:1.15; margin-bottom:.45rem;}}
.achado .texto {{font-size:.98rem; color:{TEXTO}; line-height:1.6;}}
.kpi {{background:{CARTAO}; border:1px solid {BORDA}; border-radius:8px; padding:.9rem 1.1rem;}}
.kpi .valor {{font-size:1.7rem; font-weight:700; color:{AMBAR}; line-height:1.15;}}
.kpi .multi {{font-size:1.05rem; color:{AMBAR}; line-height:1.5; font-weight:600;}}
.kpi .multi b {{color:{CASTANHO};}}
.kpi .rotulo {{font-size:.85rem; color:{CINZA}; margin-top:.2rem;}}
.edif {{border-radius:8px; padding:1rem 1.1rem; border:1px solid {BORDA}; background:{CARTAO};}}
.edif.escolhido {{border:1.5px solid {AMARELO}; background:{AMARELO_CLARO};}}
.edif .nome {{font-weight:700; font-size:1.15rem; color:{CASTANHO};}}
.etiqueta {{display:inline-block; background:{AMARELO}; color:#fff; font-size:.7rem; font-weight:600;
            border-radius:999px; padding:.1rem .55rem; margin-left:.4rem; vertical-align:middle;}}
.edif .linha {{display:flex; justify-content:space-between; font-size:.9rem; margin-top:.35rem;}}
.edif .linha span:first-child {{color:{CINZA};}}
.capa-curso {{color:{AMBAR}; font-weight:600; letter-spacing:.02em; margin-top:1rem;}}
.capa-titulo {{font-size:2.6rem; font-weight:800; color:{CASTANHO}; line-height:1.15; margin:.4rem 0 .8rem 0;}}
.capa-equipa {{margin-top:1.2rem; font-weight:600; color:{CASTANHO}; line-height:1.7;}}
.capa-equipa span {{font-weight:400; color:{CINZA}; font-size:.92rem;}}
.objetivo {{background:{AMARELO_CLARO}; border-left:4px solid {AMARELO}; border-radius:6px; padding:1rem 1.2rem;
            font-size:1.05rem; line-height:1.6; color:{TEXTO};}}
.conjunto {{background:{CARTAO}; border:1px solid {BORDA}; border-radius:8px; padding:1rem 1rem; height:100%; min-height:250px;}}
.conjunto.escolhido {{border:1.5px solid {AMARELO}; background:{AMARELO_CLARO};}}
.conjunto .nome {{font-weight:700; font-size:1.1rem; color:{CASTANHO}; margin-bottom:.3rem;}}
.conjunto .etiqueta {{margin-left:0;}}
.conjunto .meta {{color:{CINZA}; font-size:.86rem; margin:.6rem 0; line-height:1.5;}}
.conjunto .porque {{font-size:.92rem; line-height:1.55; color:{TEXTO}; border-top:1px solid {BORDA}; padding-top:.6rem;}}
.etiqueta.cinza {{background:#B9B2A3;}}
.tab {{width:100%; border-collapse:collapse; font-size:1rem; background:{CARTAO};
        border:1px solid {BORDA}; border-radius:8px; overflow:hidden;}}
.tab th {{text-align:left; background:{AMARELO_CLARO}; color:{CASTANHO}; font-weight:700; padding:.7rem 1rem;
           border-bottom:1px solid {BORDA};}}
.tab td {{padding:.75rem 1rem; border-bottom:1px solid {BORDA}; color:{TEXTO}; vertical-align:top; line-height:1.5;}}
.tab tr:last-child td {{border-bottom:0;}}
.tab tr.real td {{background:{AMARELO_CLARO};}}
.lista {{font-size:1.02rem; line-height:1.9; color:{TEXTO}; padding-left:1.1rem;}}
.questoes {{font-size:1.1rem; line-height:2.1; color:{TEXTO}; padding-left:1.4rem;}}
.questoes li::marker {{color:{AMBAR}; font-weight:700;}}
ul.notas {{margin:.2rem 0 1.4rem 0; padding-left:1.2rem; color:{TEXTO}; line-height:1.7;}}
.passo {{background:{CARTAO}; border:1px solid {BORDA}; border-radius:8px; padding:1rem 1.1rem; height:100%;}}
.passo .num {{display:inline-block; width:1.8rem; height:1.8rem; border-radius:50%; background:{AMARELO};
              color:#fff; font-weight:700; text-align:center; line-height:1.8rem; margin-bottom:.5rem;}}
.passo .t {{font-weight:700; color:{CASTANHO}; margin-bottom:.25rem;}}
.passo .x {{font-size:.9rem; color:{TEXTO}; line-height:1.5;}}
.nota {{color:{CINZA}; font-size:.85rem;}}
.rodape {{border-top:1px solid {BORDA}; margin-top:3rem; padding-top:1rem; text-align:center;
          color:{CINZA}; font-size:.82rem; line-height:1.6;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- utilitários
@st.cache_data
def dados():
    return pd.read_csv(DADOS, parse_dates=["data_hora"])


@st.cache_data
def comparacao():
    return pd.read_csv(RES / "comparacao_abr_168h.csv").set_index("Modelo")


def num(x, casas=0):
    """Número em formato português (espaço nos milhares, vírgula nas décimas)."""
    return f"{x:,.{casas}f}".replace(",", " ").replace(".", ",")


def pct_sinal(x):
    """Variação em percentagem com sinal (−6 %, +12 %)."""
    return f"{x * 100:+.0f} %".replace("-", "−")


def kpi(valor, rotulo):
    return f'<div class="kpi"><div class="valor">{valor}</div><div class="rotulo">{rotulo}</div></div>'


def achado(valor, titulo, texto):
    return (f'<div class="achado"><div class="valor">{valor}</div>'
            f'<div class="texto"><b>{titulo}</b> {texto}</div></div>')


def cabecalho(titulo, intro):
    st.markdown(f'<div class="titulo">{titulo}</div><div class="intro">{intro}</div>'
                '<hr class="separador">', unsafe_allow_html=True)


def rodape():
    st.markdown('<div class="rodape">Projeto PCEEAGI · Redes Neuronais e Aprendizagem Profunda · UBI · '
                'Adriana Abreu, Elif Koken, Leonor Rebola, Ricardo Costa, Vasco Trindade<br>'
                'Dados: E-LAND UVTgv (Zenodo, DOI 10.5281/zenodo.7371390), Universidade Valahia de '
                'Târgoviște, Roménia, janeiro de 2019 a dezembro de 2020</div>', unsafe_allow_html=True)


def estilo(fig, altura=380):
    fig.update_layout(template="plotly_white", height=altura, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(color=TEXTO), hovermode="x unified",
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#ECE5D3")
    return fig


# ---------------------------------------------------------------- páginas
def tabela_html(cabecalhos, linhas, destaque=None):
    """Tabela simples e legível; `destaque` é o índice da linha a realçar."""
    th = "".join(f"<th>{c}</th>" for c in cabecalhos)
    trs = "".join(
        f'<tr class="{"real" if i == destaque else ""}">' + "".join(f"<td>{v}</td>" for v in l) + "</tr>"
        for i, l in enumerate(linhas))
    st.markdown(f'<table class="tab"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>',
                unsafe_allow_html=True)


def pagina_inicio():
    esq, dir_ = st.columns([3, 1], gap="large")
    with esq:
        st.markdown('<div class="capa-curso">Projeto Prático 4 · Redes Neuronais e Aprendizagem Profunda</div>'
                    '<div class="capa-titulo">Previsão do Consumo Energético de Edifícios para Apoio à '
                    'Gestão Inteligente</div>', unsafe_allow_html=True)
        st.markdown('<div class="capa-equipa">Adriana Abreu · Elif Koken · Leonor Rebola · Ricardo Costa · '
                    'Vasco Trindade<br><span>Docente: Sandra Jardim · Licenciatura em Inteligência Artificial e '
                    'Ciência de Dados · Universidade da Beira Interior · 2026/2027</span></div>',
                    unsafe_allow_html=True)
    with dir_:
        logo = RAIZ / "relatorio" / "Figures" / "Theme" / "ubi_logo.png"
        if logo.exists():
            st.image(str(logo), width=200)
    st.markdown('<hr class="separador">', unsafe_allow_html=True)

    st.markdown('<div class="seccao">Objetivo</div>', unsafe_allow_html=True)
    st.markdown('<div class="objetivo">Desenvolver uma solução baseada em aprendizagem profunda capaz de prever o '
                'consumo elétrico de um edifício na hora seguinte, a partir dos seus dados históricos, e avaliar de '
                'que forma essa previsão pode apoiar a gestão energética.</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="seccao">Questões de investigação</div>', unsafe_allow_html=True)
    questoes = ["Existem padrões diários, semanais ou sazonais no consumo energético?",
                "Que variáveis temporais ajudam a explicar o consumo?",
                "Que modelos apresentam melhor desempenho na previsão?",
                "Em que períodos ocorrem os maiores erros de previsão?",
                "Como pode a previsão apoiar a gestão energética de um edifício?"]
    st.markdown('<ol class="questoes">' + "".join(f"<li>{q}</li>" for q in questoes) + "</ol>",
                unsafe_allow_html=True)
    rodape()


CONJUNTOS = [  # nome, origem, período, unidade
    ("Consumo elétrico", "Edifícios ABR, C e ICSTM", "2019 e 2020", "kWh por hora"),
    ("Consumo térmico", "Edifícios ABR, C e ICSTM", "2019 e 2020", "kWh por hora"),
    ("Produção fotovoltaica", "3 parques", "2019", "kWh/kWp"),
    ("Produção solar térmica", "1 coletor", "2021", "fator de capacidade (0 a 1)"),
    ("Produção eólica", "1 turbina", "2021", "fator de capacidade (0 a 1)"),
]
ESCOLHA = {  # porque cada conjunto seguiu (ou não) para a previsão
    "Consumo elétrico": (True, "Dois anos completos, sem valores em falta no ABR, padrão diário claro e muito "
                               "ligado à hora anterior."),
    "Consumo térmico": (False, "Julho de 2019 está todo a zero nos três edifícios (744 horas) e no verão o "
                               "consumo é quase nulo."),
    "Produção fotovoltaica": (False, "Só um ano de dados e 42 % das horas sem produção."),
    "Produção solar térmica": (False, "Só um ano, diferente dos do consumo, e 71 % das horas sem produção."),
    "Produção eólica": (False, "Só um ano e produção muito intermitente: 77 % das horas a zero."),
}


def pagina_dados():
    cabecalho("Os dados",
              "Conjunto de dados públicos <i>University campus buildings electrical and thermal demand and "
              "generation</i>, do campus da Universidade Valahia de Târgoviște, na Roménia.")
    st.markdown('<div class="seccao">Cinco conjuntos de dados</div>', unsafe_allow_html=True)
    tabela_html(["Conjunto", "Origem", "Período", "Unidade"], [list(c) for c in CONJUNTOS])
    st.write("")

    esq, dir_ = st.columns(2, gap="large")
    with esq:
        st.markdown('<div class="seccao">Sobre o conjunto</div>', unsafe_allow_html=True)
        st.markdown("""
<ul class="lista">
<li><b>Fonte:</b> Zenodo, DOI 10.5281/zenodo.7371390</li>
<li><b>Projeto:</b> E-LAND (Horizonte 2020)</li>
<li><b>Local:</b> Târgoviște, Roménia</li>
<li><b>Ficheiros:</b> 15 ficheiros CSV, um valor por hora</li>
<li><b>Registos:</b> 8 760 por ficheiro e por ano</li>
</ul>""", unsafe_allow_html=True)
    with dir_:
        st.markdown('<div class="seccao">A ter em conta</div>', unsafe_allow_html=True)
        st.markdown("""
<ul class="lista">
<li>Os ficheiros não têm data nem hora: as datas foram reconstruídas pela ordem das linhas, a partir de
1 de janeiro às 00:00.</li>
<li>2020 é bissexto, mas também tem 8 760 registos, por isso considera-se que o 29 de fevereiro não está
incluído.</li>
<li>A produção é de anos diferentes dos do consumo.</li>
</ul>""", unsafe_allow_html=True)
    rodape()


MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
ESTACAO = {12: "Inverno", 1: "Inverno", 2: "Inverno", 3: "Primavera", 4: "Primavera", 5: "Primavera",
           6: "Verão", 7: "Verão", 8: "Verão", 9: "Outono", 10: "Outono", 11: "Outono"}
COR_ESTACAO = {"Inverno": "#5E5A50", "Primavera": "#B9B2A3", "Verão": AMARELO, "Outono": "#C9822B"}
OD = RAIZ / "dataset" / "UVTgv_OD"


def horas_365(ano):
    """Índice horário de um ano com 365 dias (o dataset não tem o 29 de fevereiro)."""
    i = pd.date_range(f"{ano}-01-01", f"{ano}-12-31 23:00", freq="h")
    return i[~((i.month == 2) & (i.day == 29))]


@st.cache_data
def termico():
    partes = []
    for e, f in [("ABR", "UVTgv_heat_ABR_2019_2020.csv"), ("C", "UVTgv_heat_C_2019_2020.csv"),
                 ("ICSTM", "UVTgv_heat_demand_building_ICSTM_2019.csv")]:
        t = pd.read_csv(OD / "demand" / f, sep=";")
        for ano, col in zip([2019, 2020], t.columns):
            partes.append(pd.DataFrame({"data_hora": horas_365(ano), "edificio": e, "valor": t[col].values}))
    return pd.concat(partes, ignore_index=True)


@st.cache_data
def producao():
    """Fator de capacidade horário das fontes de produção (0 a 1)."""
    pv = pd.read_csv(OD / "production" / "PV_geral_com_data.csv", sep=";", parse_dates=["Datetime"])
    pv = pv.rename(columns={"Datetime": "data_hora"})
    pv["valor"] = pv[["pv_01", "pv_02", "pv_roof"]].mean(axis=1)
    eol = pd.read_csv(RAIZ / "dataset" / "final" / "wind_preparado.csv", parse_dates=["data_hora"])
    sol = pd.read_csv(RAIZ / "dataset" / "final" / "dados_solar_thermal_preparados.csv", parse_dates=["data_hora"])
    return {
        "Fotovoltaica": pv[["data_hora", "valor"]],
        "Eólica": eol.rename(columns={"capacity_factor": "valor"})[["data_hora", "valor"]],
        "Solar térmica": sol.rename(columns={"capacity_factor": "valor"})[["data_hora", "valor"]],
    }


def grafico_perfil(df, grupo, cores, titulo_y, hover="%{y:.1f}"):
    """Média por hora do dia, uma linha por grupo."""
    fig = go.Figure()
    for g, cor in cores.items():
        s = df[df[grupo] == g]
        if s.empty:
            continue
        m = s.groupby(s["data_hora"].dt.hour)["valor"].mean()
        fig.add_trace(go.Scatter(x=m.index, y=m.values, name=g, mode="lines+markers",
                                 line=dict(color=cor, width=2.5), marker=dict(size=5), hovertemplate=hover))
    fig.update_xaxes(title="Hora do dia", dtick=3)
    fig.update_yaxes(title=titulo_y, rangemode="tozero")
    return estilo(fig, 340)


def grafico_mensal(df, grupo, cores, titulo_y, hover="%{y:.1f}"):
    """Média por mês, barras agrupadas por grupo."""
    fig = go.Figure()
    for g, cor in cores.items():
        s = df[df[grupo] == g]
        if s.empty:
            continue
        m = s.groupby(s["data_hora"].dt.month)["valor"].mean().reindex(range(1, 13))
        fig.add_trace(go.Bar(x=MESES, y=m.values, name=str(g), marker_color=cor, hovertemplate=hover))
    fig.update_yaxes(title=titulo_y)
    fig.update_layout(bargap=.25)
    return estilo(fig, 340)


def tres_achados(cartoes):
    for col, (v, r) in zip(st.columns(len(cartoes)), cartoes):
        col.markdown(kpi(v, r), unsafe_allow_html=True)
    st.write("")


def dois_graficos(t1, f1, t2, f2):
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(f'<div class="subtitulo">{t1}</div>', unsafe_allow_html=True)
        st.plotly_chart(f1, width="stretch")
    with b:
        st.markdown(f'<div class="subtitulo">{t2}</div>', unsafe_allow_html=True)
        st.plotly_chart(f2, width="stretch")


# ---------------------------------------------------------------- análise exploratória (gráficos dos notebooks)
# Os gráficos seguem os dos notebooks de cada parte (mesmo tipo, cores e títulos), para quem os fez os poder explicar.
from plotly.subplots import make_subplots
import numpy as np

NB_ANOS = {2019: "#9C9484", 2020: AMARELO}
ESCALA = [[0, "#FFFDF6"], [.35, "#F6D98A"], [.7, AMARELO], [1, "#6B4A00"]]                         # Eletrical_Demand_EDA
NB_EDIF_TERM = {"ABR": AMARELO, "C": "#5E5A50", "ICSTM": "#B9B2A3"}  # Heat_Demand (histogramas/boxplots)
NB_SET2 = {"ABR": AMARELO, "C": "#5E5A50", "ICSTM": "#B9B2A3"}       # Heat_Demand (padrões, paleta Set2)
NB_ESTACOES = {"Inverno": "#5E5A50", "Primavera": "#B9B2A3", "Verão": AMARELO, "Outono": "#C9822B"}
DIAS = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
ORDEM_ESTACOES = ["Inverno", "Primavera", "Verão", "Outono"]


def nb(fig, titulo, altura=380, legenda=True):
    """Aspeto comum aos gráficos dos notebooks: fundo branco, grelha suave, título a negrito."""
    fig.update_layout(template="plotly_white", height=altura, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      title=dict(text=f"<b>{titulo}</b>", x=.5, xanchor="center", font=dict(size=16, color=CASTANHO)),
                      margin=dict(l=10, r=10, t=80, b=60 if legenda else 10), font=dict(color=TEXTO),
                      showlegend=legenda, legend=dict(orientation="h", x=.5, xanchor="center", yref="container",
                                                      y=0, yanchor="bottom"),
                      hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#ECE5D3", linecolor=BORDA)
    fig.update_yaxes(showgrid=True, gridcolor="#ECE5D3", linecolor=BORDA)
    return fig


def mostrar(fig):
    st.plotly_chart(fig, width="stretch")


def notas(itens):
    st.markdown("".join(f"<li>{i}</li>" for i in itens).join(['<ul class="notas">', "</ul>"]),
                unsafe_allow_html=True)


def legenda_unica(fig):
    """Em subgráficos, mostra cada nome de série uma só vez na legenda."""
    vistos = set()
    for tr in fig.data:
        if tr.name in vistos:
            tr.showlegend = False
        vistos.add(tr.name)


# ---------- dados em bruto, como nos notebooks
@st.cache_data
def eletrico_bruto():
    d = dados()[["data_hora", "edificio", "consumo_original"]].rename(columns={"consumo_original": "consumo"})
    return d.assign(ano=d["data_hora"].dt.year, mes=d["data_hora"].dt.month, hora=d["data_hora"].dt.hour,
                    dia_semana=d["data_hora"].dt.dayofweek, estacao=d["data_hora"].dt.month.map(ESTACAO))


@st.cache_data
def termico_bruto():
    """Como no notebook: os dois anos sobre o mesmo eixo de 2019 (8 760 horas)."""
    base = pd.date_range("2019-01-01", periods=8760, freq="h")
    out = {}
    for e, f in [("ABR", "UVTgv_heat_ABR_2019_2020.csv"), ("C", "UVTgv_heat_C_2019_2020.csv"),
                 ("ICSTM", "UVTgv_heat_demand_building_ICSTM_2019.csv")]:
        t = pd.read_csv(OD / "demand" / f, sep=";")
        t.columns = ["2019", "2020"]
        t.index = base
        out[e] = t
    return out


@st.cache_data
def pv_bruto():
    p = pd.read_csv(OD / "production" / "PV_geral_com_data.csv", sep=";", parse_dates=["Datetime"])
    return p.set_index("Datetime").sort_index()


@st.cache_data
def solar_bruto():
    s = pd.to_numeric(pd.read_csv(OD / "production" / "Solar_Thermal.csv", skip_blank_lines=False)["capacity_factor"],
                      errors="coerce")
    s = s.where(s.between(0, 1))
    return pd.Series(s.values, index=pd.date_range("2021-01-01", periods=len(s), freq="h"))


@st.cache_data
def eolica_bruto():
    w = pd.read_csv(OD / "production" / "Wind.csv", skip_blank_lines=False)
    s = pd.to_numeric(w.iloc[:, 0], errors="coerce")
    return pd.Series(s.values, index=pd.date_range("2021-01-01", periods=len(s), freq="h"))


# ---------- consumo elétrico (Eletrical_Demand_EDA.ipynb)
def eda_eletrico():
    d = eletrico_bruto()
    edificios = st.pills("Edifícios", ["ABR", "C", "ICSTM"], selection_mode="multi",
                         default=["ABR", "C", "ICSTM"], key="edif_el") or ["ABR"]
    edificios = [e for e in ["ABR", "C", "ICSTM"] if e in edificios]
    n = len(edificios)
    abas = st.tabs(["Evolução mensal", "Padrão diário", "Padrão semanal", "Padrão sazonal", "Distribuição",
                    "Autocorrelação"])

    def linhas_por(chave, titulo, eixo_x, rotulos=None):
        fig = make_subplots(1, n, subplot_titles=edificios, shared_yaxes=True, horizontal_spacing=.04)
        for j, e in enumerate(edificios, 1):
            for a in (2019, 2020):
                p = d[(d.edificio == e) & (d.ano == a)].groupby(chave)["consumo"].mean()
                x = [rotulos[i - 1] for i in p.index] if rotulos else p.index
                fig.add_trace(go.Scatter(x=x, y=p.values, mode="lines+markers", name=str(a),
                                         line=dict(color=NB_ANOS[a]), hovertemplate="%{y:.1f} kWh"), 1, j)
            fig.update_xaxes(title=eixo_x, row=1, col=j)
        fig.update_yaxes(title="kWh", row=1, col=1)
        legenda_unica(fig)
        return nb(fig, titulo)

    def barras_por(chave, titulo, rotulos, ordem=None):
        fig = make_subplots(1, n, subplot_titles=edificios, shared_yaxes=True, horizontal_spacing=.04)
        for j, e in enumerate(edificios, 1):
            p = d[d.edificio == e].groupby([chave, "ano"])["consumo"].mean().unstack()
            if ordem:
                p = p.reindex(ordem)
            for a in (2019, 2020):
                fig.add_trace(go.Bar(x=rotulos, y=p[a].values, name=str(a), marker_color=NB_ANOS[a],
                                     hovertemplate="%{y:.1f} kWh"), 1, j)
        fig.update_yaxes(title="kWh", row=1, col=1)
        fig.update_layout(barmode="group")
        legenda_unica(fig)
        return nb(fig, titulo)

    with abas[0]:
        mostrar(linhas_por("mes", "Consumo médio por mês", "", MESES))
        notas(["Em 2019 o ABR e o C consomem mais no inverno e menos no verão.",
               "Em 2020 o padrão muda: no ABR o consumo sobe no verão e desce no inverno."])
    with abas[1]:
        mostrar(linhas_por("hora", "Consumo médio por hora do dia", "Hora"))
        notas(["A hora de maior consumo é diferente em cada edifício: 10–11h no ABR, 21–22h no C e 7h no ICSTM.",
               "No ABR o consumo sobe a partir das 6h, com a chegada das pessoas, e desce ao fim da tarde."])
    with abas[2]:
        mostrar(barras_por("dia_semana", "Consumo médio por dia da semana", DIAS))
        notas(["A diferença entre dias úteis e fim de semana é pequena.",
               "O padrão diário pesa mais do que o semanal."])
    with abas[3]:
        mostrar(barras_por("estacao", "Consumo médio por estação do ano", ORDEM_ESTACOES, ORDEM_ESTACOES))
        notas(["Em 2019 o inverno é a estação de maior consumo; em 2020 o verão passa à frente no ABR."])
    with abas[4]:
        bins = np.histogram_bin_edges(d["consumo"].dropna(), bins=60)
        fig = make_subplots(n, 1, subplot_titles=edificios, shared_xaxes=True, shared_yaxes=True,
                            vertical_spacing=.06)
        for i, e in enumerate(edificios, 1):
            for a in (2019, 2020):
                fig.add_trace(go.Histogram(x=d[(d.edificio == e) & (d.ano == a)]["consumo"], name=str(a),
                                           xbins=dict(start=bins[0], end=bins[-1], size=bins[1] - bins[0]),
                                           marker_color=NB_ANOS[a], opacity=.55), i, 1)
            fig.update_yaxes(title="Frequência", row=i, col=1)
        fig.update_xaxes(title="kWh", row=n, col=1)
        fig.update_layout(barmode="overlay")
        legenda_unica(fig)
        mostrar(nb(fig, "Distribuição do consumo", 260 * n + 80))
        t = d[d.edificio.isin(edificios)].groupby(["edificio", "ano"])["consumo"].agg(["mean", "median", "std", "max"])
        t = t.reset_index()
        st.dataframe(pd.DataFrame({"Edifício": t["edificio"], "Ano": t["ano"].astype(str),
                                   "Média (kWh)": t["mean"].map(lambda v: num(v, 1)),
                                   "Mediana (kWh)": t["median"].map(lambda v: num(v, 1)),
                                   "Desvio padrão": t["std"].map(lambda v: num(v, 1)),
                                   "Máximo (kWh)": t["max"].map(lambda v: num(v, 1))}),
                     hide_index=True, width="stretch")
        notas(["A média é maior do que a mediana: a maior parte das horas tem consumo baixo ou moderado, com "
               "alguns picos.", "O ICSTM tem o consumo menos estável dos três edifícios."])
    with abas[5]:
        rot = {1: "Hora anterior", 24: "Mesma hora, dia anterior", 168: "Mesma hora, semana anterior"}
        linhas = []
        for e in edificios:
            for a in (2019, 2020):
                s = d[(d.edificio == e) & (d.ano == a)]["consumo"]
                linhas.append({"Edifício": e, "Ano": str(a), **{r: num(s.autocorr(l), 3) for l, r in rot.items()}})
        st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")
        notas(["A relação mais forte é com a hora anterior (0,92 a 0,97 no ABR e no C), seguida da mesma hora do "
               "dia anterior, o que confirma o ciclo diário.",
               "O ICSTM tem a relação mais fraca, o que o torna o mais difícil de prever."])


# ---------- consumo térmico (Heat_Demand.ipynb)
def eda_termico():
    t = termico_bruto()
    abas = st.tabs(["Evolução temporal", "Distribuição", "Padrões"])
    with abas[0]:
        fig = make_subplots(3, 1, shared_xaxes=True, vertical_spacing=.07,
                            subplot_titles=[f"Evolução Temporal do Consumo Térmico — Edifício {e}" for e in t])
        for i, (e, df) in enumerate(t.items(), 1):
            fig.add_trace(go.Scatter(x=df.index, y=df["2019"], mode="lines", line=dict(color="#9C9484", width=.6),
                                     opacity=.25, showlegend=False, hoverinfo="skip"), i, 1)
            fig.add_trace(go.Scatter(x=df.index, y=df["2019"].rolling(168, center=True).mean(), mode="lines",
                                     name="2019 (Média Móvel 7d)", line=dict(color="#5E5A50", width=1.8),
                                     hovertemplate="%{y:.0f}"), i, 1)
            fig.add_trace(go.Scatter(x=df.index, y=df["2020"], mode="lines", line=dict(color=AMARELO, width=.6),
                                     opacity=.25, showlegend=False, hoverinfo="skip"), i, 1)
            fig.add_trace(go.Scatter(x=df.index, y=df["2020"].rolling(168, center=True).mean(), mode="lines",
                                     name="2020 (Média Móvel 7d)", line=dict(color=AMBAR, width=1.8, dash="dash"),
                                     hovertemplate="%{y:.0f}"), i, 1)
            fig.update_yaxes(title="Consumo Térmico", row=i, col=1)
        fig.update_xaxes(title="Mês do Ano (Eixo Temporal Base)", tickformat="%b", row=3, col=1)
        legenda_unica(fig)
        mostrar(nb(fig, "Evolução do consumo térmico (2019 vs. 2020)", 820))
        notas(["Forte sazonalidade: máximo entre janeiro e março e de outubro a dezembro; valores residuais entre "
               "maio e setembro.", "Julho de 2019 está todo a zero nos três edifícios (744 horas).",
               "Em 2020 o consumo médio é cerca de 7,8 % mais baixo nos três edifícios."])
    with abas[1]:
        fig = make_subplots(2, 3, horizontal_spacing=.05, vertical_spacing=.14,
                            subplot_titles=[f"Distribuição — Edifício {e}" for e in t] +
                                           [f"Variabilidade Mensal (2019) — Edifício {e}" for e in t])
        for j, (e, df) in enumerate(t.items(), 1):
            fig.add_trace(go.Histogram(x=df["2019"], nbinsx=45, name="2019", marker_color=NB_ANOS[2019],
                                       opacity=.55, legendgroup="2019"), 1, j)
            fig.add_trace(go.Histogram(x=df["2020"], nbinsx=45, name="2020", marker_color=NB_ANOS[2020], opacity=.5,
                                       legendgroup="2020"), 1, j)
            fig.add_trace(go.Box(x=df.index.month, y=df["2019"], marker_color=NB_EDIF_TERM[e], marker_size=2,
                                 line_width=1, showlegend=False, name=e), 2, j)
            fig.update_xaxes(title="Consumo Térmico", row=1, col=j)
            fig.update_xaxes(title="Mês", dtick=1, row=2, col=j)
        fig.update_yaxes(title="Frequência (Horas)", row=1, col=1)
        fig.update_yaxes(title="Consumo Térmico", row=2, col=1)
        fig.update_layout(barmode="overlay")
        legenda_unica(fig)
        mostrar(nb(fig, "Distribuição e variabilidade do consumo térmico", 720))
        notas(["Distribuição muito assimétrica: muitas horas com consumo baixo (primavera, verão e noite) e uma "
               "cauda longa de picos no inverno.",
               "A variabilidade aumenta com o nível de consumo: é maior nos meses de inverno."])
    with abas[2]:
        fig = make_subplots(1, 3, horizontal_spacing=.07,
                            subplot_titles=["Padrão Diário: Dias Úteis vs. Fim de Semana (2019)",
                                            "Padrão Semanal Médio (2019)", "Mapa de Calor: Hora vs. Mês (ICSTM 2019)"])
        for e, df in t.items():
            fds = df.index.dayofweek >= 5
            u = df[~fds].groupby(df[~fds].index.hour)["2019"].mean()
            f = df[fds].groupby(df[fds].index.hour)["2019"].mean()
            fig.add_trace(go.Scatter(x=u.index, y=u.values, mode="lines+markers", marker_size=4,
                                     name=f"{e} (Úteis)", line=dict(color=NB_SET2[e])), 1, 1)
            fig.add_trace(go.Scatter(x=f.index, y=f.values, mode="lines", opacity=.7,
                                     name=f"{e} (Fim-de-semana)", line=dict(color=NB_SET2[e], dash="dash")), 1, 1)
            s = df.groupby(df.index.dayofweek)["2019"].mean()
            fig.add_trace(go.Scatter(x=DIAS, y=s.values, mode="lines+markers", marker_symbol="square",
                                     name=f"Edifício {e}", line=dict(color=NB_SET2[e], width=2)), 1, 2)
        ic = t["ICSTM"]
        pv = ic.pivot_table(index=ic.index.hour, columns=ic.index.month, values="2019", aggfunc="mean")
        fig.add_trace(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale=ESCALA,
                                 colorbar=dict(title="Consumo Médio", x=1.02), showscale=True), 1, 3)
        fig.update_yaxes(autorange="reversed", row=1, col=3, title="Hora do Dia")
        fig.update_xaxes(title="Hora do Dia (0-23h)", dtick=2, row=1, col=1)
        fig.update_xaxes(title="Dia da Semana", row=1, col=2)
        fig.update_xaxes(title="Mês do Ano", dtick=1, row=1, col=3)
        fig.update_yaxes(title="Consumo Médio", row=1, col=1)
        mostrar(nb(fig, "Padrões diários, semanais e sazonais do consumo térmico", 480))
        notas(["Pico nas primeiras horas da manhã (5h–9h), quando o aquecimento arranca antes das aulas.",
               "Nos dias úteis o consumo da manhã é maior do que ao fim de semana.",
               "O ciclo diário é intenso de novembro a março e quase plano no verão."])


# ---------- fotovoltaica (Photovoltaic_Production_EDA.ipynb)
def eda_fotovoltaica():
    p = pv_bruto()
    cols = ["pv_01", "pv_02", "pv_roof"]
    abas = st.tabs(["Distribuição", "Evolução", "Padrões", "Períodos de produção"])

    def tres(titulos, vertical=.0):
        return make_subplots(1, 3, subplot_titles=titulos, horizontal_spacing=.06)

    with abas[0]:
        fig = tres([f"Distribuição - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            fig.add_trace(go.Histogram(x=p[c], nbinsx=30, marker_color=AMARELO, showlegend=False), 1, j)
            fig.update_xaxes(title="kWh_kWp", row=1, col=j)
        fig.update_yaxes(title="Frequência", row=1, col=1)
        mostrar(nb(fig, "Distribuição da produção fotovoltaica", 380, False))
        notas(["A maior parte das horas está a zero (noite): a distribuição concentra-se junto de 0."])
    with abas[1]:
        fig = tres([f"Evolução diária - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            dia = p[c].resample("D").mean()
            fig.add_trace(go.Scatter(x=dia.index, y=dia.values, name="Média diária", mode="lines",
                                     line=dict(color=AMARELO)), 1, j)
            fig.add_trace(go.Scatter(x=dia.index, y=dia.rolling(7).mean().values, name="Média móvel 7 dias",
                                     mode="lines", line=dict(color=CASTANHO)), 1, j)
        fig.update_yaxes(title="kWh_kWp", row=1, col=1)
        fig.update_xaxes(tickformat="%m/%Y")
        legenda_unica(fig)
        mostrar(nb(fig, "Evolução diária", 380))

        fig = tres([f"Evolução horária (2 semanas) - {c}" for c in cols])
        janela = p.loc[p.index.min(): p.index.min() + pd.Timedelta(days=14)]
        for j, c in enumerate(cols, 1):
            fig.add_trace(go.Scatter(x=janela.index, y=janela[c].values, mode="lines", showlegend=False,
                                     line=dict(color=AMARELO)), 1, j)
        fig.update_yaxes(title="kWh_kWp", row=1, col=1)
        fig.update_xaxes(tickformat="%d/%m")
        mostrar(nb(fig, "Evolução horária", 360, False))

        fig = tres([f"Perfil médio por hora - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            h = p[c].groupby(p.index.hour).mean()
            fig.add_trace(go.Scatter(x=h.index, y=h.values, mode="lines+markers", showlegend=False,
                                     line=dict(color=AMARELO)), 1, j)
            fig.update_xaxes(title="Hora do dia", dtick=2, row=1, col=j)
        fig.update_yaxes(title="kWh_kWp", row=1, col=1)
        mostrar(nb(fig, "Perfil médio por hora do dia", 360, False))
        notas(["A produção concentra-se entre as 11h e as 14h e é nula durante a noite."])
    with abas[2]:
        nz = p[cols].replace(0, np.nan)
        est = nz.index.month.map(ESTACAO)
        fig = tres([f"Padrão diário por estação - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            for e in ORDEM_ESTACOES:
                m = nz[est == e].groupby(nz[est == e].index.hour)[c].median()
                fig.add_trace(go.Scatter(x=m.index, y=m.values, mode="lines", name=e,
                                         line=dict(color=NB_ESTACOES[e])), 1, j)
            fig.update_xaxes(title="Hora do dia", dtick=2, row=1, col=j)
        fig.update_yaxes(title="kWh_kWp (mediana)", row=1, col=1)
        legenda_unica(fig)
        mostrar(nb(fig, "Padrão diário por estação (mediana, excl. zeros)", 380))

        fig = tres([f"Padrão semanal - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            s = nz.groupby(nz.index.dayofweek)[c].median().reindex(range(7))
            fig.add_trace(go.Bar(x=DIAS, y=s.values, marker_color=AMARELO, showlegend=False), 1, j)
        fig.update_yaxes(title="kWh_kWp (mediana)", row=1, col=1)
        mostrar(nb(fig, "Padrão semanal (mediana, excl. zeros)", 360, False))

        fig = tres([f"Padrão sazonal - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            m = nz.groupby(nz.index.month)[c].median().reindex(range(1, 13))
            fig.add_trace(go.Scatter(x=MESES, y=m.values, mode="lines+markers", showlegend=False,
                                     line=dict(color=CASTANHO)), 1, j)
        fig.update_yaxes(title="kWh_kWp (mediana)", row=1, col=1)
        mostrar(nb(fig, "Padrão sazonal (mediana, excl. zeros)", 360, False))

        fig = tres([f"Hora x Mês - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            tab = nz.pivot_table(index=nz.index.hour, columns=nz.index.month, values=c, aggfunc="median")
            fig.add_trace(go.Heatmap(z=tab.values, x=tab.columns, y=tab.index, colorscale=ESCALA,
                                     showscale=j == 3, colorbar=dict(title="kWh_kWp")), 1, j)
            fig.update_yaxes(autorange="reversed", row=1, col=j)
            fig.update_xaxes(title="Mês", dtick=1, row=1, col=j)
        fig.update_yaxes(title="Hora do dia", row=1, col=1)
        mostrar(nb(fig, "Mapa de calor hora x mês (mediana, excl. zeros)", 420, False))
        notas(["Sem padrão semanal: a produção depende do sol, não da ocupação.",
               "Mais produção na primavera e no verão, com o período de produção mais longo."])
    with abas[3]:
        dia = p[cols].resample("D").sum(min_count=1)
        rel = dia / dia.groupby(dia.index.month).transform("median")
        baixo, alto = rel.quantile(.10), rel.quantile(.90)
        fig = tres([f"Produção diária - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            a, b = rel[c] >= alto[c], rel[c] <= baixo[c]
            fig.add_trace(go.Scatter(x=dia.index, y=dia[c], mode="lines", line=dict(color="#D8D1C2", width=.8),
                                     showlegend=False, hoverinfo="skip"), 1, j)
            fig.add_trace(go.Scatter(x=dia.index, y=dia[c].rolling(30, center=True).mean(), mode="lines",
                                     name="Média móvel 30 dias", line=dict(color=CASTANHO, width=1.5)), 1, j)
            fig.add_trace(go.Scatter(x=dia.index[a], y=dia[c][a], mode="markers", name="Elevada",
                                     marker=dict(color="#C9822B", size=6)), 1, j)
            fig.add_trace(go.Scatter(x=dia.index[b], y=dia[c][b], mode="markers", name="Reduzida",
                                     marker=dict(color="#5E5A50", size=6)), 1, j)
        fig.update_yaxes(title="kWh_kWp por dia", row=1, col=1)
        fig.update_xaxes(tickformat="%m/%Y")
        legenda_unica(fig)
        mostrar(nb(fig, "Produção diária: dias de produção elevada e reduzida", 400))

        mensal = dia.resample("MS").mean()
        fig = tres([f"Média diária por mês - {c}" for c in cols])
        for j, c in enumerate(cols, 1):
            fig.add_trace(go.Bar(x=mensal.index, y=mensal[c], marker_color=AMARELO, showlegend=False), 1, j)
            fig.add_hline(y=mensal[c].median(), line=dict(color=CASTANHO, dash="dash"), row=1, col=j)
        fig.update_yaxes(title="kWh_kWp por dia", row=1, col=1)
        fig.update_xaxes(tickformat="%b")
        mostrar(nb(fig, "Produção média diária por mês (linha: mediana)", 380, False))
        notas(["Os dias de produção elevada e reduzida são comparados com a mediana do mesmo mês, para não "
               "confundir com a sazonalidade (10 % melhores e 10 % piores)."])


# ---------- solar térmica (Solar_Thermal_EDA.ipynb)
def eda_solar():
    s = solar_bruto()
    pos = s[s > 0]
    abas = st.tabs(["Distribuição", "Série e autocorrelação", "Perfis"])
    with abas[0]:
        fig = make_subplots(1, 2, subplot_titles=["Todas as observações", "Observações com produção"],
                            horizontal_spacing=.08)
        fig.add_trace(go.Histogram(x=s.dropna(), xbins=dict(start=0, end=1, size=.04), marker_color="#5E5A50"), 1, 1)
        fig.add_trace(go.Histogram(x=pos, xbins=dict(start=0, end=1, size=.04), marker_color=AMARELO), 1, 2)
        fig.update_xaxes(title="Fator de capacidade", range=[0, 1])
        fig.update_yaxes(title="Contagem", row=1, col=1)
        mostrar(nb(fig, "Distribuição do fator de capacidade", 360, False))
        notas([f"{num((s == 0).mean() * 100, 1)} % das horas sem produção (noite e dias sem sol)."])
    with abas[1]:
        fig = make_subplots(2, 1, subplot_titles=["Série completa", "Primeiras 168 observações"], vertical_spacing=.14)
        fig.add_trace(go.Scatter(x=np.arange(len(s)), y=s.values, mode="lines", line=dict(color="#5E5A50", width=.65)), 1, 1)
        fig.add_trace(go.Scatter(x=np.arange(168), y=s.values[:168], mode="lines", line=dict(color="#5E5A50", width=1.3)), 2, 1)
        fig.update_xaxes(title="Índice da observação (a partir de 0)")
        fig.update_yaxes(title="Fator de capacidade")
        mostrar(nb(fig, "Série pela ordem do ficheiro", 520, False))
        ac = pd.Series({l: s.autocorr(l) for l in range(1, 73)})
        fig = go.Figure(go.Scatter(x=ac.index, y=ac.values, mode="lines", line=dict(color="#5E5A50")))
        fig.add_hline(y=0, line=dict(color="#888", width=.8))
        fig.update_xaxes(title="Desfasamento (observações)", tickvals=[1, 12, 24, 36, 48, 60, 72])
        fig.update_yaxes(title="Correlação de Pearson")
        mostrar(nb(fig, "Autocorrelação por desfasamento", 320, False))
        notas([f"Autocorrelação de {num(ac.loc[24], 3)} a 24 horas: o ciclo diário é muito marcado."])
    with abas[2]:
        h = s.groupby(s.index.hour).mean()
        m = s.groupby(s.index.month).mean()
        dia = s.resample("D").mean()
        fig = make_subplots(2, 2, subplot_titles=["Horas com produção", "Perfil horário médio", "Média mensal",
                                                  "Fator de capacidade diário"], vertical_spacing=.14,
                            horizontal_spacing=.08)
        fig.add_trace(go.Box(x=pos, marker_color=AMARELO, name="", showlegend=False, boxpoints="outliers",
                             marker_size=3), 1, 1)
        fig.add_trace(go.Scatter(x=h.index, y=h.values, mode="lines+markers", line=dict(color=AMARELO),
                                 showlegend=False), 1, 2)
        fig.add_trace(go.Bar(x=list(range(1, 13)), y=m.values, marker_color=AMARELO, showlegend=False), 2, 1)
        fig.add_trace(go.Scatter(x=dia.index, y=dia.values, mode="lines", opacity=.45, name="Média diária",
                                 line=dict(color=AMARELO)), 2, 2)
        fig.add_trace(go.Scatter(x=dia.index, y=dia.rolling(7).mean().values, mode="lines",
                                 name="Média móvel de 7 dias", line=dict(color=CASTANHO)), 2, 2)
        fig.update_xaxes(title="Fator de capacidade", row=1, col=1)
        fig.update_xaxes(title="Hora do dia", row=1, col=2)
        fig.update_yaxes(title="Fator de capacidade médio", row=1, col=2)
        fig.update_xaxes(title="Mês (1 = janeiro)", dtick=1, row=2, col=1)
        fig.update_yaxes(title="Fator de capacidade médio", row=2, col=1)
        fig.update_xaxes(title="Data (2021)", tickformat="%b", row=2, col=2)
        mostrar(nb(fig, "Perfis da produção solar térmica", 680))
        notas([f"Máximo por volta das {h.idxmax()}h; mais produção em {MESES[m.idxmax() - 1]} e menos em "
               f"{MESES[m.idxmin() - 1]}."])


# ---------- eólica (Wind_Production_EDA.ipynb)
def eda_eolica():
    cf = eolica_bruto()
    abas = st.tabs(["Distribuição", "Curva de duração", "Rampas", "Sazonalidade", "Autocorrelação"])
    with abas[0]:
        classes = pd.cut(cf, bins=[-.01, 0, .3, .8, 1], labels=["Calmaria (CF = 0)", "Baixa (0 - 0.3)",
                                                                "Média/Alta (0.3 - 0.8)", "Nominal/Pico (> 0.8)"])
        pct = (100 * classes.value_counts().sort_index() / len(cf)).round(2)
        fig = make_subplots(1, 2, subplot_titles=["Histograma do Fator de Capacidade Eólico",
                                                  "Distribuição Percentual por Regimes de Vento"],
                            horizontal_spacing=.08)
        fig.add_trace(go.Histogram(x=cf, xbins=dict(start=0, end=1, size=.025), marker=dict(
            color=AMARELO, line=dict(color=CASTANHO, width=.5)), opacity=.8), 1, 1)
        fig.add_trace(go.Bar(x=pct.index.astype(str), y=pct.values, marker=dict(
            color=["#D8D1C2", "#B9B2A3", "#C9822B", AMARELO], line=dict(color=CASTANHO, width=.5)),
            text=[num(v, 1) + " %" for v in pct.values], textposition="outside"), 1, 2)
        fig.update_xaxes(title="Fator de Capacidade [0, 1]", row=1, col=1)
        fig.update_yaxes(title="Frequência (horas)", row=1, col=1)
        fig.update_yaxes(title="Percentagem (%)", range=[0, pct.max() * 1.15], row=1, col=2)
        mostrar(nb(fig, "Distribuição e regimes de vento", 400, False))
        notas([f"{num(pct.iloc[0], 1)} % das horas em calmaria (fator de capacidade nulo)."])
    with abas[1]:
        o = np.sort(cf.values)[::-1]
        fig = go.Figure(go.Scatter(x=np.arange(1, len(o) + 1), y=o, mode="lines", fill="tozeroy",
                                   line=dict(color=AMBAR, width=1.5), fillcolor="rgba(217,160,0,.18)",
                                   showlegend=False))
        fig.add_hline(y=cf.mean(), line=dict(color=CASTANHO, dash="dash"),
                      annotation_text=f"Média anual ({cf.mean():.3f})", annotation_position="top right")
        fig.update_xaxes(title="Horas ordenadas de forma decrescente (h)")
        fig.update_yaxes(title="Fator de Capacidade [0, 1]")
        mostrar(nb(fig, "Curva de Duração de Carga Eólica (Wind Duration Curve)", 380, False))
    with abas[2]:
        ramp = cf.diff().dropna()
        bloco = cf.iloc[2400:2640]
        fig = make_subplots(1, 2, subplot_titles=["Distribuição das Variações Horárias (ΔCF)",
                                                  "Exemplo de 10 dias com Alta Dinâmica Eólica"],
                            horizontal_spacing=.08)
        fig.add_trace(go.Histogram(x=ramp, xbins=dict(size=.05), marker=dict(
            color="#5E5A50", line=dict(color=CASTANHO, width=.4)), opacity=.7), 1, 1)
        fig.add_trace(go.Scatter(x=bloco.index, y=bloco.values, mode="lines", line=dict(color="#5E5A50", width=1)), 1, 2)
        fig.update_xaxes(title="Variação por hora", row=1, col=1)
        fig.update_yaxes(title="Frequência", row=1, col=1)
        fig.update_xaxes(title="Data", tickformat="%d/%m", row=1, col=2)
        fig.update_yaxes(title="Fator de Capacidade", row=1, col=2)
        mostrar(nb(fig, "Taxas de rampa (variações horárias)", 400, False))
    with abas[3]:
        mm = cf.groupby(cf.index.month).mean()
        est = cf.index.month.map(ESTACAO)
        fig = make_subplots(1, 2, subplot_titles=["Fator de Capacidade Médio por Mês",
                                                  "Perfil Diário Médio por Estação do Ano"], horizontal_spacing=.08)
        fig.add_trace(go.Bar(x=list(range(1, 13)), y=mm.values, marker=dict(color=AMARELO, line=dict(
            color=CASTANHO, width=.5)), showlegend=False), 1, 1)
        for e in ORDEM_ESTACOES:
            x = cf[est == e]
            pf = x.groupby(x.index.hour).mean()
            fig.add_trace(go.Scatter(x=pf.index, y=pf.values, mode="lines", name=e,
                                     line=dict(color=NB_ESTACOES[e], width=2)), 1, 2)
        fig.update_xaxes(title="Mês", dtick=1, row=1, col=1)
        fig.update_yaxes(title="Fator de Capacidade Médio", row=1, col=1)
        fig.update_xaxes(title="Hora do Dia (0-23h)", row=1, col=2)
        fig.update_yaxes(title="Fator de Capacidade", row=1, col=2)
        mostrar(nb(fig, "Sazonalidade mensal e perfil diário por estação", 420))
        notas(["Mais produção na primavera e entre as 10h e as 17h."])
    with abas[4]:
        lags = [1, 2, 3, 6, 12, 24, 48, 72, 168]
        fig = go.Figure(go.Bar(x=[f"{l}h" for l in lags], y=[cf.autocorr(l) for l in lags],
                               marker=dict(color=AMARELO, line=dict(color=CASTANHO, width=.5))))
        fig.add_hline(y=0, line=dict(color=CASTANHO, width=.8))
        fig.update_xaxes(title="Desfasamento Temporal")
        fig.update_yaxes(title="Autocorrelação de Pearson", range=[-.1, 1.05])
        mostrar(nb(fig, "Coeficiente de Autocorrelação do Fator de Capacidade por Desfasamento (Lag)", 380, False))
        notas(["A relação com a hora anterior é forte, mas cai depressa: o vento é pouco previsível para lá de "
               "algumas horas."])


def pagina_exploratoria():
    cabecalho("Análise exploratória",
              "Os gráficos de cada tipo de energia, tal como nos notebooks da análise.")
    tipos = {"Consumo elétrico": eda_eletrico, "Consumo térmico": eda_termico, "Fotovoltaica": eda_fotovoltaica,
             "Eólica": eda_eolica, "Solar térmica": eda_solar}
    tipo = st.segmented_control("Tipo de energia", list(tipos), default="Consumo elétrico", key="tipo_energia",
                                label_visibility="collapsed") or "Consumo elétrico"
    st.write("")
    tipos[tipo]()
    rodape()


COR_MODELO = {"MLP": AMARELO, "LSTM": "#C9822B", "Persistência (hora anterior)": "#5E5A50",
              "Mesma hora do dia anterior": "#B9B2A3", "Mesma hora da semana anterior": "#D8D1C2"}
NOME_CURTO = {"Persistência (hora anterior)": "Persistência", "Mesma hora do dia anterior": "Dia anterior",
              "Mesma hora da semana anterior": "Semana anterior", "MLP": "MLP", "LSTM": "LSTM"}


@st.cache_data
def config(modelo):
    import json
    return json.loads((RES / f"abr_{modelo.lower()}_168h" / "config.json").read_text(encoding="utf-8"))


@st.cache_data
def previsoes():
    m = pd.read_csv(RES / "abr_mlp_168h" / "previsoes_teste.csv", parse_dates=["data_hora"])
    l = pd.read_csv(RES / "abr_lstm_168h" / "previsoes_teste.csv", parse_dates=["data_hora"])
    return m[["data_hora", "observado", "Persistência (hora anterior)", "Mesma hora do dia anterior",
              "Mesma hora da semana anterior", "MLP"]].merge(l[["data_hora", "LSTM"]], on="data_hora")


@st.cache_data
def divisao():
    return pd.read_csv(RES / "abr_mlp_168h" / "divisao.csv", parse_dates=["Start", "End"])


def passos(lista):
    """Cartões numerados lado a lado (etapas de um processo)."""
    for i, (col, (t, x)) in enumerate(zip(st.columns(len(lista)), lista), 1):
        col.markdown(f'<div class="passo"><div class="num">{i}</div><div class="t">{t}</div>'
                     f'<div class="x">{x}</div></div>', unsafe_allow_html=True)
    st.write("")


def subtitulo(t):
    st.markdown(f'<div class="subtitulo">{t}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- preparação
def pagina_preparacao():
    d = dados()
    cabecalho("Preparação dos dados",
              "Verificámos a qualidade das séries do consumo elétrico, tratámos os zeros e assinalámos os "
              "valores atípicos.")
    st.markdown('<div class="seccao">Da análise à escolha</div>', unsafe_allow_html=True)
    linhas = [[n, "<b>escolhido</b>" if ESCOLHA[n][0] else "não seguiu", ESCOLHA[n][1]] for n, *_ in CONJUNTOS]
    tabela_html(["Conjunto", "Decisão", "Porquê"], linhas, destaque=0)
    st.write("")
    st.markdown('<div class="objetivo"><b>Porquê o ABR?</b> Entre os três edifícios, é o que mais consome, tem os '
                'dois anos completos sem zeros nem valores em falta e o padrão diário mais claro, com a subida da '
                'manhã e o pico às 10h. A preparação foi feita para os três edifícios, mas a previsão usa o ABR.'
                '</div>', unsafe_allow_html=True)
    st.markdown('<hr class="separador">', unsafe_allow_html=True)
    st.markdown('<div class="seccao">Limpeza do consumo elétrico</div>', unsafe_allow_html=True)

    orig = d["consumo_original"]
    zeros = int((orig <= 0).sum())
    mantidos = int(d["zero_longo"].sum())
    kpis = [("0", "valores em falta"), (num(zeros), "horas a zero (só no ICSTM)"),
            (num(zeros - mantidos), "zeros interpolados (≤ 3 h)"), (num(mantidos), "zeros mantidos (> 3 h)"),
            (num(int(d["atipico"].sum())), "horas atípicas assinaladas")]
    for col, (v, r) in zip(st.columns(5), kpis):
        col.markdown(kpi(v, r), unsafe_allow_html=True)
    st.write("")

    passos([
        ("Ordenar e verificar", "Registos por ordem, de hora em hora, sem datas repetidas nem valores em falta."),
        ("Tratar os zeros", "Sequências até 3 h interpoladas. As mais longas ficam e são assinaladas, "
                            "porque podem ser paragens reais."),
        ("Assinalar atípicos", "Mais de 3 desvios padrão da média da mesma hora e dia da semana. "
                               "Assinalados, mas mantidos."),
        ("Codificar a hora", "A hora do dia passa a seno e cosseno, para as 23h ficarem perto das 0h."),
    ])

    subtitulo("Horas atípicas de cada edifício")
    e = st.segmented_control("Edifício", ["ABR", "C", "ICSTM"], default="ABR", key="edif_prep",
                             label_visibility="collapsed") or "ABR"
    x = d[d["edificio"] == e]
    a = x[x["atipico"]]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=x["data_hora"], y=x["consumo"], name="Consumo", mode="lines",
                               line=dict(color="#7A7365", width=1), hovertemplate="%{y:.1f} kWh"))
    fig.add_trace(go.Scattergl(x=a["data_hora"], y=a["consumo"], name=f"Hora atípica ({len(a)})", mode="markers",
                               marker=dict(color=AMARELO, size=7, line=dict(color=CASTANHO, width=1)),
                               hovertemplate="%{y:.1f} kWh"))
    fig.update_xaxes(tickformat="%m/%Y")
    fig.update_yaxes(title="kWh")
    st.plotly_chart(estilo(fig, 360), width="stretch")

    esq, dir_ = st.columns([1.3, 1], gap="large")
    with esq:
        subtitulo(f"Horas atípicas por mês ({e})")
        fig = go.Figure()
        for ano, cor in NB_ANOS.items():
            n = a[a["data_hora"].dt.year == ano].groupby(a["data_hora"].dt.month).size()
            n = n.reindex(range(1, 13), fill_value=0)
            fig.add_trace(go.Bar(x=MESES, y=n.to_numpy(), name=str(ano), marker_color=cor,
                                 hovertemplate="%{y} horas"))
        fig.update_yaxes(title="Horas")
        fig.update_layout(barmode="group", bargap=.25)
        st.plotly_chart(estilo(fig, 320), width="stretch")
    with dir_:
        subtitulo("Resumo por edifício e ano")
        t = d.assign(ano=d["data_hora"].dt.year).groupby(["edificio", "ano"]).agg(
            zeros=("consumo_original", lambda s: int((s <= 0).sum())),
            mantidos=("zero_longo", "sum"), atipicos=("atipico", "sum")).reset_index()
        t["interpolados"] = t["zeros"] - t["mantidos"]
        t["pct"] = 100 * t["atipicos"] / 8760
        tabela = pd.DataFrame({
            "Edifício": t["edificio"] + " " + t["ano"].astype(str), "Zeros": t["zeros"],
            "Interpolados": t["interpolados"], "Mantidos": t["mantidos"],
            "Atípicas": t["atipicos"], "%": t["pct"].map(lambda v: num(v, 1))})
        st.dataframe(tabela, hide_index=True, width="stretch")
        st.markdown(f'<p class="nota">O ABR, o edifício usado na previsão, não tem zeros nem valores em falta: '
                    f'só precisou de ter as {int(d[d["edificio"] == "ABR"]["atipico"].sum())} horas atípicas '
                    'assinaladas. Interpolados: zeros até 3 h; mantidos: zeros mais longos.</p>', unsafe_allow_html=True)

    rodape()


# ---------------------------------------------------------------- problema
def pagina_problema():
    cabecalho("Definição do problema",
              "Prever o consumo elétrico do ABR na hora seguinte (t+1) a partir da última semana de consumo "
              "e da hora do dia.")
    for col, (v, r) in zip(st.columns(5), [
            ("t + 1", "alvo: consumo do ABR na hora seguinte"), ("168 h", "janela de entrada (1 semana)"),
            ("sin · cos", "hora do dia codificada"), (num(17184), "amostras válidas"),
            ("70 / 15 / 15", "treino / validação / teste (cronológico)")]):
        col.markdown(kpi(v, r), unsafe_allow_html=True)
    st.write("")

    d = dados()
    s = d[d["edificio"] == "ABR"].set_index("data_hora")["consumo"]

    subtitulo("Um exemplo: a janela de entrada e o alvo")
    alvos = ["2020-10-14 08:00", "2020-11-25 10:00", "2020-12-08 03:00", "2020-10-28 09:00"]
    nomes = {"2020-10-14 08:00": "Subida da manhã (14/10, 8h)", "2020-11-25 10:00": "Pico do dia (25/11, 10h)",
             "2020-12-08 03:00": "Madrugada (08/12, 3h)", "2020-10-28 09:00": "Dia atípico (28/10, 9h)"}
    escolha = st.segmented_control("Exemplo", list(nomes.values()), default=nomes[alvos[0]], key="exemplo",
                                   label_visibility="collapsed") or nomes[alvos[0]]
    t_alvo = pd.Timestamp([k for k, v in nomes.items() if v == escolha][0])
    t_atual = t_alvo - pd.Timedelta(hours=1)
    janela = s.loc[t_atual - pd.Timedelta(hours=167): t_atual]
    fig = go.Figure()
    fig.add_vrect(x0=janela.index[0], x1=janela.index[-1], fillcolor=AMARELO, opacity=.08, line_width=0)
    fig.add_trace(go.Scatter(x=janela.index, y=janela.values, name="Últimas 168 h (entrada)", mode="lines",
                             line=dict(color="#5E5A50", width=1.6), hovertemplate="%{y:.1f} kWh"))
    fig.add_trace(go.Scatter(x=[t_alvo], y=[s.get(t_alvo)], name="Consumo real em t+1", mode="markers",
                             marker=dict(color=CASTANHO, size=13, symbol="circle-open", line=dict(width=3)),
                             hovertemplate="%{y:.1f} kWh"))
    fig.update_xaxes(tickformat="%d/%m %Hh")
    fig.update_yaxes(title="kWh")
    st.plotly_chart(estilo(fig, 360), width="stretch")

    esq, dir_ = st.columns([1.5, 1], gap="large")
    with esq:
        subtitulo("Divisão cronológica dos dados")
        dv = divisao()
        zonas = {"Train": ("Treino", "#E9E4D8"), "Validation": ("Validação", "#F6D98A"), "Test": ("Teste", AMARELO)}
        seg = s.loc[dv["Start"].min(): dv["End"].max()].resample("D").mean()
        fig = go.Figure()
        for _, r in dv.iterrows():
            nome, cor = zonas[r["Split"]]
            fig.add_vrect(x0=r["Start"], x1=r["End"], fillcolor=cor, opacity=.55, line_width=0, layer="below",
                          annotation_text=f"<b>{nome}</b>",
                          annotation_position="top left", annotation_font=dict(color=CASTANHO, size=12))
        fig.add_trace(go.Scatter(x=seg.index, y=seg.values, mode="lines", line=dict(color=CASTANHO, width=1.5),
                                 name="Consumo do ABR", hovertemplate="%{y:.1f} kWh"))
        fig.update_xaxes(tickformat="%m/%Y")
        fig.update_yaxes(title="kWh por hora (média do dia)", range=[0, seg.max() * 1.3])
        fig.update_layout(showlegend=False)
        st.markdown('<p class="nota">' + " · ".join(f"{zonas[r['Split']][0]}: {num(r['Rows'])} amostras"
                                                     for _, r in dv.iterrows()) + "</p>", unsafe_allow_html=True)
        st.plotly_chart(estilo(fig, 320), width="stretch")
    with dir_:
        subtitulo("O que entra em cada modelo")
        st.markdown(f"""
        <div class="edif escolhido"><div class="nome">MLP</div>
          <div class="linha"><span>Entrada</span><span>vetor de 170 valores</span></div>
          <div class="linha"><span>Composição</span><span>168 consumos + sin e cos da hora t+1</span></div></div>
        <div style="height:.8rem"></div>
        <div class="edif"><div class="nome">LSTM</div>
          <div class="linha"><span>Entrada</span><span>sequência de 168 passos × 3</span></div>
          <div class="linha"><span>Cada passo</span><span>consumo + sin e cos da sua hora</span></div>
          <div class="linha"><span>No fim</span><span>junta sin e cos da hora t+1</span></div></div>
        """, unsafe_allow_html=True)
        st.markdown('<p class="nota">A divisão é feita pela data do alvo, sem baralhar, para o modelo nunca ver o '
                    'futuro. As janelas que atravessam o 29 de fevereiro são descartadas.</p>', unsafe_allow_html=True)
    rodape()


# ---------------------------------------------------------------- modelos e resultados
def pagina_modelos():
    cabecalho("Modelos",
              "Dois modelos de aprendizagem profunda, um MLP e uma LSTM, treinados para prever o consumo do ABR "
              "na hora seguinte. Os resultados no teste estão no protótipo.")

    cm, cl = config("MLP"), config("LSTM")
    a, b = st.columns(2, gap="large")
    for col, nome, cf, desc, entrada in [
            (a, "MLP", cm, f"camadas densas {' → '.join(map(str, cm['configuracao']['camadas']))} · dropout "
                           f"{num(cm['configuracao']['dropout'], 1)}",
             "vetor de 170 valores: 168 consumos + sin e cos da hora t+1"),
            (b, "LSTM", cl, f"{cl['configuracao']['camadas']} camadas × {cl['configuracao']['unidades']} unidades · "
                            f"dropout {num(cl['configuracao']['dropout'], 1)}",
             "168 passos × 3 (consumo + sin e cos da hora); sin e cos de t+1 no fim")]:
        cfg = cf["configuracao"]
        col.markdown(f"""
        <div class="edif">
          <div class="nome">{nome}</div>
          <div class="linha"><span>Entrada</span><span>{entrada}</span></div>
          <div class="linha"><span>Arquitetura</span><span>{desc}</span></div>
          <div class="linha"><span>Taxa de aprendizagem</span><span>{cfg['lr']:g}</span></div>
          <div class="linha"><span>Weight decay</span><span>{cfg['weight_decay']:g}</span></div>
          <div class="linha"><span>Parâmetros treináveis</span><span>{num(cf['parametros_treinaveis'])}</span></div>
          <div class="linha"><span>Épocas do modelo final</span><span>{cf['epocas_modelo_final']}</span></div>
        </div>""", unsafe_allow_html=True)
    st.write("")

    subtitulo("Como treinámos")
    passos([
        ("Procura", "4 configurações por modelo, cada uma com 3 sementes, escolhida pelo MAE de validação."),
        ("Paragem antecipada", "Adam, perda MSE e lotes de 64; para quando a validação não melhora em 10 épocas."),
        ("Reajuste", "Volta a treinar com treino + validação durante o número de épocas escolhido."),
        ("Teste", "Avaliado uma só vez, com 5 sementes (42, 1, 2, 3 e 4)."),
    ])

    subtitulo("Procura de hiperparâmetros (validação)")
    val = pd.read_csv(RES / "abr_mlp_168h" / "comparacao_validacao.csv").set_index("Model")
    pers_val = val.loc["Persistência (hora anterior)", "MAE"]
    cols = st.columns(2, gap="large")
    for col, nome, cf in [(cols[0], "MLP", cm), (cols[1], "LSTM", cl)]:
        pr = pd.read_csv(RES / f"procura_{nome.lower()}_abr_168h.csv").sort_values("val_MAE_media")
        escolhida = pr.iloc[0]["configuracao"]
        cores = [AMARELO if c == escolhida else "#B9B2A3" for c in pr["configuracao"]]
        fig = go.Figure(go.Scatter(
            y=pr["configuracao"], x=pr["val_MAE_media"], mode="markers+text",
            marker=dict(color=cores, size=14, line=dict(color=CASTANHO, width=1)),
            error_x=dict(type="data", array=pr["val_MAE_dp"], color="#8A8170", thickness=1.5, width=5),
            text=[f"{num(v, 2)}" for v in pr["val_MAE_media"]], textposition="top center",
            hovertemplate="%{x:.2f} ± %{error_x.array:.2f} kWh"))
        fig.add_vline(x=pers_val, line=dict(color=CASTANHO, dash="dot", width=1.5),
                      annotation_text=f"persistência ({num(pers_val, 2)})", annotation_position="bottom right")
        lo = (pr["val_MAE_media"] - pr["val_MAE_dp"]).min()
        hi = max((pr["val_MAE_media"] + pr["val_MAE_dp"]).max(), pers_val)
        fig.update_xaxes(title="MAE de validação (kWh)", range=[lo - .15, hi + .35], showgrid=True, gridcolor="#ECE5D3")
        fig.update_yaxes(range=[len(pr) - .5, -.8])
        fig.update_layout(showlegend=False, hovermode="closest", title=dict(text=nome, x=0, font=dict(size=15)))
        col.plotly_chart(estilo(fig, 300), width="stretch")
    st.markdown('<p class="nota">Média e desvio padrão de 3 sementes. A amarelo, a configuração escolhida; a linha tracejada é a persistência na validação.</p>',
                unsafe_allow_html=True)

    subtitulo("Curvas de aprendizagem (configuração escolhida, melhor semente: 42)")
    cols = st.columns(2, gap="large")
    for col, nome in [(cols[0], "MLP"), (cols[1], "LSTM")]:
        h = pd.read_csv(RES / f"abr_{nome.lower()}_168h" / "historico_treino.csv")
        melhor = int(h["validacao"].idxmin())
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h["epoca"] + 1, y=h["treino"], name="Treino", mode="lines+markers",
                                 line=dict(color="#B9B2A3", width=2), hovertemplate="%{y:.4f}"))
        fig.add_trace(go.Scatter(x=h["epoca"] + 1, y=h["validacao"], name="Validação", mode="lines+markers",
                                 line=dict(color=AMARELO, width=2.5), hovertemplate="%{y:.4f}"))
        fig.add_vline(x=melhor + 1, line=dict(color=CASTANHO, dash="dot", width=1.2),
                      annotation_text=f"melhor época ({melhor + 1})", annotation_position="top right")
        fig.update_xaxes(title="Época", dtick=2)
        fig.update_yaxes(title="MSE (normalizado)", rangemode="tozero")
        fig.update_layout(title=dict(text=nome, x=0, font=dict(size=15)))
        col.plotly_chart(estilo(fig, 300), width="stretch")
    st.markdown('<p class="nota">O treino para 10 épocas depois da melhor época de validação (paragem antecipada).</p>',
                unsafe_allow_html=True)

    st.write("")
    _, meio, _ = st.columns([1, 1.2, 1])
    with meio:
        st.link_button("Ver os resultados no protótipo", PROTOTIPO_URL, type="primary",
                       icon=":material/open_in_new:", width="stretch")
    rodape()


# ---------------------------------------------------------------- estrutura
st.navigation([
    st.Page(pagina_inicio, title="Início", icon=":material/home:", default=True),
    st.Page(pagina_dados, title="Os dados", icon=":material/database:", url_path="dados"),
    st.Page(pagina_exploratoria, title="Análise exploratória", icon=":material/insights:", url_path="exploratoria"),
    st.Page(pagina_preparacao, title="Preparação", icon=":material/cleaning_services:", url_path="preparacao"),
    st.Page(pagina_problema, title="O problema", icon=":material/target:", url_path="problema"),
    st.Page(pagina_modelos, title="Modelos", icon=":material/trending_up:", url_path="modelos"),
], position="top").run()