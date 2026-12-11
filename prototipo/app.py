"""Protótipo: previsão do consumo horário de eletricidade (t+1) em edifícios universitários.

Correr:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import avaliacao as av
import dados
import modelos

st.set_page_config(page_title="Previsão do consumo energético", page_icon="⚡", layout="wide")

COR_OBS, COR_ERRO = "#1f3b73", "#d62728"
CORES_MODELOS = ["#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
CORES_BASE = ["#7f7f7f", "#aaaaaa", "#cccccc"]
REALCE = "color: #0b3d1e; background-color: #bfe8c9; font-weight: 600"   # legível em tema claro e escuro


# ----------------------------------------------------------------------------- dados em cache
@st.cache_resource
def _modelos():
    return modelos.descobrir_modelos()


@st.cache_data
def _serie(edificio):
    return dados.carregar_serie(edificio)


@st.cache_data
def _amostras(edificio, L):
    return dados.construir_amostras(_serie(edificio), L=L, H=1)


@st.cache_data
def _previsoes(modelo_id, edificio):
    m = _modelos()[modelo_id]
    am = _amostras(edificio, m.lookback)
    return m.prever(am["X_hist"], am["X_cal"])


def _fmt(x, d=2):
    return f"{x:,.{d}f}".replace(",", " ")


# ----------------------------------------------------------------------------- barra lateral
todos = _modelos()
edificios = dados.edificios_disponiveis()
splits = dados.carregar_splits()

st.sidebar.header("1. Dados")
edificio = st.sidebar.selectbox("Edifício (ficheiro de consumo elétrico)", edificios)
n_mod = sum(m.edificio == edificio for m in todos.values())
st.sidebar.caption(f"{n_mod} modelo(s) treinado(s) para este edifício · ficheiro `dados/electrical_demand.csv` · "
                   "2019–2020 · resolução horária · kWh/h")

st.sidebar.header("2. Modelo")
disponiveis = {i: m for i, m in todos.items() if m.edificio == edificio}
if not disponiveis:
    st.sidebar.warning("Ainda não há modelo treinado para este edifício. Só são mostradas as referências (baselines).")
escolhidos = st.sidebar.multiselect("Modelos a aplicar", list(disponiveis), default=list(disponiveis),
                                    format_func=lambda i: disponiveis[i].nome)
mostrar_base = st.sidebar.multiselect("Referências (baselines)", list(av.BASELINES), default=[list(av.BASELINES)[0]])

st.sidebar.header("3. Período")
opcoes_periodo = {"Teste (avaliação final)": "Test", "Validação": "Validation", "Treino": "Train", "Personalizado": None}
periodo = st.sidebar.radio("Período a analisar", list(opcoes_periodo))
if periodo in ("Treino", "Validação"):
    st.sidebar.caption("Os modelos finais foram treinados com treino + validação, por isso estes períodos "
                       "não medem generalização. Usa o Teste para avaliar.")

# ----------------------------------------------------------------------------- amostras e previsões
L = max([todos[i].lookback for i in escolhidos], default=168)
am = _amostras(edificio, L)
t_all = pd.DatetimeIndex(am["t_alvo"])
y_all = am["y"]

if opcoes_periodo[periodo] is not None:
    mask = dados.mascara_split(t_all, splits, opcoes_periodo[periodo])
else:
    ini = st.sidebar.date_input("De", t_all[0].date(), min_value=t_all[0].date(), max_value=t_all[-1].date())
    fim = st.sidebar.date_input("Até", t_all[-1].date(), min_value=t_all[0].date(), max_value=t_all[-1].date())
    mask = np.asarray((t_all >= pd.Timestamp(ini)) & (t_all < pd.Timestamp(fim) + pd.Timedelta(days=1)))

if mask.sum() < 24:
    st.error("Período demasiado curto. Escolhe pelo menos um dia.")
    st.stop()

t, y, Xh = t_all[mask], y_all[mask], am["X_hist"][mask]
prev = {}
for i in escolhidos:
    m = todos[i]
    if m.lookback != L:  # janelas diferentes: alinhar pelas amostras de cada modelo
        am_m = _amostras(edificio, m.lookback)
        s = pd.Series(_previsoes(i, edificio), index=pd.DatetimeIndex(am_m["t_alvo"]))
        prev[m.nome] = s.reindex(t).to_numpy()
    else:
        prev[m.nome] = _previsoes(i, edificio)[mask]
base_all = av.previsoes_baseline(Xh)
prev_base = {k: base_all[k] for k in mostrar_base}
todas_prev = {**prev, **prev_base}

# limiar de pico = P90 do consumo de treino + validação (o mesmo de treino/src/treinar.py), sem usar o teste
tv_mask = dados.mascara_split(t_all, splits, "Train") | dados.mascara_split(t_all, splits, "Validation")
limiar_pico = float(np.quantile(y_all[tv_mask], 0.90))

# ----------------------------------------------------------------------------- cabeçalho
st.title("Previsão do consumo elétrico na hora seguinte")
st.caption(f"Edifício **{edificio}** · {periodo.lower()}: {t[0]:%d/%m/%Y %H:%M} → {t[-1]:%d/%m/%Y %H:%M} "
           f"({len(t)} horas). Cada previsão usa apenas o consumo até à hora anterior e a hora do dia a prever.")

# ----------------------------------------------------------------------------- previsão da hora seguinte
st.subheader("Previsão para a hora seguinte")
if not escolhidos:
    st.info("Escolhe um modelo na barra lateral para ver a previsão.")
else:
    serie = _serie(edificio)
    c1, c2 = st.columns([3, 2])
    with c1:
        ultimo = st.checkbox("Prever a hora a seguir ao fim dos dados (sem valor observado para comparar)", value=False)
        if ultimo:
            t_agora = serie.index[-1]
        else:
            lim_ini, lim_fim = (t[0] - pd.Timedelta(hours=1)).to_pydatetime(), (t[-1] - pd.Timedelta(hours=1)).to_pydatetime()
            t_agora = pd.Timestamp(st.slider("Instante atual t (a hora t acabou de ser medida)", min_value=lim_ini,
                                             max_value=lim_fim, value=lim_ini + pd.Timedelta(hours=int((lim_fim - lim_ini) / pd.Timedelta(hours=1)) // 2).to_pytimedelta(),
                                             step=pd.Timedelta(hours=1).to_pytimedelta(), format="DD/MM/YYYY HH:mm")).floor("h")
    with c2:
        modelo_inst = st.selectbox("Modelo", escolhidos, format_func=lambda i: todos[i].nome)
    m = todos[modelo_inst]
    try:
        xh, xc, t_prev = dados.janela_ate(serie, t_agora, m.lookback)
        y_hat = float(m.prever(xh, xc)[0])
        obs_prox = serie.get(t_prev, np.nan)
        cols = st.columns(4)
        cols[0].metric(f"Consumo observado em t ({t_agora:%H:%M})", f"{_fmt(xh[0, -1])} kWh")
        cols[1].metric(f"Previsão para {t_prev:%d/%m %H:%M}", f"{_fmt(y_hat)} kWh",
                       delta=f"{_fmt(y_hat - xh[0, -1])} vs. última hora", delta_color="off")
        if np.isnan(obs_prox):
            cols[2].metric("Observado em t+1", "n/d")
            cols[3].metric("Erro", "n/d")
        else:
            cols[2].metric("Observado em t+1", f"{_fmt(obs_prox)} kWh")
            cols[3].metric("Erro (previsto − observado)", f"{_fmt(y_hat - obs_prox)} kWh",
                           delta="sobrestimação" if y_hat > obs_prox else "subestimação", delta_color="off")
        hist = serie.loc[t_agora - pd.Timedelta(hours=71): t_agora]
        f = go.Figure()
        f.add_scatter(x=hist.index, y=hist.values, name="Observado", line=dict(color=COR_OBS))
        if not np.isnan(obs_prox):
            f.add_scatter(x=[t_prev], y=[obs_prox], name="Observado t+1", mode="markers",
                          marker=dict(color=COR_OBS, size=11, symbol="circle-open", line=dict(width=2)))
        f.add_scatter(x=[t_prev], y=[y_hat], name=f"Previsão ({m.nome})", mode="markers",
                      marker=dict(color=CORES_MODELOS[0], size=12, symbol="diamond"))
        f.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="kWh/h",
                        legend=dict(orientation="h", y=1.15))
        st.plotly_chart(f)
    except ValueError as e:
        st.warning(f"Não foi possível prever neste instante: {e}")

# ----------------------------------------------------------------------------- separadores
if not todas_prev:
    st.stop()
aba1, aba2, aba3 = st.tabs(["📈 Observado vs. previsto", "📊 Métricas", "🔎 Análise de erros"])

# modelo principal para a análise de erros
principal = next(iter(prev), None)

with aba1:
    f = go.Figure()
    f.add_scatter(x=t, y=y, name="Observado", line=dict(color=COR_OBS, width=1.6))
    for (nome, p), cor in zip(prev.items(), CORES_MODELOS):
        f.add_scatter(x=t, y=p, name=nome, line=dict(color=cor, width=1.2))
    for (nome, p), cor in zip(prev_base.items(), CORES_BASE):
        f.add_scatter(x=t, y=p, name=nome, line=dict(color=cor, width=1, dash="dot"), visible="legendonly")
    f.add_hline(y=limiar_pico, line=dict(color="orange", dash="dot"),
                annotation_text=f"limiar de pico ({_fmt(limiar_pico, 1)} kWh, P90 de treino + validação)")
    f.update_layout(height=480, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Consumo (kWh/h)", hovermode="x unified",
                    legend=dict(orientation="h", y=1.08), xaxis=dict(rangeslider=dict(visible=True)))
    if principal:
        e = av.tabela_erros(t, y, prev[principal])
    st.plotly_chart(f)
    st.caption("Usa a barra inferior ou arrasta no gráfico para fazer zoom. As referências estão na legenda (clica para mostrar).")

with aba2:
    st.markdown("**Desempenho em kWh** (menor é melhor em MAE e RMSE; maior é melhor em R²). "
                "As referências usam apenas informação disponível em t.")
    tab = av.tabela_metricas(y, {**prev, **{k: v for k, v in base_all.items()}}, limiar_pico)
    st.dataframe(tab.style.format({c: "{:.3f}" for c in tab.columns if c != "Modelo"}).highlight_min(
        subset=["MAE (kWh)", "RMSE (kWh)"], props=REALCE).highlight_max(subset=["R²"], props=REALCE),
        hide_index=True)
    ref = tab[tab["Modelo"] == "Persistência (hora anterior)"].iloc[0]
    for nome in prev:
        r = tab[tab["Modelo"] == nome].iloc[0]
        dm, dr = 100 * (r["MAE (kWh)"] / ref["MAE (kWh)"] - 1), 100 * (r["RMSE (kWh)"] / ref["RMSE (kWh)"] - 1)
        msg = f"**{nome}** vs. persistência: MAE {dm:+.1f}% · RMSE {dr:+.1f}% · R² {r['R²'] - ref['R²']:+.3f}."
        if dm < 0 and dr < 0:
            st.success(msg + " Melhora a persistência no erro médio (MAE) e nos erros grandes (RMSE).")
        elif dm < 0:
            st.info(msg + " Melhora o erro médio (MAE), mas não os erros grandes (RMSE).")
        elif dr < 0:
            st.info(msg + " Melhora os erros grandes (RMSE), mas não o erro médio (MAE).")
        else:
            st.warning(msg + " Não melhora a persistência neste período.")
    f = go.Figure()
    for met in ["MAE (kWh)", "RMSE (kWh)"]:
        f.add_bar(x=tab["Modelo"], y=tab[met], name=met)
    f.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="kWh")
    st.plotly_chart(f)

with aba3:
    if not principal:
        st.info("Escolhe um modelo para analisar os seus erros.")
    else:
        nome_a = st.selectbox("Modelo analisado", list(prev)) if len(prev) > 1 else principal
        e = av.tabela_erros(t, y, prev[nome_a])
        pad = float(np.percentile(e["erro_abs"], 99))
        c1, c2, c3 = st.columns(3)
        limiar = c1.number_input("Limiar de erro elevado (kWh)", 0.5, float(e["erro_abs"].max()), round(pad, 1), step=0.5,
                                 help="Por omissão, o percentil 99 do erro absoluto no período (as 1 % de horas com maior erro). Baixa o valor para ver mais horas.")
        c2.metric("Horas acima do limiar", f"{int((e['erro_abs'] >= limiar).sum())} ({100 * (e['erro_abs'] >= limiar).mean():.1f}%)")
        c3.metric("Subestimação / sobrestimação", f"{100 * (e['erro'] < 0).mean():.0f}% / {100 * (e['erro'] > 0).mean():.0f}%")

        f = go.Figure()
        f.add_scatter(x=e["data_hora"], y=e["observado"], name="Observado", line=dict(color=COR_OBS, width=1.2))
        f.add_scatter(x=e["data_hora"], y=e["previsto"], name=nome_a, line=dict(color=CORES_MODELOS[0], width=1))
        alto = e[e["erro_abs"] >= limiar]
        f.add_scatter(x=alto["data_hora"], y=alto["observado"], mode="markers", name="Erro elevado",
                      marker=dict(color=COR_ERRO, size=6), customdata=alto["erro"],
                      hovertemplate="%{x}<br>observado %{y:.1f} kWh<br>erro %{customdata:.1f} kWh<extra></extra>")
        f.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="kWh/h",
                        legend=dict(orientation="h", y=1.1), xaxis=dict(rangeslider=dict(visible=True)))
        st.plotly_chart(f)

        st.markdown("**Períodos com erro elevado** (horas consecutivas, tolerância de 2 h entre elas)")
        ep = av.episodios_erro(e, limiar)
        st.dataframe(ep.style.format({"Erro máx. (kWh)": "{:+.1f}", "Erro médio (kWh)": "{:+.1f}", "Observado máx. (kWh)": "{:.1f}"}),
                     hide_index=True)

        g1, g2 = st.columns(2)
        eh = av.erro_por_hora(e)
        fh = go.Figure()
        fh.add_bar(x=eh["hora"], y=eh["MAE"], name="MAE")
        fh.add_bar(x=eh["hora"], y=eh["Viés"], name="Viés (com sinal)")
        fh.update_layout(barmode="group", height=320, title="Erro por hora do dia", xaxis_title="Hora (t+1)",
                         yaxis_title="kWh", margin=dict(l=10, r=10, t=40, b=10))
        g1.plotly_chart(fh)
        fd = go.Figure(go.Histogram(x=e["erro"], nbinsx=60, marker_color="#4c78a8"))
        fd.add_vline(x=0, line=dict(color="red", dash="dash"))
        fd.update_layout(height=320, title="Distribuição do erro (previsto − observado)", xaxis_title="kWh",
                         yaxis_title="Horas", margin=dict(l=10, r=10, t=40, b=10))
        g2.plotly_chart(fd)

        pk = e["observado"] >= limiar_pico
        if pk.any():
            st.markdown(f"**Picos de consumo** (≥ {_fmt(limiar_pico, 1)} kWh, percentil 90 de treino + validação): {int(pk.sum())} horas · "
                        f"MAE nos picos {_fmt(e.loc[pk, 'erro_abs'].mean())} kWh · "
                        f"{100 * (e.loc[pk, 'erro'] < 0).mean():.0f}% subestimados.")
        st.caption("Limitação: o dataset não tem ocupação, horários nem meteorologia. O modelo prevê o consumo, mas não explica as suas causas. "
                   "Os maiores erros costumam surgir nas subidas bruscas da manhã, que o histórico não antecipa.")
