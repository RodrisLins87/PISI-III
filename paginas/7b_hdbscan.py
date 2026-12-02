import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.graficos import (AZUL, LARANJA, TINTA_2, barras_agrupadas, dec, estilizar,
                            mostrar, num, pct)

RES = Path(__file__).resolve().parent.parent / "ml" / "resultados"
CORES = ["#2a78d6", "#eb6834", "#2b7f76", "#8e5ea2", "#c9a227", "#7f8c8d"]
COR_RUIDO = "#b5b4ab"

st.title("PCA, KMeans (k = 7) e HDBSCAN")

if not (RES / "pp1_meta.json").exists():
    st.warning("Resultados não encontrados. Rode `python ml/pp1_hdbscan.py` na pasta do dashboard.")
    st.stop()

meta = json.load(open(RES / "pp1_meta.json", encoding="utf-8"))
pcav = pd.read_csv(RES / "pp1_pca_variancia.csv")
cargas = pd.read_csv(RES / "pp1_pca_cargas.csv")
kmg = pd.read_csv(RES / "pp1_kmeans_grupos.csv")
resumo = pd.read_csv(RES / "pp1_hdbscan_resumo.csv")
hg = pd.read_csv(RES / "pp1_hdbscan_grupos.csv")
proj = pd.read_csv(RES / "pp1_projecao.csv")


def _d(v, casas: int = 1) -> str:
    return "—" if v is None or pd.isna(v) else dec(v, casas)


def _p(v, casas: int = 1) -> str:
    return "—" if v is None or pd.isna(v) else pct(v, casas)


st.markdown(
    "Esta página compara duas famílias de agrupamento sobre os mesmos pacientes e as mesmas "
    f"{meta['n_variaveis']} variáveis padronizadas (**uma linha por paciente**): o **KMeans**, que obriga "
    "todo paciente a entrar em algum grupo, e o **HDBSCAN**, que procura regiões densas e deixa de fora "
    "quem não pertence a nenhuma. Antes, o **PCA** resume as variáveis em poucas dimensões.")

st.info("Os **filtros da barra lateral não se aplicam a esta página**: o cálculo usa todos os pacientes da base.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pacientes agrupados", num(meta["pacientes"]))
c2.metric("Variáveis", num(meta["n_variaveis"]))
c3.metric(f"Componentes p/ {pct(meta['limiar_variancia'] * 100, 0)} da variância", num(meta["n_componentes"]))
c4.metric("Taxa geral de falta", pct(meta["taxa_geral"]))

st.subheader("1. PCA: quanta informação cada componente guarda")
f = go.Figure()
f.add_trace(go.Bar(x=pcav["componente"], y=pcav["variancia"], name="Por componente",
                   marker_color=AZUL, marker_cornerradius=4,
                   hovertemplate="%{x}<br>Variância: %{y:.1f}%<extra></extra>"))
f.add_trace(go.Scatter(x=pcav["componente"], y=pcav["acumulada"], name="Acumulada",
                       mode="lines+markers", line=dict(color=LARANJA),
                       hovertemplate="%{x}<br>Acumulada: %{y:.1f}%<extra></extra>"))
f.add_hline(y=meta["limiar_variancia"] * 100, line_dash="dot", line_color=TINTA_2,
            annotation_text=f"limiar ({pct(meta['limiar_variancia'] * 100, 0)})",
            annotation_position="bottom right")
estilizar(f, titulo_y="Variância explicada (%)", altura=360)
f.update_xaxes(type="category")
mostrar(f)
st.caption(
    "**Como ler:** cada barra azul é a parte da variação dos dados que aquele componente captura; a linha "
    "laranja soma as barras. Procure o ponto em que a linha cruza o limiar tracejado: dali em diante, "
    "componentes extras acrescentam pouco. "
    f"Aqui, **{meta['n_componentes']} componentes** guardam {_p(meta['variancia_acumulada_n'])} da variância "
    f"(CP1 sozinho: {_p(meta['variancia_cp1'])}). Como quase todas as variáveis são 0/1, a variância "
    "costuma ficar espalhada em muitos componentes, e o PCA comprime pouco.")
with st.expander("Ver o peso de cada variável em cada componente (cargas)"):
    tabc = cargas.copy()
    for col in tabc.columns[1:]:
        tabc[col] = tabc[col].map(lambda v: _d(v, 2))
    tabc = tabc.rename(columns={"variavel": "Variável"})
    st.dataframe(tabc, hide_index=True)
    st.caption("Cada coluna é um componente. Pesos de sinal igual e valor alto (em módulo) indicam variáveis "
               "que \"andam juntas\" naquele componente; é assim que se dá significado a CP1 e CP2.")

st.subheader(f"2. KMeans (k = {meta['k']}): com e sem PCA")
c1, c2, c3 = st.columns(3)
c1.metric("ARI entre as duas partições", _d(meta["kmeans_ari_sem_vs_com_pca"], 2),
          help="1 = mesmos grupos; 0 = sem relação. Compara o KMeans nas variáveis originais "
               f"com o KMeans nos {meta['n_componentes']} primeiros componentes.")
c2.metric("Silhueta sem PCA", _d(meta["kmeans_silhueta_sem_pca"], 2),
          help=f"Calculada numa amostra de {num(meta['amostra_silhueta'])} pacientes.")
c3.metric("Silhueta com PCA", _d(meta["kmeans_silhueta_com_pca"], 2),
          help="Calculada no espaço reduzido. Não é totalmente comparável à da esquerda: "
               "as distâncias são medidas em espaços diferentes.")

tk = kmg.copy()
tk["grupo"] = tk["rotulo"]
tk = tk.rename(columns={"taxa_falta": "taxa"})
barras = barras_agrupadas(tk, x="grupo", grupo="variante", ordem_grupo=["Sem PCA", "Com PCA"],
                          titulo_x="Grupo (G1 = maior)")
estilizar(barras, altura=400)
barras.update_xaxes(title_text="Grupo (G1 = maior)", type="category")
mostrar(barras, tk[["grupo", "variante", "pacientes", "consultas", "faltas", "taxa"]])
st.caption(
    "**Como ler:** cada par de barras mostra a taxa de falta de um grupo em cada versão. "
    "Os rótulos G1 a G7 ordenam cada partição por tamanho, então **o G3 de uma versão não é "
    "necessariamente o G3 da outra**; para saber o quanto as partições coincidem, use o ARI acima. "
    "ARI alto e silhuetas parecidas indicam que o PCA simplificou os dados sem mudar os grupos.")

st.subheader("3. HDBSCAN: grupos por densidade e ruído")
st.markdown(
    "O **HDBSCAN** procura regiões onde os pacientes estão \"apertados\" (muitos vizinhos parecidos) e as "
    "separa de regiões ralas. Ele não recebe o número de grupos: recebe o **tamanho mínimo de um grupo** "
    "(`min_cluster_size`). Quem não cai em nenhuma região densa é rotulado como **ruído**: não é um grupo, "
    "é o conjunto de pacientes que o algoritmo se recusa a classificar. "
    f"Fixamos `min_samples = {meta['hdbscan_min_samples']}` e variamos só `min_cluster_size`.")

tr = resumo.copy()
tr["pct_ruido"] = tr["pct_ruido"].map(_p)
tr["silhueta_sem_ruido"] = tr["silhueta_sem_ruido"].map(lambda v: _d(v, 2))
tr["ari_sem_ruido"] = tr["ari_sem_ruido"].map(lambda v: _d(v, 2))
tr["ari_com_ruido"] = tr["ari_com_ruido"].map(lambda v: _d(v, 2))
tr["amplitude_taxa_pp"] = tr["amplitude_taxa_pp"].map(lambda v: _d(v))
tr["taxa_ruido"] = tr["taxa_ruido"].map(_p)
tr = tr[["min_cluster_size", "n_grupos", "pct_ruido", "silhueta_sem_ruido", "ari_sem_ruido",
         "ari_com_ruido", "amplitude_taxa_pp", "taxa_ruido"]]
tr.columns = ["min_cluster_size", "Grupos", "% de ruído", "Silhueta (sem ruído)", "ARI vs KMeans (sem ruído)",
              "ARI vs KMeans (ruído como grupo)", "Amplitude da taxa (p.p.)", "Taxa de falta do ruído"]
st.dataframe(tr, hide_index=True)
st.caption(
    f"ARI comparado ao KMeans k = {meta['k']} sem PCA. \"Sem ruído\" ignora os pacientes rotulados como ruído; "
    "\"ruído como grupo\" trata o ruído como um grupo a mais (e costuma derrubar o ARI). "
    "Amplitude = taxa de falta do grupo mais alto menos a do mais baixo (sem contar o ruído).")

f = go.Figure(go.Bar(
    x=resumo["min_cluster_size"].astype(str), y=resumo["pct_ruido"], marker_color=AZUL,
    marker_cornerradius=4, text=[_p(v) for v in resumo["pct_ruido"]], textposition="outside",
    textfont=dict(color=TINTA_2), cliponaxis=False,
    customdata=resumo[["n_ruido", "n_grupos"]].values,
    hovertemplate=("min_cluster_size %{x}<br>Ruído: %{y:.1f}% (%{customdata[0]:,} pacientes)"
                   "<br>Grupos encontrados: %{customdata[1]}<extra></extra>")))
estilizar(f, titulo_y="Pacientes tratados como ruído (%)", altura=320)
f.update_xaxes(title_text="min_cluster_size", type="category")
f.update_yaxes(range=[0, max(float(resumo["pct_ruido"].max()) * 1.2, 5)])
st.markdown("**Quanto da base vira ruído?**")
mostrar(f)
st.caption("**Como ler:** quanto mais alta a barra, mais pacientes o HDBSCAN deixou sem grupo. "
           "Exigir grupos maiores (`min_cluster_size` alto) tende a mudar o equilíbrio entre poucos grupos "
           "grandes e muito ruído. Ruído alto não é erro, mas significa que o resultado descreve só parte da base.")

st.markdown("**Detalhe de uma configuração**")
opcoes = [int(v) for v in resumo["min_cluster_size"]]
m = st.radio("min_cluster_size", opcoes, horizontal=True)
r = resumo[resumo["min_cluster_size"] == m].iloc[0]
sub = hg[hg["min_cluster_size"] == m].copy()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Grupos", num(r["n_grupos"]))
c2.metric("Ruído", _p(r["pct_ruido"]), help=f"{num(r['n_ruido'])} pacientes.")
c3.metric("Silhueta (sem ruído)", _d(r["silhueta_sem_ruido"], 2),
          help="Só pacientes que entraram em algum grupo. Vazia se houver menos de 2 grupos.")
c4.metric("ARI vs KMeans (sem ruído)", _d(r["ari_sem_ruido"], 2))

cores = [COR_RUIDO if g < 0 else CORES[(int(g) - 1) % len(CORES)] for g in sub["grupo"]]
f = go.Figure(go.Bar(
    x=sub["rotulo"], y=sub["taxa_falta"], marker_color=cores, marker_cornerradius=4,
    error_y=dict(type="data", symmetric=False, array=sub["ic_sup"] - sub["taxa_falta"],
                 arrayminus=sub["taxa_falta"] - sub["ic_inf"], color="#0b0b0b", thickness=1.5, width=6),
    text=[pct(v) for v in sub["taxa_falta"]], textposition="inside", insidetextanchor="start",
    textfont=dict(color="white", size=14),
    customdata=sub[["pacientes", "consultas", "ic_inf", "ic_sup"]].values,
    hovertemplate=("<b>%{x}</b><br>Taxa de falta: %{y:.1f}%<br>"
                   "Intervalo de 95%: %{customdata[2]:.1f}% a %{customdata[3]:.1f}%<br>"
                   "Pacientes: %{customdata[0]:,} · Consultas: %{customdata[1]:,}<extra></extra>"),
    cliponaxis=False))
f.add_hline(y=meta["taxa_geral"], line_dash="dash", line_color="#52514e",
            annotation_text=f"média geral ({pct(meta['taxa_geral'])})", annotation_position="top right")
estilizar(f, altura=420)
f.update_xaxes(type="category")
f.update_yaxes(range=[0, max(float(sub["ic_sup"].max()), meta["taxa_geral"]) * 1.15])
st.markdown(f"**Taxa de falta por grupo (min_cluster_size = {m})**")
mostrar(f)
st.caption("**Como ler:** cada barra colorida é um grupo (H1 = maior); a barra **cinza** é o ruído. "
           "As linhas pretas são o intervalo de confiança de 95%: se os intervalos de dois grupos se "
           "sobrepõem, não dá para afirmar que as taxas são diferentes. A linha tracejada é a média geral.")

col = f"hdb_{m}"
f = go.Figure()
ruido = proj[proj[col] < 0]
if len(ruido):
    f.add_trace(go.Scattergl(x=ruido["cp1"], y=ruido["cp2"], mode="markers", name="Ruído",
                             marker=dict(size=4, opacity=0.35, color=COR_RUIDO)))
for g in sorted(proj.loc[proj[col] >= 0, col].unique()):
    s = proj[proj[col] == g]
    f.add_trace(go.Scattergl(x=s["cp1"], y=s["cp2"], mode="markers", name=f"H{int(g)}",
                             marker=dict(size=4, opacity=0.55, color=CORES[(int(g) - 1) % len(CORES)])))
estilizar(f, titulo_y=f"CP2 ({dec(meta['variancia_cp2'])}% da variância)", altura=460)
f.update_xaxes(title_text=f"CP1 ({dec(meta['variancia_cp1'])}% da variância)")
f.update_layout(legend=dict(orientation="v", x=1.01, y=1))
st.markdown("**Os grupos no plano do PCA**")
mostrar(f)
st.caption(f"Amostra de {num(meta['amostra_grafico'])} pacientes. **Como ler:** cada ponto é um paciente nas "
           "duas primeiras dimensões do PCA, colorido pelo grupo do HDBSCAN (cinza = ruído). Como as variáveis "
           "são 0/1, os pontos formam faixas e pilhas. Dois componentes mostram só parte da variação, então "
           "grupos que se sobrepõem aqui podem estar separados nas outras dimensões.")

st.markdown("**Perfil médio de cada grupo**")
pf = sub[["rotulo", "pacientes", "pct_pac", "idade", "masc", "bolsa", "hip", "dia", "alc", "defic",
          "taxa_falta"]].copy()
pf["pacientes"] = pf["pacientes"].map(num)
pf["pct_pac"] = pf["pct_pac"].map(_p)
pf["idade"] = pf["idade"].map(lambda v: _d(v))
for c in ["masc", "bolsa", "hip", "dia", "alc", "defic"]:
    pf[c] = (pf[c] * 100).map(lambda v: _p(v, 0))
pf["taxa_falta"] = pf["taxa_falta"].map(_p)
pf.columns = ["Grupo", "Pacientes", "% dos pacientes", "Idade média", "% masculino", "% Bolsa Família",
              "% hipertensão", "% diabetes", "% alcoolismo", "% deficiência", "Taxa de falta"]
st.dataframe(pf, hide_index=True)
st.caption("Cada linha mostra que tipo de paciente forma o grupo: nas colunas de porcentagem, valores "
           "perto de 100% indicam um grupo definido por aquela característica. Compare a linha do ruído "
           "com as demais para ver quem o HDBSCAN deixou de fora.")

val = sub[sub["grupo"] >= 0]
partes = [f"Com `min_cluster_size = {m}`, o HDBSCAN encontrou **{num(r['n_grupos'])} grupo(s)** e "
          f"classificou **{_p(r['pct_ruido'])}** dos pacientes como ruído."]
if len(val) >= 2:
    mx, mn = val.loc[val["taxa_falta"].idxmax()], val.loc[val["taxa_falta"].idxmin()]
    partes.append(f"Entre os grupos, a maior taxa de falta é a de {mx['rotulo']} ({_p(mx['taxa_falta'])}) "
                  f"e a menor a de {mn['rotulo']} ({_p(mn['taxa_falta'])}).")
if pd.notna(r["taxa_ruido"]):
    partes.append(f"O ruído tem taxa de falta de {_p(r['taxa_ruido'])}, contra {_p(meta['taxa_geral'])} na base toda.")
st.markdown("**Leitura:** " + " ".join(partes))

st.warning(
    "**Cuidado ao interpretar:** HDBSCAN e KMeans respondem perguntas diferentes (regiões densas x "
    "partição de todos), então é esperado que discordem. Os resultados dependem de `min_cluster_size`, de "
    "`min_samples` e do tratamento das variáveis 0/1, e a base é de uma rede pública de Vitória (ES), "
    "de abril a junho de 2016: não generalize para outra clínica ou época.")