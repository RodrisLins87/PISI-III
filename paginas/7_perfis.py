"""
PÁGINA 7 — PERFIS DE PACIENTES (aprendizado de máquina não supervisionado)

Pergunta que a página responde (PP1):
    Dá para identificar perfis distintos de pacientes, com diferentes padrões de falta?

Os números vêm de ml/pp1_kmeans.py (KMeans com k = 7), calculados a partir do CSV original.
Os filtros da barra lateral NÃO se aplicam aqui: os perfis foram calculados
sobre todos os pacientes da base.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.graficos import AZUL, LARANJA, TINTA, TINTA_2, dec, estilizar, mostrar, num, pct

RES = Path(__file__).resolve().parent.parent / "ml" / "resultados"
CORES = ["#2a78d6", "#eb6834", "#2b7f76", "#8e5ea2", "#c9a227", "#7f8c8d", "#3aa6c9"]

st.title("Perfis de pacientes (KMeans)")

if not (RES / "perfis_grupos.csv").exists():
    st.warning("Resultados não encontrados. Rode `python ml/pp1_kmeans.py` na pasta do dashboard.")
    st.stop()

grupos = pd.read_csv(RES / "perfis_grupos.csv")
k = pd.read_csv(RES / "perfis_k.csv")
pca = pd.read_csv(RES / "perfis_pca.csv")
meta = json.load(open(RES / "perfis_meta.json"))

if "k" not in meta or "padronizacao" not in meta:
    st.warning("Os resultados são da versão antiga (k = 6). Rode `python ml/pp1_kmeans.py` para atualizar.")
    st.stop()

K = int(meta["k"])  # número de grupos usado no KMeans (vem do script, não é digitado aqui)


def nome(r) -> str:
    """Nome do grupo = a característica que o define."""
    if r.bolsa > 0.9:
        return "Jovens do Bolsa Família" if r.idade < 40 else "Bolsa Família"
    if r.defic > 0.9:
        return "Pessoas com deficiência"
    if r.alc > 0.9:
        return "Alcoolismo"
    if r.dia > 0.9:
        return "Idosos com diabetes e hipertensão" if r.idade >= 55 else "Diabetes e hipertensão"
    if r.hip > 0.9:
        return "Idosos com hipertensão" if r.idade >= 55 else "Pessoas com hipertensão"
    sexo = "Homens" if r.masc > 0.5 else "Mulheres"
    sem_cond = max(r.hip, r.dia, r.alc, r.defic) < 0.05
    return f"{sexo} sem condição de saúde" if sem_cond else f"{sexo}, sem condição marcante"


grupos["perfil"] = grupos.apply(nome, axis=1)
grupos["rotulo"] = "G" + grupos["grupo"].astype(str)
grupos["legenda"] = grupos["rotulo"] + " · " + grupos["perfil"]

st.markdown(
    "Em vez de olhar um paciente de cada vez, o **KMeans** agrupa pacientes parecidos. "
    "Usamos **uma linha por paciente** (para quem tem muitas consultas não pesar mais) "
    "e as variáveis idade, sexo, Bolsa Família, hipertensão, diabetes, alcoolismo e deficiência, "
    "todas **padronizadas** (seção 1). Depois olhamos se os grupos têm taxas de falta diferentes.")

st.info("Os **filtros da barra lateral não se aplicam a esta página**: o cálculo usa todos os pacientes da base.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pacientes agrupados", num(meta["pacientes"]))
c2.metric("Grupos (k)", str(K))
c3.metric(f"Silhueta (k = {K})", dec(meta["silhueta_k"], 2))
c4.metric("Taxa geral de falta", pct(meta["taxa_geral"]))

# ---------------- Padronização ----------------
st.subheader("1. Padronização das variáveis (StandardScaler)")
NOMES_VAR = {"idade": "Idade (anos)", "masc": "Sexo masculino (0/1)", "bolsa": "Bolsa Família (0/1)",
             "hip": "Hipertensão (0/1)", "dia": "Diabetes (0/1)", "alc": "Alcoolismo (0/1)",
             "defic": "Deficiência (0/1)"}
pad = meta["padronizacao"]
tp = pd.DataFrame([{
    "Variável": NOMES_VAR[v],
    "Mínimo a máximo (antes)": f"{dec(p['min'], 0)} a {dec(p['max'], 0)}",
    "Média (antes)": dec(p["media"], 2),
    "Desvio padrão (antes)": dec(p["dp"], 2),
    "Média (depois)": "0,00",
    "Desvio padrão (depois)": "1,00"} for v, p in pad.items()])
st.dataframe(tp, hide_index=True)

p1, p2 = st.columns(2)
p1.metric("Variância total que viria só da idade, sem padronizar",
          pct(meta["idade_pct_variancia_sem_padronizar"]),
          help="Soma das variâncias das 7 variáveis sem padronizar: a idade (0 a 115) domina as variáveis 0/1.")
p2.metric("Grupos sem padronizar x padronizado (ARI)", dec(meta["ari_sem_padronizar"], 2),
          help="ARI entre o KMeans sem padronizar e o KMeans padronizado. 1 = grupos iguais, 0 = sem relação.")
st.markdown(
    "- **Onde:** nas 7 variáveis, **antes** do KMeans (e antes do PCA usado só para desenhar a seção 5).\n"
    "- **Como:** `StandardScaler` do scikit-learn, que aplica o *z-score*: "
    "**z = (valor − média) ÷ desvio padrão**. Cada variável fica com média 0 e desvio padrão 1.\n"
    "- **Por quê:** o KMeans agrupa por **distância**. Sem padronizar, a idade (0 a 115) pesaria muito mais "
    "que as variáveis 0/1 (sexo, Bolsa Família, doenças), e os grupos sairiam quase só da idade.\n"
    "- **Ajuste:** aqui o `StandardScaler` é ajustado com todos os pacientes, porque o agrupamento não prevê nada "
    "e não tem treino/teste. Na previsão de faltas (página 8) ele é ajustado **só no treino**, para não vazar informação do teste.")

# ---------------- Escolha de k ----------------
st.subheader("2. Quantos grupos? Cotovelo e silhueta")
col_a, col_b = st.columns(2)
ponto_k = k[k["k"] == K].iloc[0]
with col_a:
    f = go.Figure(go.Scatter(x=k["k"], y=k["wcss"], mode="lines+markers", line=dict(color=AZUL),
                             showlegend=False))
    f.add_trace(go.Scatter(x=[K], y=[ponto_k["wcss"]], mode="markers", showlegend=False,
                           marker=dict(size=14, color=TINTA, symbol="diamond")))
    f.add_vline(x=K, line_dash="dot", line_color=TINTA_2, annotation_text=f"k = {K}",
                annotation_position="top right")
    estilizar(f, titulo_y="WCSS (inércia)", altura=300)
    f.update_xaxes(title_text="Número de grupos (k)", dtick=1)
    st.markdown("**Método do cotovelo**")
    mostrar(f)
with col_b:
    f = go.Figure(go.Scatter(x=k["k"], y=k["silhueta"], mode="lines+markers", line=dict(color=LARANJA),
                             showlegend=False))
    f.add_trace(go.Scatter(x=[K], y=[ponto_k["silhueta"]], mode="markers", showlegend=False,
                           marker=dict(size=14, color=TINTA, symbol="diamond")))
    f.add_vline(x=K, line_dash="dot", line_color=TINTA_2, annotation_text=f"k = {K}",
                annotation_position="top right")
    estilizar(f, titulo_y="Silhueta média", altura=300)
    f.update_xaxes(title_text="Número de grupos (k)", dtick=1)
    st.markdown("**Coeficiente de silhueta**")
    mostrar(f)

queda = ((1 - k["wcss"] / k["wcss"].shift(1)) * 100).set_axis(k["k"])     # queda % ao somar 1 grupo
salto = k["silhueta"].diff().set_axis(k["k"])                              # ganho de silhueta ao somar 1 grupo
sil = k.set_index("k")["silhueta"]
k_queda, k_salto = int(queda.idxmax()), int(salto.idxmax())
st.markdown(
    f"- **Cotovelo:** de {K - 1} para {K} grupos a WCSS cai **{pct(queda[K])}**; de {K - 2} para {K - 1}, "
    f"{pct(queda[K - 1])}; de {K} para {K + 1}, {pct(queda[K + 1])}. A maior queda está em k = {k_queda}.\n"
    f"- **Silhueta:** sobe de **{dec(sil[K - 1], 2)}** (k = {K - 1}) para **{dec(sil[K], 2)}** (k = {K}). "
    f"O maior salto entre dois valores seguidos de k está em k = {k_salto}.")
if k_queda == K and k_salto == K:
    st.caption(
        f"Os dois critérios apontam para **k = {K}**. A silhueta continua subindo para k = 9 e 10 "
        f"({dec(sil[9], 2)} e {dec(sil[10], 2)}) porque quase todas as variáveis são 0/1 e o algoritmo passa a "
        f"isolar pequenos grupos \"puros\". Paramos em {K} porque é onde os dois critérios têm o maior "
        "avanço e porque cada grupo continua com uma característica clara.")
else:
    st.warning(f"Os critérios apontam para k = {k_queda} (cotovelo) e k = {k_salto} (silhueta), "
               f"mas o script usou k = {K}. Confira o ml/pp1_kmeans.py.")

# ---------------- Perfis ----------------
st.subheader(f"3. Os {K} perfis")
tab = grupos[["rotulo", "perfil", "pacientes", "pct_pac", "idade", "consultas", "taxa_falta"]].copy()
tab["pacientes"] = tab["pacientes"].map(num)
tab["pct_pac"] = tab["pct_pac"].map(pct)
tab["idade"] = tab["idade"].map(lambda v: dec(v))
tab["consultas"] = tab["consultas"].map(num)
tab["taxa_falta"] = tab["taxa_falta"].map(pct)
tab.columns = ["Grupo", "Perfil", "Pacientes", "% dos pacientes", "Idade média", "Consultas", "Taxa de falta"]
st.dataframe(tab, hide_index=True)
st.caption("O nome de cada perfil vem das médias das variáveis do grupo (por exemplo, 100% com Bolsa Família). "
           "G1 é o maior grupo.")

# ---------------- Margem de erro ----------------
st.subheader("4. Taxa de falta por perfil, com margem de erro")
f = go.Figure()
f.add_trace(go.Bar(
    x=grupos["rotulo"], y=grupos["taxa_falta"], marker_color=CORES[:len(grupos)], marker_cornerradius=4,
    error_y=dict(type="data", symmetric=False,
                 array=grupos["ic_sup"] - grupos["taxa_falta"],
                 arrayminus=grupos["taxa_falta"] - grupos["ic_inf"],
                 color="#0b0b0b", thickness=1.5, width=6),
    text=[pct(v) for v in grupos["taxa_falta"]], textposition="inside", insidetextanchor="start",
    textfont=dict(color="white", size=14),
    customdata=grupos[["perfil", "consultas", "ic_inf", "ic_sup"]].values,
    hovertemplate=("<b>%{x} · %{customdata[0]}</b><br>Taxa de falta: %{y:.1f}%<br>"
                   "Intervalo de 95%: %{customdata[2]:.1f}% a %{customdata[3]:.1f}%<br>"
                   "Consultas: %{customdata[1]:,}<extra></extra>"),
    cliponaxis=False))
f.add_hline(y=meta["taxa_geral"], line_dash="dash", line_color="#52514e",
            annotation_text=f"média geral ({pct(meta['taxa_geral'])})", annotation_position="top right")
estilizar(f, altura=420)
f.update_yaxes(range=[0, max(30, grupos["ic_sup"].max() * 1.15)])
mostrar(f)

grupos["largura"] = grupos["ic_sup"] - grupos["ic_inf"]
largos = grupos.nlargest(2, "largura").sort_values("grupo")["rotulo"].tolist()
st.caption("As barras pretas são o **intervalo de confiança de 95%** da taxa de cada grupo. "
           f"Grupos pequenos ({' e '.join(largos)}) têm intervalos largos: a taxa deles é menos certa.")


def lista(sub: pd.DataFrame) -> str:
    return "; ".join(f"**{r.rotulo}** {r.perfil} ({pct(r.taxa_falta)})" for r in sub.itertuples()) or "nenhum"


tg = meta["taxa_geral"]
acima = grupos[grupos["ic_inf"] > tg]
abaixo = grupos[grupos["ic_sup"] < tg]
perto = grupos[(grupos["ic_inf"] <= tg) & (grupos["ic_sup"] >= tg)]
mais, menos = grupos.loc[grupos["taxa_falta"].idxmax()], grupos.loc[grupos["taxa_falta"].idxmin()]
st.markdown(
    f"**Leitura:** o grupo que mais falta é **{mais.rotulo} · {mais.perfil}** ({pct(mais.taxa_falta)}, intervalo "
    f"{pct(mais.ic_inf)} a {pct(mais.ic_sup)}) e o que menos falta é **{menos.rotulo} · {menos.perfil}** "
    f"({pct(menos.taxa_falta)}, {pct(menos.ic_inf)} a {pct(menos.ic_sup)}).\n\n"
    f"- Acima da média (o intervalo de 95% não inclui a média geral): {lista(acima)}.\n"
    f"- Abaixo da média: {lista(abaixo)}.\n"
    f"- Intervalo inclui a média: {lista(perto)}.")
p_txt = "p < 0,001" if meta["p_valor"] < 0.001 else f"p = {dec(meta['p_valor'], 3)}"
signif = "significativa" if meta["p_valor"] < 0.05 else "não significativa"
st.info(
    f"A associação entre perfil e falta é estatisticamente {signif} "
    f"(qui-quadrado = {dec(meta['qui2'])}, {meta['gl']} graus de liberdade; {p_txt}), mas **pequena**: "
    f"do maior ao menor grupo são só {dec(grupos['taxa_falta'].max() - grupos['taxa_falta'].min())} "
    "pontos percentuais. O perfil sozinho explica pouco do comparecimento. Por isso a página seguinte usa também "
    "as características do agendamento.")

# ---------------- PCA ----------------
st.subheader("5. Os perfis em duas dimensões (PCA)")
f = go.Figure()
rot = dict(zip(grupos["grupo"], grupos["legenda"]))
for i, g in enumerate(sorted(pca["grupo"].unique())):
    sub = pca[pca["grupo"] == g]
    f.add_trace(go.Scattergl(x=sub["cp1"], y=sub["cp2"], mode="markers", name=rot[g],
                             marker=dict(size=4, opacity=0.5, color=CORES[i])))
estilizar(f, titulo_y=f"CP2 ({meta['variancia_cp2'] * 100:.0f}% da variância)".replace(".", ","), altura=460)
f.update_xaxes(title_text=f"CP1 ({meta['variancia_cp1'] * 100:.0f}% da variância)".replace(".", ","))
f.update_layout(legend=dict(orientation="v", x=1.01, y=1))
mostrar(f)
var2 = (meta["variancia_cp1"] + meta["variancia_cp2"]) * 100
st.caption(f"Amostra de 8.000 pacientes, sobre as variáveis padronizadas. As faixas horizontais aparecem porque a "
           f"maioria das variáveis é 0/1. As duas dimensões explicam juntas só {pct(var2, 0)} da variância: "
           f"o gráfico ajuda a ver, mas não prova nada sozinho. O PCA aqui serve só para **desenhar**; o KMeans "
           f"usou as 7 variáveis padronizadas completas.")

# ---------------- Robustez ----------------
st.subheader("6. Os grupos são estáveis?")
c1, c2, c3 = st.columns(3)
c1.metric("Estabilidade (10 sementes)", dec(meta["estabilidade_ari_media"], 2),
          help=f"ARI médio entre o agrupamento final e 10 outros KMeans com sementes diferentes. 1 = idêntico.")
c2.metric("Ward concorda? (ARI)", dec(meta["ward_ari"], 2),
          help=f"Clusterização aglomerativa de Ward com k = {K} sobre uma amostra de 10.000 pacientes.")
if "kprototypes_ari" in meta:
    c3.metric("K-Prototypes (ARI)", dec(meta["kprototypes_ari"], 2),
              help="Algoritmo para dados categóricos. ARI baixo = partição muito diferente da do KMeans.")

est = meta["estabilidade_ari_min"]
est_txt = ("Com outras 10 sementes o KMeans reproduziu os mesmos grupos "
           f"(ARI mínimo {dec(est, 2)})." if est >= 0.95 else
           f"Com outras sementes o KMeans reproduz os grupos com pouca mudança (ARI mínimo {dec(est, 2)}: "
           "algumas sementes dão uma partição um pouco diferente).")
w = meta["ward_ari"]
ward_txt = ("O Ward chega a grupos quase iguais." if w >= 0.9 else
            "O Ward concorda bastante." if w >= 0.7 else "O Ward concorda só em parte.")
kp_txt = ""
if "kprototypes_ari" in meta:
    kp_txt = (f" O K-Prototypes (ARI {dec(meta['kprototypes_ari'], 2)}) "
              + ("forma grupos bem diferentes: **o resultado depende do algoritmo** e do tratamento das variáveis 0/1."
                 if meta["kprototypes_ari"] < 0.5 else "também concorda com o KMeans."))
st.caption(
    "ARI mede a semelhança entre dois agrupamentos (1 = iguais, 0 = sem relação). "
    f"{est_txt} {ward_txt}{kp_txt} Atenção: a estabilidade alta aqui vem de os grupos serem combinações "
    "de variáveis 0/1 (por exemplo, ter ou não hipertensão), que são fáceis de separar. Ela mostra que o "
    "algoritmo é consistente, não que existam \"tipos naturais\" de paciente.")

st.warning(
    "**Cuidado ao generalizar:** a base é de uma rede pública de Vitória (ES), de abril a junho de 2016. "
    "Os perfis valem para essa base e não devem ser tomados como verdade para outra clínica ou época.")
