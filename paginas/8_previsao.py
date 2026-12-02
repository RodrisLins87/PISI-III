"""
PÁGINA 8 — PREVISÃO DE FALTAS (aprendizado de máquina supervisionado)

Pergunta que a página responde (PP2):
    É possível prever, antes da consulta, se o paciente vai faltar?

Os números vêm de ml/treinar.py, calculados a partir do CSV original.
A seção 4 (justiça do modelo) vem de ml/pp2_justica.py (ml/resultados/justica.csv).
Os filtros da barra lateral NÃO se aplicam aqui: o modelo foi treinado e testado
em toda a base.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.graficos import AZUL, LARANJA, TINTA_2, dec, estilizar, mostrar, num, pct

RES = Path(__file__).resolve().parent.parent / "ml" / "resultados"

st.title("Previsão de faltas")

if not (RES / "modelos_teste.csv").exists():
    st.warning("Resultados não encontrados. Rode `python ml/treinar.py` na pasta do dashboard.")
    st.stop()

mod = pd.read_csv(RES / "modelos_teste.csv")
fin = json.load(open(RES / "modelo_final.json"))
roc = pd.read_csv(RES / "roc_final.csv")
shap = pd.read_csv(RES / "shap_importancia.csv")
final = fin["modelo_final"]
ic = fin["ic95_bootstrap_por_paciente"]

st.markdown(
    "Aqui o alvo é conhecido (faltou ou compareceu), então usamos **aprendizado supervisionado**. "
    "Comparamos três algoritmos, cada um com e sem **SMOTE** (técnica que equilibra as classes, "
    "já que só ~20% das consultas são faltas).")

st.info("Os **filtros da barra lateral não se aplicam a esta página**: o modelo foi treinado e testado em toda a base.")

c1, c2, c3 = st.columns(3)
c1.metric("Consultas no treino", num(fin["n_treino"]))
c2.metric("Consultas no teste", num(fin["n_teste"]))
c3.metric("Pacientes em comum", "0",
          help="Treino e teste são separados por paciente: o mesmo paciente nunca aparece nos dois.")
st.caption("**Sem vazamento:** a separação é por paciente, o histórico de faltas usa só consultas "
           "anteriores à marcação, e o SMOTE é aplicado apenas dentro do treino.")

# ---------------- Comparação ----------------
st.subheader("1. Comparação dos modelos no teste")
f = go.Figure()
f.add_trace(go.Bar(name="Faltas encontradas (recall)", x=mod["modelo"], y=mod["recall_falta"] * 100,
                   marker_color=AZUL, marker_cornerradius=4,
                   text=[pct(v * 100, 0) for v in mod["recall_falta"]], textposition="outside"))
f.add_trace(go.Bar(name="Alertas que eram falta (precisão)", x=mod["modelo"], y=mod["precisao_falta"] * 100,
                   marker_color=LARANJA, marker_cornerradius=4,
                   text=[pct(v * 100, 0) for v in mod["precisao_falta"]], textposition="outside"))
estilizar(f, titulo_y="%", altura=420)
f.update_layout(barmode="group")
f.update_yaxes(range=[0, 105])
f.update_xaxes(tickangle=-20)
mostrar(f)
st.caption("**Sem SMOTE, os modelos quase não acham faltas** (acertam a maioria porque quase todo mundo "
           "comparece). Com SMOTE, o recall sobe muito e a precisão cai: é uma troca.")

tab = mod[["modelo", "auc", "recall_falta", "precisao_falta", "f1_falta", "cv_f1_falta"]].copy()
tab["modelo"] = [("⭐ " if f_ else "") + m for m, f_ in zip(tab["modelo"], mod["final"])]
for c in ["recall_falta", "precisao_falta", "f1_falta", "cv_f1_falta"]:
    tab[c] = tab[c].map(lambda v: dec(v, 2))
tab["auc"] = tab["auc"].map(lambda v: dec(v, 3))
tab.columns = ["Modelo", "AUC (teste)", "Recall falta", "Precisão falta", "F1 falta", "F1 falta (validação cruzada)"]
st.dataframe(tab, hide_index=True)
st.caption(f"⭐ **Modelo final: {final}**, escolhido pelo maior F1 da classe \"falta\" na validação cruzada "
           "(feita só no treino, agrupada por paciente), nunca olhando o teste.")

with st.expander("Overfitting: treino × teste"):
    o = mod[["modelo", "auc_treino", "auc", "f1_falta_treino", "f1_falta"]].copy()
    for c in o.columns[1:]:
        o[c] = o[c].map(lambda v: dec(v, 3))
    o.columns = ["Modelo", "AUC treino", "AUC teste", "F1 falta treino", "F1 falta teste"]
    st.dataframe(o, hide_index=True)
    st.caption("Diferença pequena entre treino e teste: os modelos foram limitados (profundidade escolhida "
               "por validação cruzada) e não decoraram o treino.")

# ---------------- Modelo final ----------------
st.subheader(f"2. Modelo final com margem de erro: {final}")
st.markdown("Margem de erro = intervalo de 95% por *bootstrap por paciente* (300 sorteios) sobre o teste.")


def faixa(chave, dec_=2):
    lo, hi = ic[chave]
    return f"{dec(lo, dec_)} a {dec(hi, dec_)}"


r = mod[mod["modelo"] == final].iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("AUC", dec(r["auc"], 2), help=f"Intervalo de 95%: {faixa('auc')}")
c2.metric("Recall (falta)", dec(r["recall_falta"], 2), help=f"Intervalo de 95%: {faixa('recall_falta')}")
c3.metric("Precisão (falta)", dec(r["precisao_falta"], 2), help=f"Intervalo de 95%: {faixa('precisao_falta')}")
c4.metric("F1 (falta)", dec(r["f1_falta"], 2), help=f"Intervalo de 95%: {faixa('f1_falta')}")
st.caption(f"Intervalos de 95%: AUC {faixa('auc')} · recall {faixa('recall_falta')} · "
           f"precisão {faixa('precisao_falta')} · F1 {faixa('f1_falta')}.")

cm = fin["matriz_confusao"]
col_a, col_b = st.columns(2)
with col_a:
    st.markdown("**Matriz de confusão (teste)**")
    z = [[cm["verdadeiro_negativo"], cm["falso_positivo"]], [cm["falso_negativo"], cm["verdadeiro_positivo"]]]
    f = go.Figure(go.Heatmap(z=z, x=["Previu: compareceu", "Previu: faltou"],
                             y=["Real: compareceu", "Real: faltou"], colorscale=[[0, "#f4f4f1"], [1, AZUL]],
                             text=[[num(v) for v in lin] for lin in z], texttemplate="%{text}",
                             showscale=False, hoverinfo="skip"))
    estilizar(f, titulo_y="", altura=320)
    f.update_yaxes(autorange="reversed", title_text="")
    mostrar(f)
with col_b:
    st.markdown("**Curva ROC**")
    f = go.Figure()
    f.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=AZUL, width=2.5), name="Modelo"))
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=TINTA_2, dash="dash"), name="Acaso"))
    estilizar(f, titulo_y="Faltas encontradas (taxa)", altura=320)
    f.update_xaxes(title_text="Falsos alertas (taxa)")
    mostrar(f)

st.info(f"Em palavras: de cada 10 faltas reais, o modelo encontra cerca de {round(r['recall_falta'] * 10)}; "
        f"e de cada 3 alertas, cerca de {round(r['precisao_falta'] * 3)} é falta de verdade. "
        "Isso serve para **priorizar quem recebe lembrete reforçado**, não para decisões automáticas.")

# ---------------- SHAP ----------------
st.subheader("3. O que mais pesa na previsão? (SHAP)")
top = shap.head(10).iloc[::-1]
f = go.Figure(go.Bar(x=top["importancia_shap"], y=top["variavel"], orientation="h",
                     marker_color=AZUL, marker_cornerradius=4))
estilizar(f, titulo_y="", altura=420)
f.update_xaxes(title_text="Importância média (|SHAP|)", showgrid=True)
f.update_yaxes(title_text="", type="category")
mostrar(f)
primeira, segunda = shap.iloc[0], shap.iloc[1]
st.caption(f"SHAP calculado só no modelo final, sobre 2.000 consultas do teste. **{primeira['variavel']}** é "
           f"o fator mais importante, cerca de {dec(primeira['importancia_shap'] / segunda['importancia_shap'])}× "
           f"o de {segunda['variavel']} — o mesmo que a análise exploratória já indicava.")

# ---------------- Justiça ----------------
st.subheader("4. O modelo é justo?")

# Regra dos 4/5 (usada em auditorias de discriminação): o grupo em pior situação deveria
# ter pelo menos 80% do valor do grupo em melhor situação. Abaixo disso, a diferença é grande.
REGRA_4_5 = 0.8

if not (RES / "justica.csv").exists():
    st.info("Análise de justiça ainda não gerada. Rode `python ml/pp2_justica.py` na pasta do dashboard.")
else:
    jus = pd.read_csv(RES / "justica.csv")
    geral = jus[jus["atributo"] == "Geral"].iloc[0]

    st.markdown(
        "Um modelo pode ter bom desempenho **no geral** e, mesmo assim, errar mais com um grupo de pacientes. "
        "Para conferir, medimos o modelo final **separadamente** por sexo, faixa etária e Bolsa Família, "
        "no mesmo conjunto de teste das seções acima. Usamos duas medidas de justiça:")
    c1, c2 = st.columns(2)
    c1.markdown(
        "**Igualdade de oportunidade** · diferença de *recall* entre os grupos. "
        "Entre os pacientes que **realmente faltaram**, o modelo encontra a mesma proporção em cada grupo? "
        "Se não, as faltas de um grupo ficam sem lembrete reforçado.")
    c2.markdown(
        "**Paridade demográfica** · diferença na **% de consultas marcadas como risco**. "
        "O modelo marca a mesma proporção de cada grupo? Diferença aqui é em parte esperada, "
        "porque os grupos faltam em taxas diferentes de verdade.")

    abas = st.tabs(["Sexo", "Faixa etária", "Bolsa Família"])
    for aba, atributo in zip(abas, ["Sexo", "Faixa etária", "Bolsa Família"]):
        with aba:
            t = jus[jus["atributo"] == atributo].sort_values("ordem")
            r0 = t.iloc[0]
            m1, m2 = st.columns(2)
            m1.metric("Igualdade de oportunidade (diferença de recall)",
                      f"{dec(r0['igualdade_oportunidade'] * 100)} p.p.",
                      help=f"Grupos comparados: {r0['igualdade_oportunidade_grupos']}. Intervalo de 95%: "
                           f"{dec(r0['igualdade_oportunidade_ic_inf'] * 100)} a "
                           f"{dec(r0['igualdade_oportunidade_ic_sup'] * 100)} p.p.")
            m2.metric("Paridade demográfica (diferença na % marcada)",
                      f"{dec(r0['paridade_demografica'] * 100)} p.p.",
                      help=f"Grupos comparados: {r0['paridade_demografica_grupos']}. Intervalo de 95%: "
                           f"{dec(r0['paridade_demografica_ic_inf'] * 100)} a "
                           f"{dec(r0['paridade_demografica_ic_sup'] * 100)} p.p.")

            f = go.Figure()
            for nome, col, cor in [("Faltas encontradas (recall)", "recall", AZUL),
                                   ("Consultas marcadas como risco", "pct_risco", LARANJA)]:
                f.add_trace(go.Bar(
                    name=nome, x=t["grupo"], y=t[col] * 100, marker_color=cor, marker_cornerradius=4,
                    error_y=dict(type="data", symmetric=False, color=TINTA_2, thickness=1.2, width=4,
                                 array=(t[f"{col}_ic_sup"] - t[col]) * 100,
                                 arrayminus=(t[col] - t[f"{col}_ic_inf"]) * 100),
                    # rótulo dentro da barra, embaixo, para não brigar com a margem de erro
                    text=[pct(v * 100, 0) for v in t[col]], textposition="inside",
                    insidetextanchor="start", textfont=dict(color="white"),
                    hovertemplate="<b>%{x}</b><br>" + nome + ": %{y:.1f}%<extra></extra>"))
            f.add_hline(y=geral["recall"] * 100, line_dash="dot", line_color=TINTA_2)
            estilizar(f, titulo_y="%", altura=420)
            f.update_layout(barmode="group")
            f.update_xaxes(type="category")
            f.update_yaxes(range=[0, 105])

            tab_j = t[["grupo", "consultas", "taxa_falta", "recall", "precisao",
                       "taxa_alarme_falso", "pct_risco"]].copy()
            tab_j["consultas"] = tab_j["consultas"].map(num)
            for c in ["taxa_falta", "recall", "precisao", "taxa_alarme_falso", "pct_risco"]:
                tab_j[c] = tab_j[c].map(lambda v: pct(v * 100))
            tab_j.columns = ["Grupo", "Consultas no teste", "Taxa de falta real", "Recall (faltas encontradas)",
                             "Precisão", "Alarmes falsos", "% marcada como risco"]
            mostrar(f, tab_j, nome_tabela="Ver todas as métricas por grupo")

            # conclusão do atributo, calculada a partir dos números
            pior = t[t["mais_prejudicado"] == 1].iloc[0]
            melhor = t.loc[t["recall"].idxmax()]
            razao_rec = t["recall"].min() / t["recall"].max()
            ic_inclui_zero = r0["igualdade_oportunidade_ic_inf"] <= 0
            if ic_inclui_zero:
                st.success(
                    f"**Sem diferença comprovada.** O recall varia {dec(r0['igualdade_oportunidade'] * 100)} p.p. "
                    f"entre os grupos, mas o intervalo de 95% inclui zero: a diferença pode ser só acaso.")
            elif razao_rec >= REGRA_4_5:
                st.info(
                    f"**Diferença pequena, mas real.** O modelo encontra {pct(pior['recall'] * 100, 0)} das faltas "
                    f"do grupo **{pior['grupo']}** e {pct(melhor['recall'] * 100, 0)} do grupo **{melhor['grupo']}**. "
                    f"O pior grupo fica com {pct(razao_rec * 100, 0)} do recall do melhor, acima do limite de "
                    f"{pct(REGRA_4_5 * 100, 0)} da regra dos 4/5.")
            else:
                st.warning(
                    f"**Diferença grande.** O modelo encontra só {pct(pior['recall'] * 100, 0)} das faltas do grupo "
                    f"**{pior['grupo']}**, contra {pct(melhor['recall'] * 100, 0)} do grupo **{melhor['grupo']}**. "
                    f"O pior grupo fica com {pct(razao_rec * 100, 0)} do recall do melhor, abaixo do limite de "
                    f"{pct(REGRA_4_5 * 100, 0)} da regra dos 4/5.")
            st.caption("As barras finas mostram o intervalo de 95% (bootstrap por paciente, 300 sorteios). "
                       f"A linha pontilhada é o recall do modelo em todas as consultas do teste "
                       f"({pct(geral['recall'] * 100, 0)}).")

    # limitação geral: atributos que não passam na regra dos 4/5
    resumo = (jus[jus["atributo"] != "Geral"].groupby("atributo")
              .apply(lambda t: pd.Series({
                  "razao": t["recall"].min() / t["recall"].max(),
                  "pior": t.loc[t["recall"].idxmin(), "grupo"],
                  "rec_pior": t["recall"].min(),
                  "taxa_pior": t.loc[t["recall"].idxmin(), "taxa_falta"]}), include_groups=False))
    prejudicados = resumo[resumo["razao"] < REGRA_4_5]
    if prejudicados.empty:
        st.success("**Conclusão:** em nenhum dos atributos analisados a diferença de recall passa do limite da "
                   "regra dos 4/5. O modelo trata os grupos de forma parecida.")
    else:
        textos = [f"**{a}** (grupo **{r['pior']}**: só {pct(r['rec_pior'] * 100, 0)} das faltas encontradas)"
                  for a, r in prejudicados.iterrows()]
        st.error(
            "**Limitação do modelo:** a diferença de recall passa do limite da regra dos 4/5 em "
            + "; ".join(textos) + ". Se o modelo for usado para escolher quem recebe lembrete reforçado, "
            "boa parte das faltas desse grupo ficaria de fora. Uma explicação possível é que esse grupo falta "
            "menos que a média (taxa real de " + "; ".join(pct(r["taxa_pior"] * 100) for _, r in prejudicados.iterrows())
            + "), então o modelo aprende a marcá-lo menos como risco. Antes de usar o modelo, seria preciso "
            "corrigir isso, por exemplo com um limiar de decisão próprio para esse grupo.")
    st.caption("Sexo e Bolsa Família também são **variáveis de entrada** do modelo. Testar um modelo sem elas "
               "é um próximo passo possível, fora do escopo desta análise.")

    st.info(
        "**Padronização.** As variáveis numéricas (idade, antecedência, hora do agendamento e histórico de "
        "faltas) passam por **StandardScaler** (z-score: média 0 e desvio 1). Ele fica **dentro do pipeline** "
        "e é **ajustado só no treino**: a média e o desvio vêm do treino e são reaplicados no teste, para "
        "nenhuma informação do teste vazar para o modelo. As variáveis 0/1 entram como estão, o dia da semana "
        "vira colunas 0/1 (one-hot) e o bairro vira a taxa de falta do bairro no treino (target encoding). "
        "Depois disso, o SMOTE equilibra as classes, também só no treino.")

st.warning(
    "**Cuidado ao generalizar:** o modelo foi treinado e testado só nesta base (Vitória-ES, 2016). "
    "Ele ainda **não foi validado em outra clínica** e **não está integrado ao aplicativo**. "
    "O desempenho é moderado: serve de apoio, não de decisão.")