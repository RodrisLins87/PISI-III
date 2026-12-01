"""
PÁGINA 11 — VARIÁVEIS NOVAS (Implementação 3, aprendizado de máquina)

Pergunta que a página responde:
    Criar variáveis novas, sem usar informação do futuro, melhora a previsão de faltas?

Os números vêm de ml/pp2_variaveis.py (ml/resultados/variaveis_resumo.csv e
variaveis_modelo.csv), calculados a partir do CSV original.
Os filtros da barra lateral NÃO se aplicam aqui: o modelo foi treinado e testado
em toda a base.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.graficos import (AZUL, LARANJA, TINTA_2, barras_taxa, dec, estilizar, mostrar,
                            num, pct)

RES = Path(__file__).resolve().parent.parent / "ml" / "resultados"

# nome legível, definição simples e por que não usa o futuro
VARIAVEIS = {
    "n_condicoes": ("Nº de condições de saúde",
                    "Soma de hipertensão, diabetes, alcoolismo e deficiência (0 a 4).",
                    "Vem do cadastro do paciente, preenchido ao marcar."),
    "dow_agend": ("Dia da semana em que marcou",
                  "Segunda, terça... do dia em que o paciente fez o agendamento.",
                  "É o próprio dia da marcação: o \"agora\"."),
    "mes_consulta": ("Mês da consulta",
                     "Mês da data marcada para a consulta.",
                     "A data da consulta é escolhida na própria marcação."),
    "dia_mes": ("Dia do mês da consulta",
                "Dia (1 a 31) da data marcada para a consulta.",
                "A data da consulta é escolhida na própria marcação."),
    "lead_log": ("Antecedência em escala log",
                 "log(1 + dias entre marcar e a consulta): achata as antecedências muito longas.",
                 "Só transforma a antecedência, conhecida ao marcar."),
    "faixa_lead": ("Faixa de antecedência",
                   "Antecedência agrupada nas faixas do dashboard (mesmo dia, 1 dia, 2-3 dias...).",
                   "Só agrupa a antecedência, conhecida ao marcar."),
    "dias_ultima": ("Dias desde a última consulta",
                    "Dias entre o dia da marcação e a consulta anterior que já aconteceu "
                    "(-1 = nenhuma consulta anterior).",
                    "Só conta consultas cujo dia já tinha passado quando o paciente marcou."),
    "pendentes": ("Consultas pendentes",
                  "Outras consultas do paciente já marcadas e que ainda não tinham acontecido.",
                  "Só conta consultas marcadas antes (horário de marcação estritamente menor)."),
    "varias_mesmo_dia": ("Outras consultas no mesmo dia",
                         "Outras consultas do paciente no mesmo dia, marcadas antes desta.",
                         "Só conta o que já estava na agenda no momento da marcação."),
    "faltas_30d": ("Faltas nos últimos 30 dias",
                   "Faltas do paciente em consultas dos 30 dias anteriores à marcação.",
                   "Só consultas que já aconteceram, cujo resultado já era conhecido."),
    "faltas_60d": ("Faltas nos últimos 60 dias",
                   "Faltas do paciente em consultas dos 60 dias anteriores à marcação.",
                   "Só consultas que já aconteceram, cujo resultado já era conhecido."),
    "movimento_unidade": ("Movimento da unidade",
                          "Quantas consultas do mesmo bairro e mesmo dia já estavam marcadas "
                          "quando esta foi marcada.",
                          "Só conta marcações anteriores a esta; as posteriores são ignoradas."),
}
REFERENCIA = "lead"

st.title("Variáveis novas")


@st.cache_data
def ler():
    return (pd.read_csv(RES / "variaveis_resumo.csv"),
            pd.read_csv(RES / "variaveis_modelo.csv"))


if not ((RES / "variaveis_resumo.csv").exists() and (RES / "variaveis_modelo.csv").exists()):
    st.warning("Resultados não encontrados. Rode `python ml/pp2_variaveis.py` na pasta do dashboard.")
    st.stop()

res, mod = ler()
base = mod[mod["cenario"] == "base"].iloc[0]
novas = mod[mod["cenario"] == "base + novas"].iloc[0]

st.markdown(
    "O professor pediu: **\"precisamos implementar mais variáveis\"**. Hoje a antecedência domina o "
    "modelo de previsão. Criamos variáveis novas usando **só o que já se sabia no momento do "
    "agendamento** e medimos quanto elas melhoram o Random Forest + SMOTE da página de previsão.")

st.info("Os **filtros da barra lateral não se aplicam a esta página**: o modelo foi treinado e testado em toda a base.")

# ---------------- 1. As variáveis ----------------
st.subheader("1. As variáveis novas")
tab = pd.DataFrame([{"Variável": f"{nome} (`{v}`)", "O que é": defin, "Por que não usa o futuro": motivo}
                    for v, (nome, defin, motivo) in VARIAVEIS.items()])
st.dataframe(tab, hide_index=True)
st.caption("**Teste automático anti-vazamento:** o script apaga de uma cópia da base todas as consultas "
           "marcadas depois de um corte (3 cortes diferentes) e confere que nenhuma variável muda nas "
           "consultas anteriores ao corte. Se mudasse, o script pararia com erro.")

# ---------------- 2. AUC isolada ----------------
st.subheader("2. Quanto cada variável prevê sozinha? (AUC no teste)")
auc = res.drop_duplicates("variavel")[["variavel", "nova", "auc_isolada", "sentido"]].copy()
auc["nome"] = [VARIAVEIS[v][0] if v in VARIAVEIS else "Antecedência (referência)" for v in auc["variavel"]]
auc = auc.sort_values("auc_isolada")
f = go.Figure(go.Bar(
    x=auc["auc_isolada"], y=auc["nome"], orientation="h",
    marker_color=[AZUL if n else LARANJA for n in auc["nova"]], marker_cornerradius=4,
    text=[dec(v, 3) for v in auc["auc_isolada"]], textposition="outside", cliponaxis=False,
    customdata=auc["sentido"], hovertemplate="<b>%{y}</b><br>AUC: %{x:.3f}<br>%{customdata}<extra></extra>"))
f.add_vline(x=0.5, line_dash="dash", line_color=TINTA_2)
estilizar(f, titulo_y="", altura=480)
f.update_xaxes(title_text="AUC isolada (0,5 = acaso)", range=[0.45, max(auc["auc_isolada"].max() * 1.06, 0.6)],
               showgrid=True)
f.update_yaxes(title_text="", type="category")
mostrar(f)
ref = auc[auc["variavel"] == REFERENCIA].iloc[0]
nov = auc[auc["nova"] == 1]
eco = nov[nov["variavel"].isin(["lead_log", "faixa_lead"])]
outras = nov[~nov["variavel"].isin(["lead_log", "faixa_lead"])].sort_values("auc_isolada", ascending=False)
st.caption(
    f"Barra laranja = antecedência original, para comparar (AUC {dec(ref['auc_isolada'], 3)}). "
    f"A AUC usa max(AUC, 1 − AUC), então mede a força da relação em qualquer sentido (passe o mouse "
    f"para ver o sentido). As duas versões da antecedência ({', '.join(eco['variavel'])}) repetem a "
    f"AUC dela. Entre as outras, a mais forte é **{VARIAVEIS[outras.iloc[0]['variavel']][0]}** "
    f"({dec(outras.iloc[0]['auc_isolada'], 3)}); "
    f"{int((outras['auc_isolada'] < 0.55).sum())} de {len(outras)} ficam abaixo de 0,55.")
if "movimento_unidade" in set(outras["variavel"]) and outras.iloc[0]["variavel"] == "movimento_unidade":
    st.caption("O movimento da unidade é alto porque acompanha a antecedência: quem marca no mesmo dia "
               "entra no fim da fila (muitas marcações antes dela) e quase sempre comparece; quem marca "
               "com semanas de antecedência entra no começo. Não é vazamento (passa no teste acima), "
               "mas boa parte do que ela sabe a antecedência já sabia.")

# ---------------- 3. Taxa por faixa ----------------
st.subheader("3. Taxa de falta por faixa")
opcoes = [v for v in VARIAVEIS if v in set(res["variavel"])]
esc = st.selectbox("Variável", opcoes, format_func=lambda v: VARIAVEIS[v][0])
t = res[res["variavel"] == esc][["faixa", "consultas", "faltas", "taxa_falta"]].rename(columns={"taxa_falta": "taxa"})
mostrar(barras_taxa(t, x="faixa", titulo_x=VARIAVEIS[esc][0]), t.rename(columns={"faixa": "Faixa"}))
linha = res[res["variavel"] == esc].iloc[0]
st.caption(f"Base toda ({num(t['consultas'].sum())} consultas). Variáveis contínuas foram divididas em faixas "
           f"por quantis. AUC isolada no teste: {dec(linha['auc_isolada'], 3)} ({linha['sentido']}).")

# ---------------- 4. Antes x depois ----------------
st.subheader("4. Antes × depois no modelo (Random Forest + SMOTE)")
st.markdown(f"Mesmo algoritmo, mesma divisão treino/teste por paciente ({num(base['n_teste'])} consultas no "
            f"teste) e mesmos hiperparâmetros da página de previsão. Só muda o conjunto de variáveis: "
            f"**{int(base['n_variaveis'])}** no cenário base e **{int(novas['n_variaveis'])}** com as novas.")


def delta(a, b, casas=3, sufixo=""):
    d_ = b - a
    return f"{'+' if d_ >= 0 else '−'}{dec(abs(d_), casas)}{sufixo}"


c1, c2, c3 = st.columns(3)
c1.metric("AUC total", dec(novas["auc"], 3), delta(base["auc"], novas["auc"]),
          help=f"Antes: {dec(base['auc'], 3)}")
c2.metric("AUC com antecedência ≥ 1 dia", dec(novas["auc_lead1"], 3), delta(base["auc_lead1"], novas["auc_lead1"]),
          help=f"Antes: {dec(base['auc_lead1'], 3)}. Só as {num(base['n_teste_lead1'])} consultas do teste "
               "marcadas com 1 dia ou mais (onde a antecedência sozinha ajuda menos).")
c3.metric("Importância da antecedência", pct(novas["pct_imp_antecedencia"]),
          # hífen comum: o Streamlit só reconhece queda (seta para baixo) com "-"; "inverse" deixa a queda verde
          delta(base["pct_imp_antecedencia"], novas["pct_imp_antecedencia"], 1, " p.p.").replace("−", "-"),
          delta_color="inverse",
          help=f"Antes: {pct(base['pct_imp_antecedencia'])}. Soma da importância do Random Forest de "
               "lead + lead_log + faixa_lead.")

comp = pd.DataFrame({
    "Métrica": ["AUC total", "AUC (antecedência ≥ 1 dia)", "Recall (falta)", "Precisão (falta)", "F1 (falta)",
                "AUC no treino", "Importância da antecedência"],
    "Base": [dec(base[c], 3) for c in ["auc", "auc_lead1", "recall_falta", "precisao_falta", "f1_falta", "auc_treino"]]
            + [pct(base["pct_imp_antecedencia"])],
    "Base + novas": [dec(novas[c], 3) for c in ["auc", "auc_lead1", "recall_falta", "precisao_falta", "f1_falta",
                                                 "auc_treino"]] + [pct(novas["pct_imp_antecedencia"])],
})
st.dataframe(comp, hide_index=True)
st.caption(f"Conferência: o cenário base reproduz a AUC do modelo final da página de previsão "
           f"({dec(base['auc_ref_modelos_teste'], 3)} em modelos_teste.csv).")

imp = pd.Series(json.loads(novas["importancias"])).sort_values(ascending=False).head(12).iloc[::-1]
cores = [LARANJA if v in ("lead", "lead_log", "faixa_lead") else AZUL for v in imp.index]
nomes = {"lead": "Antecedência (dias)", "Age": "Idade", "hora_agend": "Hora do agendamento",
         "hist_n": "Consultas anteriores", "hist_falta": "Faltas anteriores", "hist_taxa": "Taxa de faltas anterior",
         "M": "Sexo masculino", "Scholarship": "Bolsa Família", "SMS_received": "SMS recebido",
         "Neighbourhood": "Bairro", "dow": "Dia da semana da consulta", "Hipertensao": "Hipertensão",
         "Diabetes": "Diabetes", "Alcoholism": "Alcoolismo", "handcap_bin": "Deficiência",
         **{k: v[0] for k, v in VARIAVEIS.items()}}
f = go.Figure(go.Bar(x=imp.values, y=[nomes.get(v, v) for v in imp.index], orientation="h",
                     marker_color=cores, marker_cornerradius=4,
                     text=[pct(v) for v in imp.values], textposition="outside", cliponaxis=False))
estilizar(f, titulo_y="", altura=440)
f.update_xaxes(title_text="% da importância do Random Forest (cenário base + novas)", showgrid=True,
               range=[0, imp.max() * 1.2])
f.update_yaxes(title_text="", type="category")
mostrar(f)
st.caption("Laranja = as três formas da antecedência. A importância dela fica **dividida entre as três**, "
           "por isso a soma é o número que importa, não a barra de cada uma.")

# ---------------- 5. Padronização ----------------
st.subheader("5. Padronização")
st.info(
    "**StandardScaler** (média 0, desvio 1) em todas as variáveis numéricas, antigas e novas. "
    "Ele fica **dentro do pipeline**, então é ajustado **só no treino** e depois aplicado ao teste: "
    "a média e o desvio do teste nunca são usados. Binárias passam sem mudança, os dias da semana "
    "viram colunas 0/1 (one-hot) e o bairro vira a taxa de falta do bairro no treino (TargetEncoder). "
    "O SMOTE também roda só no treino, depois da padronização.")

# ---------------- 6. Conclusão ----------------
st.subheader("6. Conclusão")
g_auc, g_l1 = novas["auc"] - base["auc"], novas["auc_lead1"] - base["auc_lead1"]
g_imp = novas["pct_imp_antecedencia"] - base["pct_imp_antecedencia"]
if g_auc < 0.01:
    tamanho = "**pequeno**"
elif g_auc < 0.03:
    tamanho = "**moderado**"
else:
    tamanho = "**relevante**"
texto = (
    f"Com as variáveis novas, a AUC foi de {dec(base['auc'], 3)} para {dec(novas['auc'], 3)} "
    f"({delta(base['auc'], novas['auc'])}) e, nas consultas marcadas com 1 dia ou mais, de "
    f"{dec(base['auc_lead1'], 3)} para {dec(novas['auc_lead1'], 3)} ({delta(base['auc_lead1'], novas['auc_lead1'])}). "
    f"O ganho é {tamanho}. A antecedência {'perdeu' if g_imp < 0 else 'ganhou'} "
    f"{dec(abs(g_imp), 1)} p.p. de importância e continua sendo o fator principal "
    f"({pct(novas['pct_imp_antecedencia'])}).")
if g_auc < 0.03:
    texto += (
        f"\n\n**Por que o ganho não é maior?** As variáveis mais promissoras são de histórico "
        f"(faltas recentes, dias desde a última consulta, pendentes), e elas só têm informação para quem "
        f"volta: apenas **{pct(base['pct_pacientes_2mais'])} dos pacientes têm 2 ou mais consultas**, e a base "
        f"cobre só **{dec(base['semanas_consultas'])} semanas** de consultas ({int(base['dias_consultas'])} dias). "
        f"Para a maioria, essas variáveis valem \"sem histórico\". Além disso, parte das novas "
        f"(log e faixas da antecedência, movimento da unidade) repete o que a antecedência já dizia.")
st.markdown(texto)
