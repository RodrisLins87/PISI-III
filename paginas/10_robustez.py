"""
PÁGINA 10 — ROBUSTEZ DO MODELO (variável dominante e possível vazamento)

Pergunta que a página responde (PP2):
    O modelo depende demais de uma variável só (a antecedência)? Dá para reduzir isso
    sem perder desempenho nas consultas que podem receber lembrete por SMS?

Os números vêm de ml/pp2_dominancia.py (ml/resultados/dominancia.csv e
ml/resultados/dominancia_investigacao.csv), calculados a partir do CSV original.
Os filtros da barra lateral NÃO se aplicam aqui: o modelo foi treinado e testado
em toda a base.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.graficos import AZUL, LARANJA, TINTA_2, barras_agrupadas, dec, estilizar, mostrar, num, pct

RES = Path(__file__).resolve().parent.parent / "ml" / "resultados"
GRUPOS = ["Mesmo dia", "Com antecedência"]
CODIGOS_COMPARAVEIS = ["a", "b", "c", "d_ant", "e"]   # estratégias que atendem consultas com antecedência

st.title("Robustez do modelo")

if not ((RES / "dominancia.csv").exists() and (RES / "dominancia_investigacao.csv").exists()):
    st.warning("Resultados não encontrados. Rode `python ml/pp2_dominancia.py` na pasta do dashboard.")
    st.stop()

est = pd.read_csv(RES / "dominancia.csv")
inv = pd.read_csv(RES / "dominancia_investigacao.csv")


def traco(v, fmt):
    """Formata um número, ou '—' quando não se aplica."""
    return "—" if pd.isna(v) else fmt(v)


st.markdown(
    "Um modelo fica frágil quando **uma variável pesa muito mais que todas as outras**. O professor "
    "chamou atenção para isso porque pode ser **vazamento de dados**: quando o modelo usa uma "
    "informação que, na vida real, ele **não teria no momento da previsão** (ou que só existe "
    "porque o resultado já aconteceu). Nesse caso a nota parece boa, mas não se repete no uso real. "
    "Aqui a variável em questão é a **antecedência** (dias entre marcar e a consulta). "
    "A página investiga o porquê e testa estratégias para reduzir essa dependência.")

st.info("Os **filtros da barra lateral não se aplicam a esta página**: o modelo foi treinado e testado em toda a base.")

# ================================================================ 1. Investigação
st.subheader("1. Investigação: as consultas marcadas para o mesmo dia")

res = inv[inv["bloco"] == "resumo"].set_index("grupo")
md, ca = res.loc["Mesmo dia"], res.loc["Com antecedência"]
c1, c2, c3 = st.columns(3)
c1.metric("Consultas marcadas para o mesmo dia", pct(md["pct_do_total"]))
c2.metric("Taxa de falta (mesmo dia)", pct(md["taxa"]))
c3.metric("Taxa de falta (demais consultas)", pct(ca["taxa"]))
st.caption("Uma parte enorme da base é do mesmo dia e quase não falta. Por isso saber se a consulta é do "
           "mesmo dia já separa bem quem falta de quem não falta. A **hipótese** é que parte dessas "
           "consultas seja registrada quando o paciente já está na unidade. Os três gráficos abaixo "
           "procuram sinais disso.")

aba_hora, aba_bairro, aba_outras = st.tabs(["Hora do agendamento", "Bairro", "Outras consultas no dia"])

with aba_hora:
    h = inv[inv["bloco"] == "hora"].sort_values(["categoria", "grupo"])
    f = go.Figure()
    for g, cor in zip(GRUPOS, [AZUL, LARANJA]):
        t = h[h["grupo"] == g]
        f.add_trace(go.Bar(name=g, x=t["categoria"], y=t["pct_do_total"], marker_color=cor,
                           marker_cornerradius=4,
                           hovertemplate="<b>%{x}</b><br>" + g + ": %{y:.1f}% das consultas<extra></extra>"))
    estilizar(f, titulo_y="% das consultas do grupo", altura=360)
    f.update_layout(barmode="group")
    f.update_xaxes(type="category", title_text="Hora em que a consulta foi agendada")
    mostrar(f)

    f = barras_agrupadas(h, x="categoria", grupo="grupo", ordem_grupo=GRUPOS,
                         titulo_x="Hora em que a consulta foi agendada", altura=360)
    mostrar(f, h[["grupo", "categoria", "consultas", "faltas", "taxa"]])

    hd = h[h["grupo"] == "Mesmo dia"].sort_values("pct_do_total", ascending=False).iloc[0]
    ha = h[h["grupo"] == "Com antecedência"].sort_values("pct_do_total", ascending=False).iloc[0]
    st.caption(f"A hora com mais agendamentos do mesmo dia é **{hd['categoria']}** "
               f"({pct(hd['pct_do_total'])} deles); nas demais consultas é **{ha['categoria']}** "
               f"({pct(ha['pct_do_total'])}). No gráfico de baixo, passe o mouse nas barras: horas com "
               "poucas consultas têm taxa pouco confiável.")
    n_com_hora = inv[inv["bloco"] == "horario_consulta"].iloc[0]["consultas"]
    if n_com_hora == 0:
        st.caption("**Limite dos dados:** a base traz a hora em que a consulta foi *agendada*, mas a data da "
                   "consulta vem sem horário. Por isso não dá para medir quanto tempo antes a consulta foi marcada.")

with aba_bairro:
    b = inv[inv["bloco"] == "bairro"]
    top = b[b["grupo"] == "Mesmo dia"].nlargest(10, "consultas").sort_values("consultas")
    f = go.Figure(go.Bar(x=top["pct_do_total"], y=top["categoria"], orientation="h",
                         marker_color=AZUL, marker_cornerradius=4,
                         text=[pct(v, 0) for v in top["pct_do_total"]], textposition="outside",
                         cliponaxis=False,
                         hovertemplate="<b>%{y}</b><br>%{x:.1f}% das consultas do bairro são do mesmo dia<extra></extra>"))
    estilizar(f, titulo_y="", altura=420)
    f.update_xaxes(title_text="% das consultas do bairro marcadas para o mesmo dia", showgrid=True,
                   range=[0, 105])
    f.update_yaxes(title_text="", type="category")

    demais = b[b["grupo"] == "Com antecedência"].set_index("categoria")["taxa"]
    tab_b = top.iloc[::-1][["categoria", "consultas", "taxa"]].copy()
    tab_b["demais"] = tab_b["categoria"].map(demais)
    tab_b["consultas"] = tab_b["consultas"].map(num)
    tab_b["taxa"] = tab_b["taxa"].map(lambda v: pct(v))
    tab_b["demais"] = tab_b["demais"].map(lambda v: traco(v, pct))
    tab_b.columns = ["Bairro", "Consultas do mesmo dia", "Taxa de falta (mesmo dia)",
                     "Taxa de falta (demais consultas)"]
    mostrar(f, tab_b, nome_tabela="Ver taxa de falta nesses bairros")
    st.caption(f"Os 10 bairros com mais consultas do mesmo dia. Nesses bairros, o mesmo dia vai de "
               f"**{pct(top['pct_do_total'].min())}** a **{pct(top['pct_do_total'].max())}** das consultas. "
               "Se a parcela do mesmo dia fosse muito maior em poucas unidades, isso indicaria "
               "atendimento sem hora marcada nelas; se for parecida, o padrão é geral.")

with aba_outras:
    o = inv[inv["bloco"] == "outras_consultas"].copy()
    ordem = ["0", "1", "2 ou mais"]
    o["categoria"] = o["categoria"].astype(str)
    o["_ord"] = o["categoria"].map({c: i for i, c in enumerate(ordem)})
    o = o.sort_values(["_ord", "grupo"])
    f = barras_agrupadas(o, x="categoria", grupo="grupo", ordem_grupo=GRUPOS,
                         titulo_x="Outras consultas do mesmo paciente no mesmo dia", altura=380)
    f.update_xaxes(categoryorder="array", categoryarray=ordem)
    mostrar(f, o[["grupo", "categoria", "consultas", "faltas", "taxa"]])
    com_outra = o[o["categoria"] != "0"].groupby("grupo")["pct_do_total"].sum()
    st.caption(f"Entre as consultas do mesmo dia, **{pct(com_outra.get('Mesmo dia', 0))}** têm outra consulta do "
               f"mesmo paciente no mesmo dia; nas demais, **{pct(com_outra.get('Com antecedência', 0))}**. "
               "Esta contagem só **descreve** a base: ela não é usada como variável do modelo.")

st.info(
    f"**O que a investigação mostra:** as consultas do mesmo dia são {pct(md['pct_do_total'])} da base e "
    f"faltam {pct(md['taxa'])}, contra {pct(ca['taxa'])} nas demais. Os gráficos **descrevem** essa "
    "diferença, mas sozinhos não provam vazamento: para provar, seria preciso saber se a consulta foi "
    "registrada com o paciente já na unidade, e a base não traz essa informação.")

# ================================================================ 2. Estratégias
st.subheader("2. Estratégias para reduzir a dependência de uma variável")
st.markdown(
    "Todas usam **Random Forest + SMOTE**, a mesma divisão por paciente e a mesma profundidade do modelo "
    "da página Previsão. Para cada uma medimos a **AUC** (quanto o modelo separa quem falta de quem "
    "comparece: 0,5 é acaso e 1 é perfeito) no teste inteiro e só nas **consultas com antecedência** "
    "(1 dia ou mais, as que podem receber lembrete por SMS), e **quanto da importância (SHAP) fica com a "
    "variável principal**.")

a = est[est["estrategia"] == "a"].iloc[0]
aud = est[est["auc_com_antecedencia"].notna()].copy()

# gráfico 1: AUC nas consultas com antecedência, com margem de erro
f = go.Figure(go.Bar(
    x=aud["nome"], y=aud["auc_com_antecedencia"], marker_color=AZUL, marker_cornerradius=4,
    error_y=dict(type="data", symmetric=False, color=TINTA_2, thickness=1.2, width=4,
                 array=aud["auc_ca_ic_sup"] - aud["auc_com_antecedencia"],
                 arrayminus=aud["auc_com_antecedencia"] - aud["auc_ca_ic_inf"]),
    text=[dec(v, 2) for v in aud["auc_com_antecedencia"]], textposition="inside",
    insidetextanchor="start", textfont=dict(color="white"),
    hovertemplate="<b>%{x}</b><br>AUC nas consultas com antecedência: %{y:.3f}<extra></extra>"))
estilizar(f, titulo_y="AUC nas consultas com antecedência", altura=400)
f.update_yaxes(range=[0.4, 0.8])
f.update_xaxes(type="category", tickangle=-20)
mostrar(f)
st.caption("As barras finas são o intervalo de 95% (bootstrap por paciente, os mesmos sorteios para todas "
           "as estratégias). O eixo começa em 0,4 para as diferenças aparecerem.")

# gráfico 2: % da importância que fica com a variável principal
f = go.Figure(go.Bar(
    x=est["nome"], y=est["pct_importancia_principal"], marker_color=LARANJA, marker_cornerradius=4,
    text=[f"{pct(v, 0)}<br>{vp}" for v, vp in zip(est["pct_importancia_principal"], est["variavel_principal"])],
    textposition="outside", cliponaxis=False,
    hovertemplate="<b>%{x}</b><br>Variável principal: %{customdata}<br>%{y:.1f}% da importância<extra></extra>",
    customdata=est["variavel_principal"]))
estilizar(f, titulo_y="% da importância na variável principal", altura=420)
f.update_yaxes(range=[0, max(est["pct_importancia_principal"].max() * 1.35, 10)])
f.update_xaxes(type="category", tickangle=-20)
mostrar(f)
st.caption("Quanto menor a barra, menos o modelo depende de uma variável só. Em cada estratégia a variável "
           "principal pode ser outra: o rótulo mostra qual é. As colunas de uma mesma variável (por exemplo, "
           "as faixas de antecedência) são somadas.")

# tabela completa
tab = est.copy()
tab["n_teste"] = tab["n_teste"].map(num)
tab["auc_total"] = tab["auc_total"].map(lambda v: dec(v, 3))
tab["auc_com_antecedencia"] = tab["auc_com_antecedencia"].map(lambda v: traco(v, lambda x: dec(x, 3)))
tab["variacao"] = [traco(d_, lambda x: f"{dec(x, 3)} ({dec(lo, 3)} a {dec(hi, 3)})")
                   for d_, lo, hi in zip(est["dif_vs_atual"], est["dif_ic_inf"], est["dif_ic_sup"])]
tab["pct_importancia_principal"] = tab["pct_importancia_principal"].map(lambda v: pct(v))
tab = tab[["nome", "escopo", "n_teste", "auc_total", "auc_com_antecedencia", "variacao",
           "variavel_principal", "pct_importancia_principal"]]
tab.columns = ["Estratégia", "Consultas avaliadas", "Consultas no teste", "AUC total",
               "AUC nas consultas com antecedência", "Variação em relação ao modelo atual (IC 95%)",
               "Variável principal", "% da importância na variável principal"]
st.dataframe(tab, hide_index=True)

with st.expander("Como ler cada estratégia"):
    st.markdown(
        "- **(a) Modelo atual:** ponto de partida.\n"
        "- **(b) Sem as consultas do mesmo dia:** treina e testa só com consultas marcadas com 1 dia ou mais, "
        "que são as que dá para lembrar por SMS. A AUC total dela é a AUC desse grupo, porque o modelo só "
        "existe para ele.\n"
        "- **(c) Sem a variável antecedência:** retira a variável. Se a importância apenas migrar para outra "
        "variável parecida, a dependência não diminuiu de verdade.\n"
        "- **(d) Dois modelos:** um para o mesmo dia e outro para as demais. A AUC total é a das duas "
        "previsões juntas, em todo o teste; a AUC com antecedência é a do segundo modelo.\n"
        "- **(e) Antecedência em faixas:** troca o número de dias por faixas (mesmo dia, 1 dia, 2-3 dias etc.).")

# ================================================================ 3. Conclusão
st.subheader("3. Conclusão")

cand = est[est["estrategia"].isin(CODIGOS_COMPARAVEIS)].copy()
cand["perde"] = cand["dif_ic_sup"] < 0     # perda comprovada: o IC inteiro da diferença fica abaixo de zero
cand["ganha"] = cand["dif_ic_inf"] > 0
sem_perda = cand[~cand["perde"]].sort_values("pct_importancia_principal")
melhor = sem_perda.iloc[0]
reduzem_mas_perdem = cand[(cand["pct_importancia_principal"] < a["pct_importancia_principal"]) & cand["perde"]]

if melhor["estrategia"] == "a":
    st.info(
        f"**Nenhuma alternativa reduziu a dependência sem perder desempenho.** No modelo atual, a variável "
        f"principal ({a['variavel_principal']}) concentra {pct(a['pct_importancia_principal'])} da importância, "
        "e nenhuma outra estratégia, sem perda comprovada de AUC nas consultas com antecedência, deixou a "
        "variável principal com uma fatia menor que essa.")
else:
    if melhor["ganha"]:
        efeito = "com **ganho comprovado** na AUC das consultas com antecedência"
    else:
        efeito = ("**sem perda comprovada** na AUC das consultas com antecedência (a diferença para o modelo "
                  "atual pode ser só acaso)")
    st.success(
        f"**{melhor['nome']}** é a estratégia que deixa o modelo menos dependente de uma variável só, {efeito}. "
        f"A variável principal ({melhor['variavel_principal']}) fica com {pct(melhor['pct_importancia_principal'])} "
        f"da importância, contra {pct(a['pct_importancia_principal'])} ({a['variavel_principal']}) no modelo atual. "
        f"Nas consultas com antecedência, a AUC vai de {dec(a['auc_com_antecedencia'], 3)} para "
        f"{dec(melhor['auc_com_antecedencia'], 3)} (variação de {dec(melhor['dif_vs_atual'], 3)}; intervalo de 95%: "
        f"{dec(melhor['dif_ic_inf'], 3)} a {dec(melhor['dif_ic_sup'], 3)}).")

if not reduzem_mas_perdem.empty:
    st.warning("**Reduzem a dependência, mas perdem desempenho comprovado nas consultas com antecedência:** "
               + "; ".join(f"{r['nome']} (principal: {r['variavel_principal']}, "
                           f"{pct(r['pct_importancia_principal'])})" for _, r in reduzem_mas_perdem.iterrows()) + ".")

melhor_auc = cand["auc_com_antecedencia"].max()
st.caption(f"Nas consultas com antecedência, a melhor AUC entre as estratégias é {dec(melhor_auc, 2)}: o desempenho "
           "continua moderado onde o lembrete por SMS seria usado. **Critério:** uma estratégia só é considerada "
           "pior que o modelo atual quando o intervalo de 95% da diferença de AUC fica inteiro abaixo de zero. "
           "A estratégia (d) entra na comparação pelo modelo das consultas com antecedência.")
st.caption("Uma variável muito importante **não prova vazamento**: pode ser um sinal legítimo, já que a "
           "antecedência é conhecida na hora do agendamento. Tirar uma variável também pode transferir o peso "
           "dela para outra parecida; por isso a tabela mostra qual é a variável principal em cada estratégia.")
