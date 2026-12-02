"""
Implementação 3 — Variáveis novas (PP2, previsão de faltas)

Pedido do professor: "precisamos implementar mais variáveis". Hoje a antecedência
domina o modelo. Este script cria variáveis novas usando SÓ o que já se sabia no
momento do agendamento (nada do futuro), testa isso automaticamente e mede o ganho
no Random Forest + SMOTE do treinar.py.

É independente: não importa código de outros arquivos de ml/ (o que precisa do
treinar.py foi copiado). Usa a MESMA divisão treino/teste por paciente.

Como rodar (na pasta do dashboard; leva alguns minutos):
    python ml/pp2_variaveis.py

Saída em ml/resultados/:
    variaveis_resumo.csv  AUC isolada (no teste) e taxa de falta por faixa (base toda) de cada variável
    variaveis_modelo.csv  métricas do modelo nos cenários "base" e "base + novas"

Regra de tempo: o AppointmentDay não tem hora (sempre 00:00); o ScheduledDay tem.
"Antes" = ScheduledDay ESTRITAMENTE menor que o da consulta atual (empates de horário
não contam, nem a própria linha). "Já ocorrida" = AppointmentDay anterior ao DIA do
agendamento (mesma regra do hist_n do treinar.py).
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "data" / "KaggleV2-May-2016.csv"
SAIDA = RAIZ / "ml" / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
SEMENTE = 42
T0 = time.time()

# variáveis do treinar.py (cenário "base")
NUM = ["Age", "lead", "hora_agend", "hist_n", "hist_falta", "hist_taxa"]
BINAR = ["M", "Scholarship", "Hipertensao", "Diabetes", "Alcoholism", "handcap_bin", "SMS_received"]

# variáveis novas
NOVAS_NUM = ["n_condicoes", "mes_consulta", "dia_mes", "lead_log", "faixa_lead", "dias_ultima",
             "pendentes", "varias_mesmo_dia", "faltas_30d", "faltas_60d", "movimento_unidade"]
NOVAS_CAT = ["dow_agend"]                       # nominal: vai para o one-hot, como o dow
NOVAS = NOVAS_NUM + NOVAS_CAT
ANTECEDENCIA = ["lead", "lead_log", "faixa_lead"]  # tudo que é a antecedência (para a % de importância)

# faixas da antecedência: as mesmas de utils/dados.py
ORDEM_ANTECEDENCIA = ["Mesmo dia", "1 dia", "2-3 dias", "4-7 dias", "8-14 dias",
                      "15-30 dias", "31-60 dias", "60+ dias"]
BINS_LEAD = [-1, 0, 1, 3, 7, 14, 30, 60, 1000]

EPOCA = pd.Timestamp("2015-01-01")  # origem para contar dias como inteiros
BIG = 100_000                       # separa pacientes na chave (paciente * BIG + dia)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- dados (copiado do treinar.py)
def carregar() -> pd.DataFrame:
    d = pd.read_csv(CSV).rename(columns={"No-show": "NoShow", "Hipertension": "Hipertensao"})
    d["ScheduledDay"] = pd.to_datetime(d["ScheduledDay"]).dt.tz_localize(None)
    d["AppointmentDay"] = pd.to_datetime(d["AppointmentDay"]).dt.tz_localize(None)
    d = d[d["Age"] >= 0].copy()                      # 1 registro com idade -1
    d["falta"] = (d["NoShow"] == "Yes").astype(int)
    d["sched_date"] = d["ScheduledDay"].dt.normalize()
    d["lead"] = (d["AppointmentDay"].dt.normalize() - d["sched_date"]).dt.days
    d["dow"] = d["AppointmentDay"].dt.dayofweek
    d["hora_agend"] = d["ScheduledDay"].dt.hour
    d["M"] = (d["Gender"] == "M").astype(int)
    d["handcap_bin"] = (d["Handcap"] > 0).astype(int)  # deficiência: 0-4 vira sim/não
    return d


def preparar(d: pd.DataFrame) -> pd.DataFrame:
    """Preparação da função previsao() do treinar.py (copiada sem mudanças)."""
    d = d[d.lead >= 0].copy().reset_index(drop=True)   # remove 5 consultas anteriores ao agendamento
    # histórico do paciente: só consultas cujo dia já tinha passado no agendamento (sem vazamento)
    d["hist_n"] = 0
    d["hist_falta"] = 0
    for _, gdf in d.groupby("PatientId"):
        if len(gdf) == 1:
            continue
        ap = gdf.AppointmentDay.dt.normalize().values
        ordem = np.argsort(ap)
        aps = ap[ordem]
        cf = np.concatenate([[0], np.cumsum(gdf.falta.values[ordem])])
        k = np.searchsorted(aps, gdf.sched_date.values, side="left")
        d.loc[gdf.index, "hist_n"] = k
        d.loc[gdf.index, "hist_falta"] = cf[k]
    d["hist_taxa"] = np.where(d.hist_n > 0, d.hist_falta / d.hist_n.clip(lower=1), 0.0)
    return d


# ---------------------------------------------------------------- variáveis novas
def novas_variaveis(d: pd.DataFrame) -> pd.DataFrame:
    """Calcula as variáveis novas (vetorizado). Devolve um DataFrame com o mesmo índice de d."""
    n = pd.DataFrame(index=d.index)

    # Dados da PRÓPRIA linha, preenchidos no momento da marcação: não olham outras consultas.
    # n_condicoes: condições de saúde do cadastro do paciente.
    n["n_condicoes"] = (d.Hipertensao + d.Diabetes + d.Alcoholism + d.handcap_bin).astype(int)
    # dow_agend: o dia da semana em que o paciente está marcando é o "agora".
    n["dow_agend"] = d.ScheduledDay.dt.dayofweek.astype(int)
    # mes_consulta / dia_mes: a data da consulta é escolhida na própria marcação.
    n["mes_consulta"] = d.AppointmentDay.dt.month.astype(int)
    n["dia_mes"] = d.AppointmentDay.dt.day.astype(int)
    # lead_log / faixa_lead: só transformam a antecedência, que já se sabe ao marcar.
    n["lead_log"] = np.log1p(d.lead.to_numpy())
    n["faixa_lead"] = pd.cut(d.lead, bins=BINS_LEAD, labels=False).astype(int)

    # Histórico do paciente: eventos = consultas do mesmo paciente ordenadas por (paciente, dia).
    # Uma consulta só conta como "já ocorrida" se o dia dela é ANTERIOR ao dia do agendamento,
    # então a presença/falta dela já era conhecida quando o paciente marcou esta.
    pac = pd.factorize(d.PatientId)[0].astype(np.int64)
    dia_ap = (d.AppointmentDay.dt.normalize() - EPOCA).dt.days.to_numpy().astype(np.int64)
    dia_ag = (d.sched_date - EPOCA).dt.days.to_numpy().astype(np.int64)
    assert dia_ag.min() - 60 >= 0 and max(dia_ap.max(), dia_ag.max()) < BIG
    chave = pac * BIG + dia_ap
    ordem = np.argsort(chave, kind="stable")
    ev, ev_dia = chave[ordem], dia_ap[ordem]
    cf = np.concatenate([[0], np.cumsum(d.falta.to_numpy()[ordem])])
    inicio = np.searchsorted(ev, pac * BIG, side="left")             # 1º evento do paciente
    k = np.searchsorted(ev, pac * BIG + dia_ag, side="left")         # eventos com dia < dia do agendamento
    ja_ocorridas = k - inicio
    n["_hist_n"] = ja_ocorridas   # só para conferir com o hist_n do treinar.py (removida depois)

    # dias_ultima: dias desde a última consulta JÁ OCORRIDA (dia < dia do agendamento).
    # Sem consulta anterior: -1. Não dá para usar 0 (0 seria "consulta no mesmo dia", que não
    # conta como ocorrida) nem deixar vazio (o modelo não aceita NaN). Como todo valor real é
    # >= 1, o -1 fica separado de todos e a árvore isola "primeira vez" com um único corte.
    ultimo = ev_dia[np.maximum(k - 1, 0)]
    n["dias_ultima"] = np.where(ja_ocorridas > 0, dia_ag - ultimo, -1).astype(int)

    # faltas_30d / faltas_60d: faltas em consultas com dia em [agendamento - janela, agendamento).
    # Só consultas que já aconteceram, cujo resultado era conhecido ao marcar.
    for janela in (30, 60):
        j = np.searchsorted(ev, pac * BIG + dia_ag - janela, side="left")
        n[f"faltas_{janela}d"] = (cf[k] - cf[j]).astype(int)

    # pendentes: consultas do paciente agendadas ANTES (ScheduledDay estritamente menor) que
    # ainda não tinham ocorrido. rank(method="min") - 1 = nº de linhas com horário estritamente
    # menor (empates e a própria linha não contam). Toda consulta já ocorrida foi agendada antes
    # (lead >= 0), então pendentes = agendadas antes - já ocorridas.
    agendadas_antes = d.groupby("PatientId").ScheduledDay.rank(method="min").to_numpy() - 1
    n["pendentes"] = (agendadas_antes - ja_ocorridas).astype(int)

    # varias_mesmo_dia: outras consultas do paciente no MESMO dia, agendadas antes desta.
    # Usa só a agenda já existente no momento da marcação.
    n["varias_mesmo_dia"] = (d.groupby(["PatientId", "AppointmentDay"]).ScheduledDay
                             .rank(method="min") - 1).astype(int)

    # movimento_unidade: consultas do mesmo bairro e mesmo dia já agendadas antes desta
    # (o quanto a agenda da unidade estava cheia quando o paciente marcou; nada posterior conta).
    n["movimento_unidade"] = (d.groupby(["Neighbourhood", "AppointmentDay"]).ScheduledDay
                              .rank(method="min") - 1).astype(int)
    return n


def teste_vazamento(d: pd.DataFrame, nv: pd.DataFrame):
    """Corta o "futuro" de uma cópia e confere que nada muda no passado."""
    rng = np.random.RandomState(SEMENTE)
    pacs = rng.choice(d.PatientId.unique(), 5000, replace=False)
    # pacientes com várias consultas são os que importam para as variáveis de histórico
    multi = d.PatientId.value_counts()
    multi = multi[multi >= 3].index.to_numpy()
    pacs = np.union1d(pacs, rng.choice(multi, min(3000, len(multi)), replace=False))
    for q in (0.25, 0.5, 0.75):
        corte = d.ScheduledDay.quantile(q)
        futuro = d.PatientId.isin(pacs) & (d.ScheduledDay > corte)
        copia = d[~futuro]
        nv2 = novas_variaveis(copia)
        linhas = copia.index[copia.PatientId.isin(pacs)]   # linhas da amostra anteriores ao corte
        for c in NOVAS:
            a, b = nv.loc[linhas, c].to_numpy(), nv2.loc[linhas, c].to_numpy()
            dif = int((~np.isclose(a, b)).sum())
            assert dif == 0, (f"VAZAMENTO: a variável '{c}' mudou em {dif} linhas anteriores ao corte "
                              f"{corte} quando as consultas posteriores foram removidas.")
        # o teste é sensível? uma variável que sabidamente usa o futuro precisa ser pega
        vaz_a = d.loc[linhas].PatientId.map(d.PatientId.value_counts()).to_numpy()
        vaz_b = copia.loc[linhas].PatientId.map(copia.PatientId.value_counts()).to_numpy()
        assert (vaz_a != vaz_b).any(), "o teste de vazamento não detectou uma variável vazada de propósito"
        log(f"teste anti-vazamento ok (corte {corte:%d/%m/%Y %H:%M}, {int(futuro.sum())} consultas "
            f"futuras removidas, {len(linhas)} linhas conferidas)")


# ---------------------------------------------------------------- AUC isolada e faixas
def auc_isolada(y, x):
    a = roc_auc_score(y, x)
    return max(a, 1 - a), ("maior valor -> mais falta" if a >= 0.5 else "menor valor -> mais falta")


def faixas(var: str, x: pd.Series) -> pd.Series:
    """Rótulo de faixa de cada linha, para a tabela de taxa de falta."""
    dias = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]
    meses = {4: "Abril", 5: "Maio", 6: "Junho"}
    if var == "dow_agend":
        return x.map(dict(enumerate(dias)))
    if var == "mes_consulta":
        return x.map(meses)
    if var == "faixa_lead":
        return x.map(dict(enumerate(ORDEM_ANTECEDENCIA)))
    if var in ("n_condicoes", "pendentes", "varias_mesmo_dia", "faltas_30d", "faltas_60d"):
        return x.clip(upper=3).map(lambda v: "3 ou mais" if v >= 3 else str(int(v)))
    if var == "lead_log":   # mostra em dias (lead_log = log(1 + dias))
        x = np.expm1(x).round().astype(int)
    rot = pd.Series(index=x.index, dtype=object)
    resto = x
    if var == "dias_ultima":
        rot[x == -1] = "sem consulta anterior"
        resto = x[x != -1]
    q = pd.qcut(resto, 5, duplicates="drop")      # contínuas: faixas por quantis
    lim = resto.groupby(q, observed=True).agg(["min", "max"])
    nome = {i: (f"{int(r['min'])}" if r["min"] == r["max"] else f"{int(r['min'])} a {int(r['max'])}")
            for i, r in lim.iterrows()}
    unid = " dias" if var in ("lead", "lead_log", "dias_ultima") else ""
    rot[resto.index] = q.map(lambda i: nome[i] + unid).astype(object)
    return rot


def ordem_faixas(var: str, rot: pd.Series, x: pd.Series) -> list:
    """Ordem das faixas no CSV: pelo menor valor de cada faixa."""
    return rot.groupby(rot).apply(lambda s: x[s.index].min()).sort_values().index.tolist()


# ---------------------------------------------------------------- modelo (copiado do treinar.py)
def montar(num, binar, cat, profundidade):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),     # padronização ajustada só no treino (dentro do pipeline)
        ("bin", "passthrough", binar),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("te", TargetEncoder(target_type="binary", random_state=SEMENTE), ["Neighbourhood"])])
    return Pipeline([
        ("prep", prep),
        ("smote", SMOTE(random_state=SEMENTE)),   # SMOTE só dentro do treino
        ("clf", RandomForestClassifier(300, max_depth=profundidade, min_samples_leaf=20,
                                       n_jobs=2, random_state=SEMENTE))])


def importancia_por_variavel(m, num, binar, cat) -> pd.Series:
    """feature_importances_ do RF somada por variável original (one-hot volta a ser 1 variável)."""
    pre, rf = m.named_steps["prep"], m.named_steps["clf"]
    orig = list(num) + list(binar)
    for c, cats in zip(cat, pre.named_transformers_["oh"].categories_):
        orig += [c] * len(cats)
    orig += ["Neighbourhood"]
    imp = pd.Series(rf.feature_importances_, index=orig)
    assert len(imp) == rf.n_features_in_
    imp = imp.groupby(level=0).sum()
    return imp / imp.sum() * 100


# ---------------------------------------------------------------- principal
def main():
    bruto = carregar()
    log("linhas", len(bruto), "taxa de falta", round(bruto.falta.mean() * 100, 2), "%")
    d = preparar(bruto)
    log("após remover lead < 0:", len(d), "taxa de falta", round(d.falta.mean() * 100, 2), "%")

    nv = novas_variaveis(d)
    assert (nv["_hist_n"].to_numpy() == d.hist_n.to_numpy()).all(), \
        "a contagem vetorizada de consultas já ocorridas não bate com o hist_n do treinar.py"
    nv = nv.drop(columns="_hist_n")
    assert (nv.pendentes >= 0).all() and (nv.dias_ultima[nv.dias_ultima != -1] >= 1).all()
    assert (nv.faltas_30d <= nv.faltas_60d).all() and (nv.faltas_60d <= d.hist_falta).all()
    log("variáveis novas calculadas")
    teste_vazamento(d, nv)
    d = pd.concat([d, nv], axis=1)

    # mesma divisão do treinar.py: GroupShuffleSplit por paciente, mesma ordem de linhas
    grp, y = d.PatientId.values, d.falta.values
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEMENTE).split(d, y, grp))
    assert not (set(grp[tr]) & set(grp[te])), "há paciente no treino e no teste ao mesmo tempo"
    log("treino", len(tr), "teste", len(te), "| pacientes em comum: 0")
    dtr, dte, ytr, yte = d.iloc[tr], d.iloc[te], y[tr], y[te]

    # ---------- resumo: AUC isolada (teste) + taxa de falta por faixa (base toda)
    linhas = []
    taxa_dow_treino = dtr.groupby("dow_agend").falta.mean()
    for var in ["lead"] + NOVAS:
        if var == "dow_agend":
            # nominal: o "valor" é a taxa de falta do dia no TREINO (ordem crescente não tem sentido)
            score = dte.dow_agend.map(taxa_dow_treino).fillna(ytr.mean())
            auc, sentido = auc_isolada(yte, score)
            sentido = "dias com mais falta no treino -> mais falta"
        else:
            auc, sentido = auc_isolada(yte, dte[var])
        rot = faixas(var, d[var])
        x = d.lead if var == "lead" else d[var]
        t = d.groupby(rot).falta.agg(consultas="size", faltas="sum")
        t = t.loc[ordem_faixas(var, rot, x)]
        for faixa, r in t.iterrows():
            linhas.append({"variavel": var, "nova": int(var != "lead"), "faixa": faixa,
                           "consultas": int(r.consultas), "faltas": int(r.faltas),
                           "taxa_falta": r.faltas / r.consultas * 100,
                           "auc_isolada": auc, "sentido": sentido})
        log(f"AUC isolada {var:18s} {auc:.4f}  ({sentido})")
    pd.DataFrame(linhas).round(4).to_csv(SAIDA / "variaveis_resumo.csv", index=False)
    log("variaveis_resumo.csv salvo")

    # ---------- modelo: base x base + novas
    prof = json.load(open(SAIDA / "modelo_final.json", encoding="utf-8"))["profundidade_rf"]
    ref = pd.read_csv(SAIDA / "modelos_teste.csv")
    auc_ref = float(ref.loc[ref.modelo == "Random Forest + SMOTE", "auc"].iloc[0])
    log("profundidade do RF (modelo_final.json):", prof)

    pacientes = d.groupby("PatientId").size()
    contexto = {
        "pct_pacientes_2mais": float((pacientes >= 2).mean() * 100),
        "dias_consultas": int((d.AppointmentDay.max() - d.AppointmentDay.min()).days + 1),
        "n_teste": int(len(te)), "n_teste_lead1": int((dte.lead >= 1).sum()),
    }
    contexto["semanas_consultas"] = contexto["dias_consultas"] / 7
    log("pacientes com 2+ consultas:", round(contexto["pct_pacientes_2mais"], 1), "% | período das consultas:",
        contexto["dias_consultas"], "dias")

    cenarios = {
        "base": (NUM, BINAR, ["dow"]),
        "base + novas": (NUM + NOVAS_NUM, BINAR, ["dow"] + NOVAS_CAT),
    }
    res = []
    for nome, (num, binar, cat) in cenarios.items():
        cols = num + binar + cat + ["Neighbourhood"]
        m = montar(num, binar, cat, prof).fit(dtr[cols], ytr)
        p = m.predict_proba(dte[cols])[:, 1]
        pt = m.predict_proba(dtr[cols])[:, 1]
        yp = (p >= .5).astype(int)
        l1 = (dte.lead >= 1).to_numpy()
        imp = importancia_por_variavel(m, num, binar, cat)
        res.append({
            "cenario": nome, "n_variaveis": len(cols),
            "auc": roc_auc_score(yte, p), "auc_lead1": roc_auc_score(yte[l1], p[l1]),
            "recall_falta": recall_score(yte, yp), "precisao_falta": precision_score(yte, yp, zero_division=0),
            "f1_falta": f1_score(yte, yp), "auc_treino": roc_auc_score(ytr, pt),
            "pct_imp_lead": float(imp.get("lead", 0)),
            "pct_imp_antecedencia": float(imp.reindex(ANTECEDENCIA).fillna(0).sum()),
            "importancias": json.dumps(imp.sort_values(ascending=False).round(3).to_dict(), ensure_ascii=False),
            "auc_ref_modelos_teste": auc_ref, **contexto})
        r = res[-1]
        log(f"{nome}: AUC {r['auc']:.4f} | AUC lead>=1 {r['auc_lead1']:.4f} | recall {r['recall_falta']:.3f} "
            f"| precisão {r['precisao_falta']:.3f} | F1 {r['f1_falta']:.3f} "
            f"| importância da antecedência {r['pct_imp_antecedencia']:.1f}%")
        if nome == "base":
            dif = r["auc"] - auc_ref
            log(f"conferência: AUC base {r['auc']:.4f} x {auc_ref:.4f} do modelos_teste.csv (diferença {dif:+.4f})")
            if abs(dif) > 0.005:
                log("ATENÇÃO: o cenário base difere do modelos_teste.csv em mais de 0,005. Verifique a preparação.")
    pd.DataFrame(res).round(4).to_csv(SAIDA / "variaveis_modelo.csv", index=False)
    log("variaveis_modelo.csv salvo")
    log(f"FIM — tempo total {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
