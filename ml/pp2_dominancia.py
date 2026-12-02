"""
Variável dominante: vazamento e estratégias (PISI 3, PP2) — gera os resultados lidos
pela página 10 (Robustez do modelo) do dashboard.

Pergunta: a antecedência pesa MUITO mais que as outras variáveis? Isso pode ser vazamento?
O que o script faz:
  1) investiga as consultas marcadas para o MESMO DIA (hora do agendamento, bairro e
     outras consultas do paciente no mesmo dia);
  2) compara 5 estratégias, todas com Random Forest + SMOTE e a mesma divisão por paciente
     do ml/treinar.py (80/20, random_state=42), medindo para cada uma:
       - AUC no teste (total);
       - AUC só nas consultas com antecedência (1 dia ou mais);
       - % da importância (SHAP) que fica com a variável principal.

Como rodar (uma vez, na pasta do dashboard; leva alguns minutos):
    python ml/pp2_dominancia.py
Antes, ml/resultados/modelo_final.json precisa existir (gerado pelo ml/treinar.py):
dele sai só a profundidade da Random Forest escolhida lá, para o modelo atual ser o mesmo.

Saída em ml/resultados/:
    dominancia.csv               tabela das estratégias (1 linha por modelo)
    dominancia_investigacao.csv  investigação das consultas do mesmo dia

Tudo é calculado a partir do CSV original em data/. Nada é digitado à mão.
Este script NÃO importa código de outros arquivos do ml/.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "data" / "KaggleV2-May-2016.csv"
SAIDA = RAIZ / "ml" / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
SEMENTE = 42
N_BOOT = 300          # sorteios do bootstrap por paciente (o mesmo número do treinar.py)
N_SHAP = 2000         # consultas do teste usadas no SHAP (o mesmo número do treinar.py)
T0 = time.time()

# Faixas de antecedência (mesmas do utils/dados.py; copiadas, não importadas)
FAIXAS = ["Mesmo dia", "1 dia", "2-3 dias", "4-7 dias", "8-14 dias",
          "15-30 dias", "31-60 dias", "60+ dias"]
LIMITES_FAIXAS = [-1, 0, 1, 3, 7, 14, 30, 60, 1000]

# Variáveis do modelo (as mesmas do treinar.py)
NUM = ["Age", "lead", "hora_agend", "hist_n", "hist_falta", "hist_taxa"]
BIN = ["M", "Scholarship", "Hipertensao", "Diabetes", "Alcoholism", "handcap_bin", "SMS_received"]
NUM_SEM_LEAD = [c for c in NUM if c != "lead"]

ROTULOS = {"Age": "Idade", "lead": "Antecedência (dias)", "hora_agend": "Hora do agendamento",
           "hist_n": "Consultas anteriores", "hist_falta": "Faltas anteriores",
           "hist_taxa": "Taxa de faltas anterior", "M": "Sexo masculino",
           "Scholarship": "Bolsa Família", "Hipertensao": "Hipertensão", "Diabetes": "Diabetes",
           "Alcoholism": "Alcoolismo", "handcap_bin": "Deficiência", "SMS_received": "SMS recebido",
           "dow": "Dia da semana", "faixa_lead": "Antecedência (faixa)", "Neighbourhood": "Bairro"}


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
    """Mesma preparação do treinar.py (função previsao): histórico do paciente sem usar o futuro."""
    d = d[d.lead >= 0].copy().reset_index(drop=True)   # remove 5 consultas anteriores ao agendamento
    # histórico: só consultas cujo dia já tinha passado no momento do agendamento (sem vazamento)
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
    # antecedência em faixas (usada só na estratégia e)
    d["faixa_lead"] = pd.cut(d["lead"], bins=LIMITES_FAIXAS, labels=FAIXAS).astype(str)
    return d


def ler_profundidade_rf() -> int:
    """Profundidade da Random Forest escolhida pelo treinar.py (validação cruzada, só no treino)."""
    arq = SAIDA / "modelo_final.json"
    if not arq.exists():
        raise SystemExit("Não achei ml/resultados/modelo_final.json. Rode `python ml/treinar.py` antes.")
    meta = json.load(open(arq, encoding="utf-8", errors="replace"))
    nome = str(meta.get("modelo_final", ""))
    if "Random Forest" not in nome or "SMOTE" not in nome:
        log("ATENÇÃO: o modelo final do treinar.py não é Random Forest + SMOTE:", nome)
    return int(meta["profundidade_rf"])


# ---------------------------------------------------------------- 1) investigação do mesmo dia
def agregar(df: pd.DataFrame, chaves: list) -> pd.DataFrame:
    t = df.groupby(chaves, observed=True)["falta"].agg(consultas="count", faltas="sum").reset_index()
    t["taxa"] = t["faltas"] / t["consultas"] * 100
    return t


def investigar(d: pd.DataFrame) -> None:
    """Compara as consultas do mesmo dia (lead = 0) com as demais. É só descrição:
    nada daqui entra como variável do modelo."""
    d = d.copy()
    d["grupo"] = np.where(d["lead"] == 0, "Mesmo dia", "Com antecedência")
    colunas = ["bloco", "grupo", "categoria", "consultas", "faltas", "taxa", "pct_do_total"]
    blocos = []

    # resumo: quanto da base é do mesmo dia e quanto cada grupo falta
    t = agregar(d, ["grupo"])
    t["categoria"] = "Todas"
    t["pct_do_total"] = t["consultas"] / len(d) * 100
    t["bloco"] = "resumo"
    blocos.append(t[colunas])
    blocos.append(pd.DataFrame([{
        "bloco": "resumo", "grupo": "Todas", "categoria": "Todas", "consultas": len(d),
        "faltas": int(d["falta"].sum()), "taxa": d["falta"].mean() * 100, "pct_do_total": 100.0}]))

    # a data da consulta traz horário? (se não trouxer, não dá para medir "quanto antes" foi marcada)
    com_hora = int((d["AppointmentDay"] != d["AppointmentDay"].dt.normalize()).sum())
    blocos.append(pd.DataFrame([{
        "bloco": "horario_consulta", "grupo": "Todas",
        "categoria": "Consultas com horário no campo da data da consulta",
        "consultas": com_hora, "faltas": 0, "taxa": 0.0, "pct_do_total": com_hora / len(d) * 100}]))

    # hora do agendamento: distribuição (% do grupo) e taxa de falta por hora
    t = agregar(d, ["grupo", "hora_agend"])
    t["categoria"] = t["hora_agend"].map(lambda h: f"{int(h):02d}h")
    t["pct_do_total"] = t["consultas"] / t.groupby("grupo")["consultas"].transform("sum") * 100
    t["bloco"] = "hora"
    blocos.append(t[colunas])

    # bairro: % das consultas do bairro que pertence a cada grupo, e taxa de falta
    t = agregar(d, ["Neighbourhood", "grupo"])
    t["categoria"] = t["Neighbourhood"]
    t["pct_do_total"] = t["consultas"] / t.groupby("Neighbourhood")["consultas"].transform("sum") * 100
    t["bloco"] = "bairro"
    blocos.append(t[colunas])

    # outras consultas do mesmo paciente no mesmo dia da consulta (0, 1, 2 ou mais)
    outras = d.groupby(["PatientId", d["AppointmentDay"].dt.normalize()])["falta"].transform("size") - 1
    d["categoria_outras"] = np.minimum(outras, 2).map({0: "0", 1: "1", 2: "2 ou mais"})
    t = agregar(d, ["grupo", "categoria_outras"]).rename(columns={"categoria_outras": "categoria"})
    t["pct_do_total"] = t["consultas"] / t.groupby("grupo")["consultas"].transform("sum") * 100
    t["bloco"] = "outras_consultas"
    blocos.append(t[colunas])

    inv = pd.concat(blocos, ignore_index=True)
    inv.round(4).to_csv(SAIDA / "dominancia_investigacao.csv", index=False)
    md = inv[(inv.bloco == "resumo") & (inv.grupo == "Mesmo dia")].iloc[0]
    ca = inv[(inv.bloco == "resumo") & (inv.grupo == "Com antecedência")].iloc[0]
    log(f"mesmo dia: {md.pct_do_total:.1f}% das consultas, falta {md.taxa:.1f}% "
        f"(demais: {ca.taxa:.1f}%)")
    log("consultas com horário na data da consulta:", com_hora)
    log("investigação ok")


# ---------------------------------------------------------------- 2) estratégias
def montar_modelo(num: list, cat: list, profundidade: int) -> Pipeline:
    """Mesmo pipeline do treinar.py: padroniza o numérico, one-hot no que é categoria,
    target encoding no bairro, SMOTE só no treino e Random Forest."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("bin", "passthrough", BIN),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("te", TargetEncoder(target_type="binary", random_state=SEMENTE), ["Neighbourhood"])])
    return Pipeline([
        ("prep", prep),
        ("smote", SMOTE(random_state=SEMENTE)),
        ("clf", RandomForestClassifier(300, max_depth=profundidade, min_samples_leaf=20,
                                       n_jobs=2, random_state=SEMENTE))])


def importancia(modelo: Pipeline, X_te: pd.DataFrame, num: list, cat: list):
    """Importância média |SHAP| por VARIÁVEL de origem (colunas one-hot da mesma variável são
    somadas, senão uma variável dividida em várias colunas pareceria menos importante).
    Devolve (nome da variável principal, % da importância total que ela tem)."""
    import shap
    pre, rf = modelo.named_steps["prep"], modelo.named_steps["clf"]
    origem = [ROTULOS[c] for c in num] + [ROTULOS[c] for c in BIN]
    for c, categorias in zip(cat, pre.named_transformers_["oh"].categories_):
        origem += [ROTULOS[c]] * len(categorias)
    origem.append(ROTULOS["Neighbourhood"])

    Xt = np.asarray(pre.transform(X_te))
    idx = np.random.RandomState(SEMENTE).choice(len(Xt), min(N_SHAP, len(Xt)), replace=False)
    sv = shap.TreeExplainer(rf).shap_values(Xt[idx], check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    imp = pd.Series(np.abs(sv).mean(0)).groupby(origem).sum().sort_values(ascending=False)
    return imp.index[0], float(imp.iloc[0] / imp.sum() * 100)


def bootstrap_por_paciente(y, grupos, probas: dict, ref: str) -> dict:
    """Intervalo de 95% da AUC de cada estratégia e da diferença para a estratégia `ref`
    (modelo atual). Sorteia PACIENTES com reposição e usa o mesmo sorteio em todas as
    estratégias, para a diferença ser comparável (bootstrap pareado)."""
    listas = list(pd.Series(np.arange(len(grupos))).groupby(grupos).indices.values())
    rng = np.random.RandomState(SEMENTE)
    aucs = {k: [] for k in probas}
    for _ in range(N_BOOT):
        sel = np.concatenate([listas[i] for i in rng.randint(0, len(listas), len(listas))])
        yb = y[sel]
        for k, p in probas.items():
            aucs[k].append(roc_auc_score(yb, p[sel]))
    saida = {}
    for k, v in aucs.items():
        v = np.array(v)
        dif = v - np.array(aucs[ref])
        saida[k] = {"auc_ca_ic_inf": np.percentile(v, 2.5), "auc_ca_ic_sup": np.percentile(v, 97.5),
                    "dif_ic_inf": np.percentile(dif, 2.5), "dif_ic_sup": np.percentile(dif, 97.5)}
    return saida


def estrategias(d: pd.DataFrame, profundidade: int) -> None:
    X = d[NUM + BIN + ["dow", "faixa_lead", "Neighbourhood"]].copy()
    y, grp = d.falta.values, d.PatientId.values

    # treino/teste separados POR PACIENTE (idêntico ao treinar.py: mesma base, mesma semente)
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEMENTE).split(X, y, grp))
    assert not (set(grp[tr]) & set(grp[te]))
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
    gte = grp[te]
    log("treino", len(tr), "teste", len(te), "| profundidade RF", profundidade)

    ca_tr = Xtr["lead"].values >= 1      # consultas com antecedência (1 dia ou mais)
    ca_te = Xte["lead"].values >= 1
    y_ca, g_ca = yte[ca_te], gte[ca_te]

    linhas, p_ca = [], {}

    def registrar(cod, nome, escopo, n_teste, auc_total, p_sub, var, pct):
        """p_sub = probabilidades nas consultas com antecedência do teste (ou None)."""
        auc_ca = roc_auc_score(y_ca, p_sub) if p_sub is not None else np.nan
        if p_sub is not None:
            p_ca[cod] = p_sub
        linhas.append({"estrategia": cod, "nome": nome, "escopo": escopo, "n_teste": int(n_teste),
                       "auc_total": auc_total, "auc_com_antecedencia": auc_ca,
                       "variavel_principal": var, "pct_importancia_principal": pct})
        log(f"{nome}: AUC total {auc_total:.3f} | AUC com antecedência {auc_ca:.3f} | "
            f"principal: {var} ({pct:.1f}%)")

    ESC_TODAS = "Todas as consultas"
    ESC_CA = "Só consultas com antecedência (1 dia ou mais)"

    # (a) modelo atual
    m = montar_modelo(NUM, ["dow"], profundidade).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    var, pct = importancia(m, Xte, NUM, ["dow"])
    registrar("a", "(a) Modelo atual", ESC_TODAS, len(yte), roc_auc_score(yte, p), p[ca_te], var, pct)
    # conferência com os números do guia: AUC só da antecedência, sem modelo
    log("conferência: AUC só da antecedência (sem modelo):",
        round(roc_auc_score(yte, Xte["lead"].values), 3), "| só nas consultas com antecedência:",
        round(roc_auc_score(y_ca, Xte["lead"].values[ca_te]), 3))

    # (b) sem as consultas do mesmo dia (treina e testa só com antecedência >= 1 dia)
    m = montar_modelo(NUM, ["dow"], profundidade).fit(Xtr[ca_tr], ytr[ca_tr])
    p = m.predict_proba(Xte[ca_te])[:, 1]
    var, pct = importancia(m, Xte[ca_te], NUM, ["dow"])
    auc = roc_auc_score(y_ca, p)   # o modelo só existe para esse grupo: AUC total = AUC desse grupo
    registrar("b", "(b) Sem as consultas do mesmo dia", ESC_CA, ca_te.sum(), auc, p, var, pct)

    # (c) sem a variável antecedência
    m = montar_modelo(NUM_SEM_LEAD, ["dow"], profundidade).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    var, pct = importancia(m, Xte, NUM_SEM_LEAD, ["dow"])
    registrar("c", "(c) Sem a variável antecedência", ESC_TODAS, len(yte),
              roc_auc_score(yte, p), p[ca_te], var, pct)

    # (d) dois modelos: um para o mesmo dia, outro para as consultas com antecedência
    #     (no modelo do mesmo dia a antecedência é sempre 0, então ela não entra)
    m_sd = montar_modelo(NUM_SEM_LEAD, ["dow"], profundidade).fit(Xtr[~ca_tr], ytr[~ca_tr])
    m_ca = montar_modelo(NUM, ["dow"], profundidade).fit(Xtr[ca_tr], ytr[ca_tr])
    p_d = np.zeros(len(yte))
    p_d[~ca_te] = m_sd.predict_proba(Xte[~ca_te])[:, 1]
    p_d[ca_te] = m_ca.predict_proba(Xte[ca_te])[:, 1]
    auc_d = roc_auc_score(yte, p_d)          # AUC das duas previsões juntas, em todo o teste
    var, pct = importancia(m_sd, Xte[~ca_te], NUM_SEM_LEAD, ["dow"])
    registrar("d_mesmo", "(d) Dois modelos: mesmo dia", "Só consultas do mesmo dia",
              (~ca_te).sum(), auc_d, None, var, pct)
    var, pct = importancia(m_ca, Xte[ca_te], NUM, ["dow"])
    registrar("d_ant", "(d) Dois modelos: com antecedência", ESC_CA, ca_te.sum(),
              auc_d, p_d[ca_te], var, pct)

    # (e) antecedência em faixas em vez do número de dias
    m = montar_modelo(NUM_SEM_LEAD, ["dow", "faixa_lead"], profundidade).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    var, pct = importancia(m, Xte, NUM_SEM_LEAD, ["dow", "faixa_lead"])
    registrar("e", "(e) Antecedência em faixas", ESC_TODAS, len(yte),
              roc_auc_score(yte, p), p[ca_te], var, pct)

    # margem de erro da AUC nas consultas com antecedência e da diferença para o modelo atual
    ic = bootstrap_por_paciente(y_ca, g_ca, p_ca, ref="a")
    for lin in linhas:
        lin.update(ic.get(lin["estrategia"], {k: np.nan for k in
                   ["auc_ca_ic_inf", "auc_ca_ic_sup", "dif_ic_inf", "dif_ic_sup"]}))
        lin["dif_vs_atual"] = (lin["auc_com_antecedencia"] - linhas[0]["auc_com_antecedencia"]
                               if lin["estrategia"] in ic else np.nan)

    colunas = ["estrategia", "nome", "escopo", "n_teste", "auc_total", "auc_com_antecedencia",
               "auc_ca_ic_inf", "auc_ca_ic_sup", "dif_vs_atual", "dif_ic_inf", "dif_ic_sup",
               "variavel_principal", "pct_importancia_principal"]
    pd.DataFrame(linhas)[colunas].round(4).to_csv(SAIDA / "dominancia.csv", index=False)
    log("estratégias ok")


if __name__ == "__main__":
    base = carregar()
    log("linhas", len(base), "taxa de falta", round(base.falta.mean() * 100, 2))
    prof = ler_profundidade_rf()
    base = preparar(base)
    investigar(base)
    estrategias(base, prof)
    log("FIM")
