"""
Implementação 4 — SMOTE x SMOTENC (PP2, previsão de faltas)
Responsável: Bruno Lins

Pergunta: como o professor apontou, o SMOTE comum faz média entre vizinhos em TODAS
as colunas, inclusive nas categóricas. Isso cria pacientes sintéticos impossíveis
(sexo = 0,4, "meio" Bolsa Família, dia da semana 2,7...). O SMOTENC trata as colunas
categóricas à parte: nelas, o exemplo sintético recebe a categoria mais comum entre
os vizinhos, em vez de uma média.

Este script compara os dois nos 3 algoritmos do projeto, com a MESMA preparação,
a MESMA divisão treino/teste por paciente e a MESMA validação cruzada do treinar.py.
É independente: não importa código de outros arquivos de ml/.

Como rodar (na pasta do dashboard; leva alguns minutos):
    python ml/pp2_smotenc.py

Saída em ml/resultados/:
    smote_vs_smotenc.csv          métricas dos 6 modelos (3 algoritmos x 2 técnicas)
    smote_vs_smotenc_validade.csv  % de exemplos sintéticos com valores impossíveis
    smote_vs_smotenc_meta.json    configuração usada (padronização, colunas, divisão)
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "data" / "KaggleV2-May-2016.csv"
SAIDA = RAIZ / "ml" / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
SEMENTE = 42
T0 = time.time()

# variáveis (as mesmas do treinar.py)
NUM = ["Age", "lead", "hora_agend", "hist_n", "hist_falta", "hist_taxa"]           # contínuas
BINAR = ["M", "Scholarship", "Hipertensao", "Diabetes", "Alcoholism", "handcap_bin", "SMS_received"]
CATEG = BINAR + ["dow", "Neighbourhood"]                                             # categóricas
COLUNAS = NUM + CATEG


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- dados (copiado do treinar.py)
def carregar() -> pd.DataFrame:
    d = pd.read_csv(CSV).rename(columns={"No-show": "NoShow", "Hipertension": "Hipertensao"})
    d["ScheduledDay"] = pd.to_datetime(d["ScheduledDay"]).dt.tz_localize(None)
    d["AppointmentDay"] = pd.to_datetime(d["AppointmentDay"]).dt.tz_localize(None)
    d = d[d["Age"] >= 0].copy()                          # 1 registro com idade -1
    d["falta"] = (d["NoShow"] == "Yes").astype(int)
    d["sched_date"] = d["ScheduledDay"].dt.normalize()
    d["lead"] = (d["AppointmentDay"].dt.normalize() - d["sched_date"]).dt.days
    d["dow"] = d["AppointmentDay"].dt.dayofweek
    d["hora_agend"] = d["ScheduledDay"].dt.hour
    d["M"] = (d["Gender"] == "M").astype(int)
    d["handcap_bin"] = (d["Handcap"] > 0).astype(int)
    d = d[d.lead >= 0].copy().reset_index(drop=True)    # remove 5 consultas anteriores ao agendamento

    # histórico: só consultas cujo dia já tinha passado no agendamento (sem vazamento)
    d["hist_n"] = 0
    d["hist_falta"] = 0
    for _, g in d.groupby("PatientId"):
        if len(g) == 1:
            continue
        ap = g.AppointmentDay.dt.normalize().values
        ordem = np.argsort(ap)
        cf = np.concatenate([[0], np.cumsum(g.falta.values[ordem])])
        k = np.searchsorted(ap[ordem], g.sched_date.values, side="left")
        d.loc[g.index, "hist_n"] = k
        d.loc[g.index, "hist_falta"] = cf[k]
    d["hist_taxa"] = np.where(d.hist_n > 0, d.hist_falta / d.hist_n.clip(lower=1), 0.0)
    return d


# ---------------------------------------------------------------- pipelines
def codificador():
    """Etapa que transforma as categóricas em números (como no treinar.py)."""
    return ColumnTransformer([
        ("num", "passthrough", NUM),
        ("bin", "passthrough", BINAR),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["dow"]),
        ("te", TargetEncoder(target_type="binary", random_state=SEMENTE), ["Neighbourhood"])])


def padronizador():
    """Padroniza só as contínuas (z-score: média 0, desvio 1). As categóricas passam intactas.
    Precisa vir antes do SMOTE/SMOTENC, porque os dois procuram vizinhos por distância."""
    return ColumnTransformer([("num", StandardScaler(), NUM), ("cat", "passthrough", CATEG)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def montar(clf, tecnica):
    """SMOTE: padroniza -> codifica -> SMOTE (faz média em tudo, inclusive nas categorias codificadas).
    SMOTENC: padroniza -> SMOTENC (categóricas tratadas à parte) -> codifica.
    Nos dois casos a reamostragem fica DENTRO do pipeline, então só age no treino."""
    if tecnica == "SMOTE":
        passos = [("pad", padronizador()), ("cod", codificador()),
                  ("reamostra", SMOTE(random_state=SEMENTE))]
    else:
        passos = [("pad", padronizador()),
                  ("reamostra", SMOTENC(categorical_features=CATEG, random_state=SEMENTE)),
                  ("cod", codificador())]
    return Pipeline(passos + [("clf", clf)])


def algoritmos(prof_dt, prof_rf):
    return {
        "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
        "Árvore de Decisão": lambda: DecisionTreeClassifier(max_depth=prof_dt, min_samples_leaf=50,
                                                            random_state=SEMENTE),
        "Random Forest": lambda: RandomForestClassifier(300, max_depth=prof_rf, min_samples_leaf=20,
                                                        n_jobs=-1, random_state=SEMENTE),
    }


# ---------------------------------------------------------------- validade dos sintéticos
def validade(Xtr, ytr):
    """Mede quantos exemplos sintéticos têm valores impossíveis nas colunas categóricas."""
    pad = padronizador().fit(Xtr)
    Xp = pad.transform(Xtr)
    linhas = []

    # SMOTE: depois de codificar, as categóricas viram números e entram na média
    cod = codificador().fit(Xp, ytr)
    Xc = cod.transform(Xp)
    Xs, _ = SMOTE(random_state=SEMENTE).fit_resample(Xc, ytr)
    sint = Xs[len(Xc):]
    nb, ndow = len(NUM), len(NUM) + len(BINAR)
    binarias = sint[:, nb:ndow]
    dows = sint[:, ndow:ndow + 6]
    linhas.append({
        "tecnica": "SMOTE", "sinteticos": len(sint),
        "pct_binaria_impossivel": float((~np.isin(binarias, [0, 1])).any(axis=1).mean() * 100),
        "pct_dia_semana_impossivel": float((~np.isin(dows, [0, 1])).any(axis=1).mean() * 100),
        "pct_algum_impossivel": float(((~np.isin(binarias, [0, 1])).any(axis=1)
                                       | (~np.isin(dows, [0, 1])).any(axis=1)).mean() * 100)})

    # SMOTENC: as categóricas recebem sempre uma categoria que já existe
    Xn, _ = SMOTENC(categorical_features=CATEG, random_state=SEMENTE).fit_resample(Xp, ytr)
    sintn = Xn.iloc[len(Xp):]
    imp_bin = ~sintn[BINAR].isin([0, 1]).all(axis=1)
    imp_dow = ~sintn["dow"].isin(Xtr["dow"].unique())
    imp_bairro = ~sintn["Neighbourhood"].isin(Xtr["Neighbourhood"].unique())
    linhas.append({
        "tecnica": "SMOTENC", "sinteticos": len(sintn),
        "pct_binaria_impossivel": float(imp_bin.mean() * 100),
        "pct_dia_semana_impossivel": float(imp_dow.mean() * 100),
        "pct_algum_impossivel": float((imp_bin | imp_dow | imp_bairro).mean() * 100)})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- execução
def main():
    d = carregar()
    log("consultas", len(d), "taxa de falta", round(d.falta.mean() * 100, 2))
    X = d[COLUNAS].copy()
    y, grp, lead = d.falta.values, d.PatientId.values, d.lead.values

    # mesma divisão por paciente do treinar.py
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEMENTE).split(X, y, grp))
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y[tr], y[te], grp[tr]
    assert not (set(grp[tr]) & set(grp[te]))
    log("treino", len(tr), "teste", len(te))

    # mesmas profundidades escolhidas no treinar.py (se o arquivo existir)
    prof_dt, prof_rf = 6, 12
    meta_ant = SAIDA / "modelo_final.json"
    if meta_ant.exists():
        m = json.load(open(meta_ant, encoding="utf-8"))
        prof_dt, prof_rf = m.get("profundidade_dt", 6), m.get("profundidade_rf", 12)
    log("profundidades: árvore", prof_dt, "random forest", prof_rf)

    val = validade(Xtr, ytr)
    val.round(2).to_csv(SAIDA / "smote_vs_smotenc_validade.csv", index=False)
    log("sintéticos impossíveis (%):", val.set_index("tecnica")["pct_algum_impossivel"].round(1).to_dict())

    gkf = GroupKFold(3)
    linhas = []
    for nome, fabrica in algoritmos(prof_dt, prof_rf).items():
        for tecnica in ["SMOTE", "SMOTENC"]:
            # validação cruzada agrupada por paciente, só no treino
            aucs, f1s = [], []
            for a, b in gkf.split(Xtr, ytr, gtr):
                mdl = montar(fabrica(), tecnica).fit(Xtr.iloc[a], ytr[a])
                p = mdl.predict_proba(Xtr.iloc[b])[:, 1]
                aucs.append(roc_auc_score(ytr[b], p))
                f1s.append(f1_score(ytr[b], (p >= .5).astype(int)))
            # treino completo e avaliação no teste
            t = time.time()
            mdl = montar(fabrica(), tecnica).fit(Xtr, ytr)
            tempo = time.time() - t
            pp = mdl.predict_proba(Xte)[:, 1]
            yp = (pp >= .5).astype(int)
            com_ant = lead[te] > 0
            linhas.append({
                "algoritmo": nome, "tecnica": tecnica,
                "cv_auc": np.mean(aucs), "cv_f1_falta": np.mean(f1s),
                "auc": roc_auc_score(yte, pp),
                "recall_falta": recall_score(yte, yp),
                "precisao_falta": precision_score(yte, yp, zero_division=0),
                "f1_falta": f1_score(yte, yp),
                "auc_com_antecedencia": roc_auc_score(yte[com_ant], pp[com_ant]),
                "tempo_treino_s": tempo})
            log(nome, tecnica, "AUC teste", round(linhas[-1]["auc"], 4),
                "F1", round(linhas[-1]["f1_falta"], 4))

    res = pd.DataFrame(linhas)
    melhor = res.loc[res["cv_f1_falta"].idxmax()]          # escolha pela validação cruzada, nunca pelo teste
    res["melhor_cv"] = ((res["algoritmo"] == melhor["algoritmo"]) & (res["tecnica"] == melhor["tecnica"])).astype(int)
    res.round(4).to_csv(SAIDA / "smote_vs_smotenc.csv", index=False)

    json.dump({
        "n_treino": int(len(tr)), "n_teste": int(len(te)),
        "divisao": "GroupShuffleSplit por paciente, 80/20, random_state=42",
        "validacao_cruzada": "GroupKFold(3) por paciente, só no treino",
        "padronizacao": "StandardScaler (z-score) nas variáveis contínuas, dentro do pipeline, ajustado só no treino",
        "continuas": NUM, "categoricas": CATEG,
        "profundidade_dt": prof_dt, "profundidade_rf": prof_rf,
        "melhor_cv": f"{melhor['algoritmo']} + {melhor['tecnica']}",
    }, open(SAIDA / "smote_vs_smotenc_meta.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    log("melhor pela validação cruzada:", melhor["algoritmo"], "+", melhor["tecnica"])
    log("FIM")


if __name__ == "__main__":
    main()