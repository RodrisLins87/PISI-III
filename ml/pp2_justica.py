"""
Implementação 6 — Justiça do modelo (PP2, previsão de faltas)
Responsável: Maria Eduarda Alves

Pergunta: o modelo final acerta igualmente para todos os grupos de pacientes,
ou prejudica algum? Comparamos, no conjunto de TESTE, por sexo, faixa etária
e Bolsa Família:
    - recall (das faltas reais do grupo, quantas o modelo encontrou);
    - precisão (dos alertas do grupo, quantos eram falta de verdade);
    - taxa de alarmes falsos (de quem compareceu, quantos foram marcados como risco);
    - % de consultas marcadas como risco.

Duas medidas de justiça, calculadas dentro de cada atributo:
    - Igualdade de oportunidade: diferença de recall entre o grupo com maior e o com
      menor recall. Se for alta, as faltas de um grupo são encontradas bem menos.
    - Paridade demográfica: diferença na % marcada como risco entre os grupos.

O modelo é o MESMO modelo final do treinar.py (Random Forest + SMOTE), com a mesma
preparação, a mesma padronização (StandardScaler nas variáveis numéricas, dentro do
pipeline, ajustado só no treino) e a mesma divisão treino/teste por paciente
(80/20, random_state=42). É independente: não importa código de outros arquivos de ml/.

Como rodar (na pasta do dashboard; leva alguns minutos):
    python ml/pp2_justica.py

Saída em ml/resultados/:
    justica.csv    uma linha por grupo, com as métricas, a margem de erro de 95%
                   e as duas medidas de justiça do atributo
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
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "data" / "KaggleV2-May-2016.csv"
SAIDA = RAIZ / "ml" / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
SEMENTE = 42
LIMIAR = 0.5            # mesmo limiar do treinar.py: probabilidade >= 0,5 = "risco de falta"
N_BOOTSTRAP = 300       # mesmo número de sorteios do treinar.py
T0 = time.time()

# variáveis do modelo (as mesmas do treinar.py)
NUM = ["Age", "lead", "hora_agend", "hist_n", "hist_falta", "hist_taxa"]
BINAR = ["M", "Scholarship", "Hipertensao", "Diabetes", "Alcoholism", "handcap_bin", "SMS_received"]
COLUNAS = NUM + BINAR + ["dow", "Neighbourhood"]

# faixas etárias: as mesmas do filtro do dashboard (copiadas de utils/dados.py)
ORDEM_IDADE = ["0-5", "6-12", "13-18", "19-30", "31-45", "46-60", "60+"]
CORTES_IDADE = [-1, 5, 12, 18, 30, 45, 60, 200]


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

    # grupos usados na análise de justiça (não são variáveis novas do modelo)
    d["g_sexo"] = np.where(d["M"] == 1, "Masculino", "Feminino")
    d["g_idade"] = pd.cut(d["Age"], bins=CORTES_IDADE, labels=ORDEM_IDADE).astype(str)
    d["g_bolsa"] = np.where(d["Scholarship"] == 1, "Com Bolsa Família", "Sem Bolsa Família")
    return d


# ---------------------------------------------------------------- modelo final (como no treinar.py)
def montar(prof_rf: int) -> Pipeline:
    """Padroniza as numéricas (StandardScaler, ajustado só no treino), codifica as
    categóricas, aplica SMOTE (só no treino) e treina a Random Forest."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("bin", "passthrough", BINAR),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["dow"]),
        ("te", TargetEncoder(target_type="binary", random_state=SEMENTE), ["Neighbourhood"])])
    rf = RandomForestClassifier(300, max_depth=prof_rf, min_samples_leaf=20,
                                n_jobs=-1, random_state=SEMENTE)
    return Pipeline([("prep", prep), ("smote", SMOTE(random_state=SEMENTE)), ("clf", rf)])


# ---------------------------------------------------------------- métricas por grupo
def metricas(y: np.ndarray, risco: np.ndarray) -> dict:
    """Métricas da classe "falta" a partir do real (y) e do previsto (risco = 1)."""
    vp = int(((y == 1) & (risco == 1)).sum())
    fp = int(((y == 0) & (risco == 1)).sum())
    fn = int(((y == 1) & (risco == 0)).sum())
    vn = int(((y == 0) & (risco == 0)).sum())
    return {
        "recall": vp / (vp + fn) if vp + fn else np.nan,
        "precisao": vp / (vp + fp) if vp + fp else np.nan,
        "taxa_alarme_falso": fp / (fp + vn) if fp + vn else np.nan,
        "pct_risco": (vp + fp) / len(y) if len(y) else np.nan,
    }


ATRIBUTOS = {
    "Sexo": ("g_sexo", ["Feminino", "Masculino"]),
    "Faixa etária": ("g_idade", ORDEM_IDADE),
    "Bolsa Família": ("g_bolsa", ["Sem Bolsa Família", "Com Bolsa Família"]),
}


def main():
    d = carregar()
    log("consultas", len(d), "taxa de falta", round(d.falta.mean() * 100, 2))
    X = d[COLUNAS].copy()
    y, grp = d.falta.values, d.PatientId.values

    # mesma divisão por paciente do treinar.py
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEMENTE).split(X, y, grp))
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
    assert not (set(grp[tr]) & set(grp[te]))
    log("treino", len(tr), "teste", len(te))

    # mesma profundidade escolhida no treinar.py (se o arquivo existir)
    prof_rf = 12
    meta_ant = SAIDA / "modelo_final.json"
    if meta_ant.exists():
        prof_rf = json.load(open(meta_ant, encoding="utf-8")).get("profundidade_rf", 12)
    log("profundidade da random forest:", prof_rf)

    modelo = montar(prof_rf).fit(Xtr, ytr)
    proba = modelo.predict_proba(Xte)[:, 1]
    risco = (proba >= LIMIAR).astype(int)

    # checagem: tem que bater com a linha "Random Forest + SMOTE" de modelos_teste.csv
    auc, rec = roc_auc_score(yte, proba), recall_score(yte, risco)
    log("conferência — AUC teste", round(auc, 4), "recall", round(rec, 4))
    mt = SAIDA / "modelos_teste.csv"
    if mt.exists():
        ref = pd.read_csv(mt).set_index("modelo").loc["Random Forest + SMOTE"]
        log("valores do treinar.py — AUC", ref["auc"], "recall", ref["recall_falta"])

    teste = d.iloc[te].reset_index(drop=True)
    teste["y"], teste["risco"] = yte, risco

    # margem de erro: bootstrap por paciente no teste (como no treinar.py)
    pacientes = teste.PatientId.unique()
    por_pac = teste.groupby("PatientId").indices
    rng = np.random.RandomState(SEMENTE)
    sorteios = [np.concatenate([por_pac[p] for p in rng.choice(pacientes, len(pacientes))])
                for _ in range(N_BOOTSTRAP)]

    linhas = [{"atributo": "Geral", "grupo": "Todas as consultas", "ordem": 0,
               "consultas": len(teste), "faltas": int(teste.y.sum()),
               "taxa_falta": teste.y.mean(), **metricas(teste.y.values, teste.risco.values)}]

    for atributo, (col, ordem) in ATRIBUTOS.items():
        # métricas e margem de erro de cada grupo
        boot = {g: {"recall": [], "pct_risco": []} for g in ordem}
        for sel in sorteios:
            b = teste.iloc[sel]
            for g in ordem:
                bg = b[b[col] == g]
                m = metricas(bg.y.values, bg.risco.values)
                boot[g]["recall"].append(m["recall"])
                boot[g]["pct_risco"].append(m["pct_risco"])
        boot = {g: {k: np.array(v) for k, v in mv.items()} for g, mv in boot.items()}

        bloco = []
        for i, g in enumerate(ordem, start=1):
            tg = teste[teste[col] == g]
            m = metricas(tg.y.values, tg.risco.values)
            bloco.append({
                "atributo": atributo, "grupo": g, "ordem": i,
                "consultas": len(tg), "faltas": int(tg.y.sum()), "taxa_falta": tg.y.mean(), **m,
                "recall_ic_inf": np.nanpercentile(boot[g]["recall"], 2.5),
                "recall_ic_sup": np.nanpercentile(boot[g]["recall"], 97.5),
                "pct_risco_ic_inf": np.nanpercentile(boot[g]["pct_risco"], 2.5),
                "pct_risco_ic_sup": np.nanpercentile(boot[g]["pct_risco"], 97.5)})
        b = pd.DataFrame(bloco)

        # as duas medidas de justiça do atributo: diferença entre o grupo com o maior e o
        # com o menor valor. A margem de erro compara SEMPRE esses mesmos dois grupos em
        # cada sorteio; se o intervalo inclui 0, a diferença pode ser só acaso.
        for medida, metrica in [("igualdade_oportunidade", "recall"), ("paridade_demografica", "pct_risco")]:
            alto = b.loc[b[metrica].idxmax(), "grupo"]
            baixo = b.loc[b[metrica].idxmin(), "grupo"]
            dif = boot[alto][metrica] - boot[baixo][metrica]
            b[medida] = b[metrica].max() - b[metrica].min()
            b[f"{medida}_ic_inf"] = np.nanpercentile(dif, 2.5)
            b[f"{medida}_ic_sup"] = np.nanpercentile(dif, 97.5)
            b[f"{medida}_grupos"] = f"{alto} x {baixo}"
        # mais prejudicado = menor recall: as faltas desse grupo são as menos encontradas
        b["mais_prejudicado"] = (b.recall == b.recall.min()).astype(int)
        linhas.extend(b.to_dict("records"))

        pior = b.loc[b.mais_prejudicado == 1, "grupo"].iloc[0]
        r0 = b.iloc[0]
        log(f"{atributo}: igualdade de oportunidade {r0.igualdade_oportunidade * 100:.1f} p.p. "
            f"(IC 95% {r0.igualdade_oportunidade_ic_inf * 100:.1f} a {r0.igualdade_oportunidade_ic_sup * 100:.1f}), "
            f"paridade demográfica {r0.paridade_demografica * 100:.1f} p.p. "
            f"(IC 95% {r0.paridade_demografica_ic_inf * 100:.1f} a {r0.paridade_demografica_ic_sup * 100:.1f}), "
            f"menor recall: {pior}")

    pd.DataFrame(linhas).round(4).to_csv(SAIDA / "justica.csv", index=False)
    log("justica.csv salvo")
    log("FIM")


if __name__ == "__main__":
    main()