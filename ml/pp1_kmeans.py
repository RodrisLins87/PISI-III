"""
PP1 · Implementação 1 — KMeans com k = 7 e padronização explícita (VittaFlow, PISI 3).

Refaz os perfis de pacientes da página 7 com k = 7 (indicado pelo cotovelo e pela
silhueta, conforme o retorno do professor). A lógica é a mesma da função perfis() do
ml/treinar.py; a única mudança de método é K = 7.

Como rodar (na pasta do dashboard; leva poucos minutos):
    pip install -r ml/requirements-ml.txt
    python ml/pp1_kmeans.py

Saída (ml/resultados/), com os MESMOS nomes e colunas de hoje:
    perfis_k.csv       k, wcss, silhueta                      (k de 2 a 10)
    perfis_grupos.csv  uma linha por grupo (perfil, taxa de falta, IC 95%)
    perfis_pca.csv     cp1, cp2, grupo  (amostra de 8.000 pacientes)
    perfis_meta.json   silhueta, qui-quadrado, estabilidade, Ward, padronização...

Tudo é calculado a partir do CSV original em data/. Nada é digitado à mão.
Este script NÃO importa código de outros arquivos do ml/ (é independente).
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "data" / "KaggleV2-May-2016.csv"
SAIDA = RAIZ / "ml" / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
SEMENTE = 42
K = 7                      # número de grupos escolhido (cotovelo + silhueta)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- dados
def carregar() -> pd.DataFrame:
    """Mesma preparação do ml/treinar.py (copiada, para este script ser independente)."""
    d = pd.read_csv(CSV).rename(columns={"No-show": "NoShow", "Hipertension": "Hipertensao"})
    d["ScheduledDay"] = pd.to_datetime(d["ScheduledDay"]).dt.tz_localize(None)
    d["AppointmentDay"] = pd.to_datetime(d["AppointmentDay"]).dt.tz_localize(None)
    d = d[d["Age"] >= 0].copy()                      # 1 registro com idade -1
    d["falta"] = (d["NoShow"] == "Yes").astype(int)
    d["M"] = (d["Gender"] == "M").astype(int)
    d["handcap_bin"] = (d["Handcap"] > 0).astype(int)  # deficiência: 0-4 vira sim/não
    return d


def ic_proporcao(faltas, n):
    """Intervalo de confiança de 95% (normal) para uma proporção."""
    p = faltas / n
    m = 1.96 * np.sqrt(p * (1 - p) / n)
    return p, max(p - m, 0), min(p + m, 1)


# ---------------------------------------------------------------- perfis
def perfis(d: pd.DataFrame):
    # 1 linha por paciente: quem tem muitas consultas não pesa mais que os outros
    g = d.groupby("PatientId")
    P = pd.DataFrame({
        "idade": g.Age.mean(), "masc": g.M.max(), "bolsa": g.Scholarship.max(),
        "hip": g.Hipertensao.max(), "dia": g.Diabetes.max(), "alc": g.Alcoholism.max(),
        "defic": g.handcap_bin.max(), "n_cons": g.size(), "n_faltas": g.falta.sum()})
    feats = ["idade", "masc", "bolsa", "hip", "dia", "alc", "defic"]

    # ---- PADRONIZAÇÃO (StandardScaler = z-score: média 0 e desvio 1) ----
    # O KMeans usa distância. Sem padronizar, a idade (0 a 115) dominaria as variáveis 0/1.
    escala = StandardScaler().fit(P[feats])
    X = escala.transform(P[feats])
    padron = {f: {"media": float(P[f].mean()), "dp": float(P[f].std(ddof=0)),
                  "min": float(P[f].min()), "max": float(P[f].max())} for f in feats}
    # quanto da variância total viria só da idade se NÃO padronizasse
    var_bruta = P[feats].var(ddof=0)
    idade_pct_var = float(var_bruta["idade"] / var_bruta.sum() * 100)

    rng = np.random.RandomState(SEMENTE)
    amostra = rng.choice(len(P), 10000, replace=False)

    # ---- escolha de k: cotovelo (WCSS) e silhueta, k de 2 a 10 ----
    linhas = []
    for k in range(2, 11):
        km = KMeans(k, n_init=10, random_state=SEMENTE).fit(X)
        sil = silhouette_score(X[amostra], km.labels_[amostra])
        linhas.append({"k": k, "wcss": km.inertia_, "silhueta": sil})
        log("k =", k, "WCSS", round(km.inertia_), "silhueta", round(sil, 3))
    tk = pd.DataFrame(linhas)
    tk.to_csv(SAIDA / "perfis_k.csv", index=False)
    queda = (1 - tk.wcss / tk.wcss.shift(1)) * 100          # queda % da WCSS ao somar 1 grupo
    log("queda % da WCSS por k:", dict(zip(tk.k, queda.round(1))))
    log("maior queda de WCSS em k =", int(tk.k[queda.idxmax()]))

    # ---- modelo final: k = K ----
    km = KMeans(K, n_init=10, random_state=SEMENTE).fit(X)
    P["c"] = km.labels_
    sil_k = silhouette_score(X[amostra], km.labels_[amostra])
    t = P.groupby("c").agg(pacientes=("idade", "size"), idade=("idade", "mean"),
                           masc=("masc", "mean"), bolsa=("bolsa", "mean"), hip=("hip", "mean"),
                           dia=("dia", "mean"), alc=("alc", "mean"), defic=("defic", "mean"),
                           consultas=("n_cons", "sum"), faltas=("n_faltas", "sum"))
    ordem = t.sort_values("pacientes", ascending=False).index.tolist()
    mapa = {o: i + 1 for i, o in enumerate(ordem)}          # G1 = maior grupo
    P["grupo"] = P.c.map(mapa)
    t.index = t.index.map(mapa)
    t = t.sort_index()
    ics = [ic_proporcao(r.faltas, r.consultas) for r in t.itertuples()]
    t["taxa_falta"] = [i[0] * 100 for i in ics]
    t["ic_inf"] = [i[1] * 100 for i in ics]
    t["ic_sup"] = [i[2] * 100 for i in ics]
    t["pct_pac"] = t.pacientes / len(P) * 100
    t.index.name = "grupo"
    t.round(4).to_csv(SAIDA / "perfis_grupos.csv")
    log("grupos:\n", t.round(2).to_string())

    # qui-quadrado: a taxa de falta muda de um grupo para outro?
    chi2, p, dof, _ = chi2_contingency(
        np.array([[r.faltas, r.consultas - r.faltas] for r in t.itertuples()]))

    # PCA só para DESENHAR em 2 dimensões (amostra de 8.000 pacientes para o gráfico)
    pca = PCA(2, random_state=SEMENTE).fit(X)
    Z = pca.transform(X)
    s = rng.choice(len(P), 8000, replace=False)
    pd.DataFrame({"cp1": Z[s, 0], "cp2": Z[s, 1], "grupo": P.grupo.values[s]}) \
        .round(4).to_csv(SAIDA / "perfis_pca.csv", index=False)

    # estabilidade: o KMeans com outras 10 sementes forma os mesmos grupos?
    aris = []
    for sem in range(1, 11):
        outro = KMeans(K, n_init=10, random_state=sem).fit(X)
        aris.append(adjusted_rand_score(km.labels_, outro.labels_))
    log("estabilidade ARI", np.round(aris, 3))

    # efeito de NÃO padronizar: o agrupamento mudaria? (ARI contra o agrupamento padronizado)
    sem_pad = KMeans(K, n_init=10, random_state=SEMENTE).fit(P[feats].values)
    ari_sem_pad = adjusted_rand_score(km.labels_, sem_pad.labels_)
    log("ARI sem padronizar x padronizado:", round(ari_sem_pad, 3))

    # robustez com outros algoritmos (amostra de 10.000 pacientes, por custo)
    sa = rng.choice(len(P), 10000, replace=False)
    lk = km.labels_[sa]
    ward = AgglomerativeClustering(K, linkage="ward").fit(X[sa])
    meta = {
        "k": int(K),
        "pacientes": int(len(P)), "silhueta_k": float(sil_k),
        "qui2": float(chi2), "p_valor": float(p), "gl": int(dof),
        "variancia_cp1": float(pca.explained_variance_ratio_[0]),
        "variancia_cp2": float(pca.explained_variance_ratio_[1]),
        "estabilidade_ari_media": float(np.mean(aris)),
        "estabilidade_ari_min": float(np.min(aris)),
        "ward_ari": float(adjusted_rand_score(lk, ward.labels_)),
        "ward_silhueta": float(silhouette_score(X[sa], ward.labels_)),
        "taxa_geral": float(d.falta.mean() * 100),
        "padronizacao": padron,
        "idade_pct_variancia_sem_padronizar": idade_pct_var,
        "ari_sem_padronizar": float(ari_sem_pad),
    }
    try:  # K-Prototypes é opcional (pip install kmodes)
        from kmodes.kprototypes import KPrototypes
        Ps = P.iloc[sa][feats].copy()
        kp = KPrototypes(n_clusters=K, init="Cao", n_init=1, random_state=SEMENTE, n_jobs=1)
        lab = kp.fit_predict(Ps.values.astype(object), categorical=[1, 2, 3, 4, 5, 6])
        meta["kprototypes_ari"] = float(adjusted_rand_score(lk, lab))
    except Exception as e:  # noqa: BLE001
        log("K-Prototypes não executado:", e)
    json.dump(meta, open(SAIDA / "perfis_meta.json", "w"), indent=1)
    log("perfis ok")


if __name__ == "__main__":
    base = carregar()
    log("linhas", len(base), "taxa de falta", round(base.falta.mean() * 100, 2))
    perfis(base)
    log("FIM")