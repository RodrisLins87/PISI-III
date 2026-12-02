import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

try:                                   
    from treinar import carregar, ic_proporcao
except ImportError:                    
    from ml.treinar import carregar, ic_proporcao

warnings.filterwarnings("ignore")

SEMENTE = 42
K = 7                                  
LIMIAR_VARIANCIA = 0.90                
TAMANHOS_MIN = [200, 500, 1000]        
MIN_SAMPLES = 10                       
TAM_AMOSTRA_SIL = 10000                
TAM_AMOSTRA_PLOT = 8000                
FEATS = ["idade", "masc", "bolsa", "hip", "dia", "alc", "defic"]

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "ml" / "resultados"
SAIDA.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def pacientes(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("PatientId")
    return pd.DataFrame({
        "idade": g.Age.mean(), "masc": g.M.max(), "bolsa": g.Scholarship.max(),
        "hip": g.Hipertensao.max(), "dia": g.Diabetes.max(), "alc": g.Alcoholism.max(),
        "defic": g.handcap_bin.max(), "n_cons": g.size(), "n_faltas": g.falta.sum()})


def renumerar(lab) -> np.ndarray:
    lab = np.asarray(lab)
    ids, cont = np.unique(lab[lab >= 0], return_counts=True)
    ordem = ids[np.argsort(-cont, kind="stable")]
    mapa = {int(v): i + 1 for i, v in enumerate(ordem)}
    return np.array([mapa.get(int(v), -1) for v in lab])


def silhueta(M, lab) -> float:
    if len(np.unique(lab)) < 2:
        return float("nan")
    return float(silhouette_score(M, lab, sample_size=min(TAM_AMOSTRA_SIL, len(M)),
                                  random_state=SEMENTE))


def tabela_grupos(P: pd.DataFrame, rot: np.ndarray, prefixo: str) -> pd.DataFrame:
    t = P.assign(g=rot).groupby("g").agg(
        pacientes=("idade", "size"), idade=("idade", "mean"), masc=("masc", "mean"),
        bolsa=("bolsa", "mean"), hip=("hip", "mean"), dia=("dia", "mean"),
        alc=("alc", "mean"), defic=("defic", "mean"),
        consultas=("n_cons", "sum"), faltas=("n_faltas", "sum"))
    ics = [ic_proporcao(r.faltas, r.consultas) for r in t.itertuples()]
    t["taxa_falta"] = [i[0] * 100 for i in ics]
    t["ic_inf"] = [i[1] * 100 for i in ics]
    t["ic_sup"] = [i[2] * 100 for i in ics]
    t["pct_pac"] = t.pacientes / len(P) * 100
    t.index.name = "grupo"
    t = t.reset_index()
    t = pd.concat([t[t.grupo >= 0].sort_values("grupo"), t[t.grupo < 0]], ignore_index=True)
    t["rotulo"] = [f"{prefixo}{g}" if g >= 0 else "Ruído" for g in t.grupo]
    return t


def nan_para_none(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def main():
    d = carregar()
    log("linhas", len(d), "taxa de falta", round(d.falta.mean() * 100, 2))
    P = pacientes(d)
    X = StandardScaler().fit_transform(P[FEATS])
    log("pacientes", len(P), "variáveis", len(FEATS))

    # ---- 1) PCA: variância explicada acumulada
    pca = PCA(random_state=SEMENTE).fit(X)                       # todos os componentes
    var = pca.explained_variance_ratio_
    acum = np.cumsum(var)
    n_comp = int(np.argmax(acum >= LIMIAR_VARIANCIA) + 1)
    Z = pca.transform(X)
    X_red = Z[:, :n_comp]
    pd.DataFrame({
        "componente": [f"CP{i + 1}" for i in range(len(var))],
        "variancia": var * 100, "acumulada": acum * 100,
        "selecionado": [int(i < n_comp) for i in range(len(var))],
    }).round(4).to_csv(SAIDA / "pp1_pca_variancia.csv", index=False)
    pd.DataFrame(pca.components_.T, index=FEATS,
                 columns=[f"CP{i + 1}" for i in range(len(var))]) \
        .round(4).to_csv(SAIDA / "pp1_pca_cargas.csv", index_label="variavel")
    log(f"PCA: {n_comp} componentes explicam {acum[n_comp - 1] * 100:.1f}% da variância")

    lab_full = renumerar(KMeans(K, n_init=10, random_state=SEMENTE).fit(X).labels_)
    lab_pca = renumerar(KMeans(K, n_init=10, random_state=SEMENTE).fit(X_red).labels_)
    sil_full, sil_pca = silhueta(X, lab_full), silhueta(X_red, lab_pca)
    ari_km = float(adjusted_rand_score(lab_full, lab_pca))
    log("KMeans: ARI sem x com PCA", round(ari_km, 3),
        "| silhueta", round(sil_full, 3), "x", round(sil_pca, 3))
    kmg = pd.concat([
        tabela_grupos(P, lab_full, "G").assign(variante="Sem PCA"),
        tabela_grupos(P, lab_pca, "G").assign(variante="Com PCA")], ignore_index=True)
    kmg.round(4).to_csv(SAIDA / "pp1_kmeans_grupos.csv", index=False)

    resumo, grupos, rotulos = [], [], {}
    for m in TAMANHOS_MIN:
        t1 = time.time()
        lab = renumerar(HDBSCAN(min_cluster_size=m, min_samples=MIN_SAMPLES,
                                n_jobs=2).fit(X).labels_)
        rotulos[m] = lab
        ok = lab >= 0
        n_gr = int(len(np.unique(lab[ok])))
        t = tabela_grupos(P, lab, "H").assign(min_cluster_size=m)
        grupos.append(t)
        ruido = t[t.grupo < 0]
        validos = t[t.grupo >= 0]
        resumo.append({
            "min_cluster_size": m, "min_samples": MIN_SAMPLES, "n_grupos": n_gr,
            "n_ruido": int((~ok).sum()), "pct_ruido": float((~ok).mean() * 100),
            "silhueta_sem_ruido": silhueta(X[ok], lab[ok]) if n_gr >= 2 else float("nan"),
            "ari_sem_ruido": (float(adjusted_rand_score(lab_full[ok], lab[ok]))
                              if ok.any() else float("nan")),
            "ari_com_ruido": float(adjusted_rand_score(lab_full, lab)),
            "amplitude_taxa_pp": (float(validos.taxa_falta.max() - validos.taxa_falta.min())
                                  if n_gr >= 1 else float("nan")),
            "taxa_ruido": float(ruido.taxa_falta.iloc[0]) if len(ruido) else float("nan"),
            "segundos": round(time.time() - t1, 1)})
        log(f"HDBSCAN min_cluster_size={m}: {n_gr} grupos, "
            f"{resumo[-1]['pct_ruido']:.1f}% ruído")
    pd.DataFrame(resumo).round(4).to_csv(SAIDA / "pp1_hdbscan_resumo.csv", index=False)
    pd.concat(grupos, ignore_index=True).round(4).to_csv(SAIDA / "pp1_hdbscan_grupos.csv", index=False)

    rng = np.random.RandomState(SEMENTE)
    s = rng.choice(len(P), min(TAM_AMOSTRA_PLOT, len(P)), replace=False)
    proj = pd.DataFrame({"cp1": Z[s, 0], "cp2": Z[s, 1], "kmeans7": lab_full[s]})
    for m in TAMANHOS_MIN:
        proj[f"hdb_{m}"] = rotulos[m][s]
    proj.round(4).to_csv(SAIDA / "pp1_projecao.csv", index=False)

    meta = {
        "pacientes": int(len(P)), "n_variaveis": len(FEATS), "variaveis": FEATS,
        "taxa_geral": float(d.falta.mean() * 100), "k": K,
        "limiar_variancia": LIMIAR_VARIANCIA, "n_componentes": n_comp,
        "variancia_acumulada_n": float(acum[n_comp - 1] * 100),
        "variancia_cp1": float(var[0] * 100), "variancia_cp2": float(var[1] * 100),
        "kmeans_ari_sem_vs_com_pca": ari_km,
        "kmeans_silhueta_sem_pca": nan_para_none(sil_full),
        "kmeans_silhueta_com_pca": nan_para_none(sil_pca),
        "hdbscan_min_samples": MIN_SAMPLES, "amostra_silhueta": TAM_AMOSTRA_SIL,
        "amostra_grafico": int(len(s)), "sklearn": sklearn.__version__, "semente": SEMENTE}
    with open(SAIDA / "pp1_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    log("FIM")


if __name__ == "__main__":
    main()