"""Precomputed data for the Section 8.4 demo (high-cardinality string categories).

Follows Ch8.4-high-cardinality-categories.ipynb: the employee salaries data, whose job title
column (employee_position_title) has 385 different titles, encoded with skrub's
SimilarityEncoder(), MinHashEncoder(n_components=100) and GapEncoder(n_components=100).

The notebook fits each encoder inside a pipeline on a random training split and reports the test
R^2 of an XGBoost regressor. Its split has no seed, so a rerun gives slightly different scores;
the page shows the R^2 values stored in the notebook's outputs (copied below).

For the similarity view, each encoder is fit on the whole job title column (all 9,211 rows), and
the 385 different titles are encoded. Similarity between two titles, per encoder:
- SimilarityEncoder: the encoder's own output, the n-gram similarity of title A to prototype B
  (every title is a prototype);
- MinHashEncoder: the share of the 100 min-hash values that are equal, which estimates how much
  the two titles' sets of character n-grams overlap;
- GapEncoder: cosine similarity of the two 100-number activation vectors.
GapEncoder gets random_state=0 so the result repeats (the notebook gives it no seed).
The 2D maps are t-SNE embeddings (random_state=0) of 1 - similarity, so titles near each other
on a map are titles the encoder treats as similar.
"""
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from skrub import SimilarityEncoder, MinHashEncoder, GapEncoder

# Test R^2 printed by the notebook's last cell (stored output)
NOTEBOOK_R2 = {"similarity": 0.8980894333235141, "minhash": 0.8707082515368787, "gap": 0.8709447161007577}
N_NEIGHBORS = 8


def build():
    df = pd.read_csv("./data/ch08/employee_salaries.csv")
    col = df[["employee_position_title"]]
    stats = df.groupby("employee_position_title")["salary"].agg(["count", "mean"])
    titles = stats.index.tolist()
    T = pd.DataFrame({"employee_position_title": titles})

    sims = {}
    # SimilarityEncoder: the encoding is the similarity to every prototype (every title)
    se = SimilarityEncoder().fit(col)
    protos = list(se.categories_[0])
    S = se.transform(T)
    order = [protos.index(t) for t in titles]
    sims["similarity"] = S[:, order]

    # MinHashEncoder: share of equal hash values
    mh = MinHashEncoder(n_components=100).fit(col)
    M = np.asarray(mh.transform(T))
    sims["minhash"] = (M[:, None, :] == M[None, :, :]).mean(axis=2)

    # GapEncoder: cosine similarity of activations
    ge = GapEncoder(n_components=100, random_state=0).fit(col)
    G = np.asarray(ge.transform(T))
    Gn = G / np.linalg.norm(G, axis=1, keepdims=True)
    sims["gap"] = Gn @ Gn.T
    gap_labels = [str(n).split(": ", 1)[-1] for n in ge.get_feature_names_out()]

    out = {
        "titles": titles,
        "count": stats["count"].tolist(),
        "mean_salary": stats["mean"].round(0).tolist(),
        "n_rows": len(df),
        "encoders": ["similarity", "minhash", "gap"],
        "notebook_r2": NOTEBOOK_R2,
        "neighbors": {},
        "neighbor_sim": {},
        "map": {},
    }
    for name, Sm in sims.items():
        Sm = np.clip(Sm, 0, 1)
        nb, ns = [], []
        for i in range(len(titles)):
            s = Sm[i].copy()
            s[i] = -1
            idx = np.argsort(-s, kind="stable")[:N_NEIGHBORS]
            nb.append(idx.tolist())
            ns.append(s[idx].round(3).tolist())
        out["neighbors"][name] = nb
        out["neighbor_sim"][name] = ns
        D = 1 - (Sm + Sm.T) / 2
        np.fill_diagonal(D, 0)
        emb = TSNE(n_components=2, metric="precomputed", init="random", perplexity=20,
                   random_state=0).fit_transform(D)
        emb = (emb - emb.min(axis=0)) / (emb.max(axis=0) - emb.min(axis=0))
        out["map"][name] = emb.round(3).tolist()

    # GapEncoder topics: the three strongest components of each title, with their labels
    top = np.argsort(-G, axis=1)[:, :3]
    out["gap_topics"] = [[gap_labels[j] for j in row] for row in top]
    return out
