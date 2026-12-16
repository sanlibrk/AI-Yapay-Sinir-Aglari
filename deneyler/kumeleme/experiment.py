import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def experiment(out):
    out.mkdir(parents=True, exist_ok=True)
    data = load_iris()
    x = StandardScaler().fit_transform(data.data)
    runs, labels = [], {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=30, random_state=42)
        labels[k] = model.fit_predict(x)
        runs.append((k, silhouette_score(x, labels[k]), model.inertia_))
    k = max(runs, key=lambda row: (row[1], -row[0]))[0]
    y = data.target
    models = {"kmeans": labels[k], "ward": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x),
              "kmeans_k3_posthoc": labels[3]}
    results = {m: dict(silhouette=silhouette_score(x, v), ari=adjusted_rand_score(y, v),
                       nmi=normalized_mutual_info_score(y, v), cluster_sizes=np.bincount(v).tolist(),
                       cluster_share_pct=(100 * np.bincount(v) / len(x)).tolist())
               for m, v in models.items()}
    table = np.zeros((len(data.target_names), k), dtype=int)
    np.add.at(table, (y, labels[k]), 1)
    assert table.sum() == len(x) and len(set(labels[k])) == k
    files = [
        ("k_taramasi.csv", ["k", "silhouette", "inertia"], runs),
        ("etiket_kume.csv", ["tur", *[f"kume_{i}" for i in range(k)]], zip(data.target_names, *table.T)),
        ("ornek_kumeleri.csv", ["ornek", "tur", *models],
         ((i, data.target_names[y[i]], *[v[i] for v in models.values()]) for i in range(len(x)))),
    ]
    for name, headers, rows in files:
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
    result = dict(samples=len(x), features=x.shape[1], seed=42, chosen_k=k, methods=results)
    (out / "sonuclar.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    xy = PCA(n_components=2).fit_transform(x)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    a.plot([r[0] for r in runs], [r[1] for r in runs], marker="o", color="#246b85")
    a.axvline(k, color="#b14a62", ls="--", label=f"Seçilen k = {k}")
    a.set(xlabel="Küme sayısı", ylabel="Silüet", title="Etiketsiz model seçimi")
    a.legend()
    for i in range(k):
        sel = labels[k] == i
        b.scatter(xy[sel, 0], xy[sel, 1], s=23, alpha=.8, label=f"Küme {i}")
    b.set(xlabel="Ana bileşen 1", ylabel="Ana bileşen 2", title="Kümelerin PCA görünümü")
    b.legend()
    fig.savefig(out / "kumeleme.png", dpi=170)
    plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Iris üzerinde etiketsiz kümeleme")
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        print(json.dumps(experiment(parser.parse_args().output), indent=2))
