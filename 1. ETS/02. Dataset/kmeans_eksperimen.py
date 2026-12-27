
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.sparse import load_npz
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =====================================
# 1. PERSIAPAN PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "Processed Data"

# =====================================
# 2. DAFTAR EKSPERIMEN
# =====================================

EKSPERIMEN = {
    "Baseline": PROCESSED_DIR,
    "Eksperimen_A": PROCESSED_DIR / "Eksperimen_A",
    "Eksperimen_B": PROCESSED_DIR / "Eksperimen_B",
    "Eksperimen_C": PROCESSED_DIR / "Eksperimen_C",
    "Eksperimen_D": PROCESSED_DIR / "Eksperimen_D"
}

# =====================================
# 3. EVALUASI K-MEANS
# =====================================

for nama, folder in EKSPERIMEN.items():

    print("\n" + "=" * 50)
    print(f"EVALUASI {nama}")
    print("=" * 50)

    X = load_npz(folder / "tfidf_matrix.npz")
    data = pd.read_csv(folder / "data_tfidf.csv")

    if X.shape[0] != len(data):
        raise ValueError(
            f"Jumlah dokumen tidak sesuai pada {nama}"
        )

    print("Jumlah dokumen:", X.shape[0])
    print("Jumlah fitur:", X.shape[1])

    hasil_evaluasi = []
    distribusi = []

    for k in tqdm(range(2, 11), desc=f"K-Means {nama}"):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        inertia = model.inertia_

        silhouette = silhouette_score(
            X,
            labels,
            metric="euclidean"
        )

        ukuran_cluster = pd.Series(labels).value_counts()

        hasil_evaluasi.append({
            "K": k,
            "Inertia": inertia,
            "Silhouette Score": silhouette,
            "Cluster Terbesar": ukuran_cluster.max(),
            "Cluster Terkecil": ukuran_cluster.min()
        })

        distribusi.append({
            "K": k,
            "Ukuran Cluster": ukuran_cluster.sort_index().to_dict()
        })

    # =================================
    # 4. SIMPAN HASIL
    # =================================

    hasil = pd.DataFrame(hasil_evaluasi)

    hasil.to_csv(
        folder / "evaluasi_kmeans.csv",
        index=False
    )

    pd.DataFrame(distribusi).to_csv(
        folder / "distribusi_cluster.csv",
        index=False
    )

    print("\nHASIL EVALUASI:")
    print(hasil.to_string(index=False))

    # =================================
    # 5. GRAFIK ELBOW
    # =================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        hasil["K"],
        hasil["Inertia"],
        marker="o"
    )

    plt.title(f"Elbow Method - {nama}")
    plt.xlabel("Jumlah Cluster (K)")
    plt.ylabel("Inertia")
    plt.xticks(range(2, 11))
    plt.grid(True)

    plt.savefig(
        folder / "elbow_method.png",
        dpi=300
    )

    plt.close()

    # =================================
    # 6. GRAFIK SILHOUETTE
    # =================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        hasil["K"],
        hasil["Silhouette Score"],
        marker="o"
    )

    plt.title(f"Silhouette Score - {nama}")
    plt.xlabel("Jumlah Cluster (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(range(2, 11))
    plt.grid(True)

    plt.savefig(
        folder / "silhouette_score.png",
        dpi=300
    )

    plt.close()

print("\n" + "=" * 50)
print("SELURUH EVALUASI EKSPERIMEN SELESAI")
print("=" * 50)
