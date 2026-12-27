
from pathlib import Path

import pandas as pd
from scipy.sparse import load_npz
from sklearn.cluster import KMeans

# =====================================
# 1. PERSIAPAN PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "Processed Data"

# =====================================
# 2. DAFTAR KANDIDAT MODEL
# =====================================

EKSPERIMEN = {
    "Baseline": {
        "folder": PROCESSED_DIR,
        "nilai_k": [8, 9]
    },
    "Eksperimen_B": {
        "folder": PROCESSED_DIR / "Eksperimen_B",
        "nilai_k": [9]
    }
}

# =====================================
# 3. ANALISIS CLUSTER
# =====================================

for nama, konfigurasi in EKSPERIMEN.items():

    folder = konfigurasi["folder"]
    nilai_k = konfigurasi["nilai_k"]

    print("\n" + "=" * 60)
    print(f"ANALISIS CLUSTER: {nama}")
    print("=" * 60)

    X = load_npz(folder / "tfidf_matrix.npz")
    data = pd.read_csv(folder / "data_tfidf.csv")
    fitur = pd.read_csv(
        folder / "tfidf_features.csv"
    )["kata"].tolist()

    for k in nilai_k:

        print(f"\n{'-' * 50}")
        print(f"HASIL CLUSTER K={k}")
        print(f"{'-' * 50}")

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        data_hasil = data.copy()
        data_hasil["cluster"] = labels

        ringkasan = []

        for cluster in range(k):

            data_cluster = data_hasil[
                data_hasil["cluster"] == cluster
            ]

            ukuran = len(data_cluster)

            pusat = model.cluster_centers_[cluster]
            indeks_teratas = pusat.argsort()[-10:][::-1]

            kata_dominan = [
                fitur[i] for i in indeks_teratas
            ]

            print(f"\nCluster {cluster}")
            print("Jumlah ulasan:", ukuran)
            print("Kata dominan:", ", ".join(kata_dominan))
            print("\nContoh ulasan:")

            for teks in data_cluster["text_stemmed"].head(5):
                print("-", teks)

            ringkasan.append({
                "cluster": cluster,
                "jumlah_ulasan": ukuran,
                "kata_dominan": ", ".join(kata_dominan)
            })

        # =================================
        # 4. SIMPAN HASIL ANALISIS
        # =================================

        folder_output = folder / f"Analisis_K{k}"
        folder_output.mkdir(exist_ok=True)

        data_hasil.to_csv(
            folder_output / f"hasil_cluster_k{k}.csv",
            index=False
        )

        pd.DataFrame(ringkasan).to_csv(
            folder_output / f"ringkasan_cluster_k{k}.csv",
            index=False
        )

        print("\nHasil disimpan di:", folder_output)

print("\n" + "=" * 60)
print("SELURUH ANALISIS SELESAI")
print("=" * 60)

