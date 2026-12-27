
from pathlib import Path

import pandas as pd
import joblib
from tqdm import tqdm
from scipy.sparse import load_npz
from sklearn.cluster import KMeans

# =====================================
# 1. PERSIAPAN PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "Processed Data"

# Kandidat jumlah cluster
DAFTAR_K = [4, 8, 10]

# =====================================
# 2. MEMUAT DATA
# =====================================

print("Memuat data TF-IDF...")

X = load_npz(PROCESSED_DIR / "tfidf_matrix.npz")
data = pd.read_csv(PROCESSED_DIR / "data_tfidf.csv")
vectorizer = joblib.load(PROCESSED_DIR / "tfidf_vectorizer.pkl")

fitur = vectorizer.get_feature_names_out()

if X.shape[0] != len(data):
    raise ValueError("Jumlah dokumen tidak sesuai.")

print(f"Jumlah dokumen: {X.shape[0]}")
print(f"Jumlah fitur: {X.shape[1]}")

# =====================================
# 3. ANALISIS CLUSTERING
# =====================================

for k in tqdm(DAFTAR_K, desc="Analisis Cluster"):

    print(f"\n{'=' * 45}")
    print(f"ANALISIS K-MEANS DENGAN K={k}")
    print(f"{'=' * 45}")

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    # Salin data dan tambahkan label cluster
    hasil = data.copy()
    hasil["cluster"] = labels

    # =================================
    # 4. JUMLAH DOKUMEN PER CLUSTER
    # =================================

    jumlah_cluster = (
        hasil["cluster"]
        .value_counts()
        .sort_index()
    )

    ringkasan = []

    for cluster_id in range(k):

        # Ambil dokumen berdasarkan cluster
        anggota = hasil[
            hasil["cluster"] == cluster_id
        ]

        jumlah = len(anggota)

        # =================================
        # 5. KATA DOMINAN
        # =================================

        centroid = model.cluster_centers_[cluster_id]

        indeks_teratas = centroid.argsort()[-10:][::-1]

        kata_dominan = [
            fitur[i] for i in indeks_teratas
        ]

        # =================================
        # 6. CONTOH ULASAN
        # =================================

        contoh_ulasan = anggota["text"].dropna().head(3).tolist()

        ringkasan.append({
            "Cluster": cluster_id,
            "Jumlah Dokumen": jumlah,
            "Kata Dominan": ", ".join(kata_dominan),
            "Contoh Ulasan": " || ".join(contoh_ulasan)
        })

        print(f"\nCluster {cluster_id}")
        print(f"Jumlah dokumen: {jumlah}")
        print(f"Kata dominan: {', '.join(kata_dominan)}")

        print("Contoh ulasan:")
        for ulasan in contoh_ulasan:
            print(f"- {ulasan[:250]}")

    # =================================
    # 7. SIMPAN HASIL
    # =================================

    hasil_ringkasan = pd.DataFrame(ringkasan)

    hasil.to_csv(
        PROCESSED_DIR / f"hasil_cluster_k{k}.csv",
        index=False
    )

    hasil_ringkasan.to_csv(
        PROCESSED_DIR / f"ringkasan_cluster_k{k}.csv",
        index=False
    )

print("\n=====================================")
print("SELURUH ANALISIS CLUSTER SELESAI")
print("=====================================")
print("File hasil tersimpan di folder Processed Data.")
