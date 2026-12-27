
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.sparse import load_npz
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==============================
# 1. PERSIAPAN PATH
# ==============================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "Processed Data"

# ==============================
# 2. MEMUAT DATA TF-IDF
# ==============================

print("Memuat data TF-IDF...")

X = load_npz(PROCESSED_DIR / "tfidf_matrix.npz")
data = pd.read_csv(PROCESSED_DIR / "data_tfidf.csv")

if X.shape[0] != len(data):
    raise ValueError("Jumlah dokumen tidak sesuai dengan data_tfidf.csv")

print(f"Jumlah dokumen: {X.shape[0]}")
print(f"Jumlah fitur: {X.shape[1]}")

# ==============================
# 3. EVALUASI K-MEANS
# ==============================

hasil_evaluasi = []

for k in tqdm(range(2, 11), desc="Evaluasi K-Means"):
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

    hasil_evaluasi.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

# ==============================
# 4. MENYIMPAN HASIL EVALUASI
# ==============================

hasil = pd.DataFrame(hasil_evaluasi)

hasil.to_csv(
    PROCESSED_DIR / "evaluasi_kmeans.csv",
    index=False
)

print("\n====== HASIL EVALUASI K-MEANS ======")
print(hasil.to_string(index=False))

# ==============================
# 5. VISUALISASI ELBOW METHOD
# ==============================

plt.figure(figsize=(8, 5))
plt.plot(hasil["K"], hasil["Inertia"], marker="o")
plt.title("Elbow Method")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Inertia")
plt.xticks(range(2, 11))
plt.grid(True)
plt.savefig(PROCESSED_DIR / "elbow_method.png", dpi=300)
plt.show()

# ==============================
# 6. VISUALISASI SILHOUETTE
# ==============================

plt.figure(figsize=(8, 5))
plt.plot(
    hasil["K"],
    hasil["Silhouette Score"],
    marker="o"
)
plt.title("Silhouette Score")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Silhouette Score")
plt.xticks(range(2, 11))
plt.grid(True)
plt.savefig(PROCESSED_DIR / "silhouette_score.png", dpi=300)
plt.show()

print("\nEvaluasi selesai.")
print("File hasil tersimpan di folder Processed Data.")
