
from pathlib import Path
import pandas as pd
from scipy.sparse import load_npz
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR
    / "Processed Data"
    / "Eksperimen_Filtering"
)

MATRIX_FILE = DATA_DIR / "tfidf_matrix.npz"

tfidf_matrix = load_npz(MATRIX_FILE)

hasil = []

print("Memulai evaluasi K-Means...")
print("Jumlah dokumen:", tfidf_matrix.shape[0])
print("Jumlah fitur:", tfidf_matrix.shape[1])

for k in tqdm(range(2, 11), desc="Evaluasi K-Means"):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(tfidf_matrix)

    silhouette = silhouette_score(
        tfidf_matrix,
        labels
    )

    hasil.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette
    })

hasil_df = pd.DataFrame(hasil)

hasil_df.to_csv(
    DATA_DIR / "evaluasi_kmeans.csv",
    index=False
)

print("\n=== HASIL EVALUASI K-MEANS FILTERING ===")
print(hasil_df.to_string(index=False))

print("\nHasil berhasil disimpan.")
