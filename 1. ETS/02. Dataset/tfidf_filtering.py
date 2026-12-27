
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz
import joblib

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "Processed Data"
    / "kopi_kenangan_preprocessed.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "Processed Data"
    / "Eksperimen_Filtering"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Memuat dataset preprocessing...")
df = pd.read_csv(INPUT_FILE)

# Menghapus teks kosong
df = df[
    df["text_stemmed"].fillna("").str.strip() != ""
].copy()

print("Jumlah dokumen sebelum filtering:", len(df))

# Menghitung jumlah kata
df["jumlah_kata"] = (
    df["text_stemmed"].fillna("").str.split().str.len()
)

# Mengeluarkan ulasan dengan 1-2 kata
df = df[df["jumlah_kata"] > 2].copy()

print("Jumlah dokumen setelah filtering:", len(df))
print("Jumlah dokumen yang dikeluarkan:", 958 - len(df))

# TF-IDF
vectorizer = TfidfVectorizer(
    min_df=2,
    max_df=0.95,
    ngram_range=(1, 1)
)

tfidf_matrix = vectorizer.fit_transform(df["text_stemmed"])

# Simpan hasil
save_npz(OUTPUT_DIR / "tfidf_matrix.npz", tfidf_matrix)
joblib.dump(vectorizer, OUTPUT_DIR / "tfidf_vectorizer.pkl")

pd.DataFrame({
    "kata": vectorizer.get_feature_names_out()
}).to_csv(OUTPUT_DIR / "tfidf_features.csv", index=False)

df.drop(columns=["jumlah_kata"]).to_csv(
    OUTPUT_DIR / "data_tfidf.csv",
    index=False
)

print("\nJumlah fitur:", len(vectorizer.get_feature_names_out()))
print("Ukuran matriks:", tfidf_matrix.shape)
print("Eksperimen filtering berhasil disimpan.")
