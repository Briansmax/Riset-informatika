
# ==================================================
# 1. IMPORT LIBRARY
# ==================================================

import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz
import joblib


# ==================================================
# 2. PENGATURAN PATH
# ==================================================

BASE_DIR = Path(__file__).parent

DATA_PATH = BASE_DIR / "Processed Data" / "kopi_kenangan_preprocessed.csv"
OUTPUT_DIR = BASE_DIR / "Processed Data"

OUTPUT_DIR.mkdir(exist_ok=True)


# ==================================================
# 3. MEMBACA DATA PREPROCESSING
# ==================================================

print("\n====== MEMBACA DATASET ======")

df = pd.read_csv(DATA_PATH)

print("Jumlah dokumen awal:", len(df))


# ==================================================
# 4. PEMERIKSAAN TEKS KOSONG
# ==================================================

print("\n====== PEMERIKSAAN TEKS KOSONG ======")

# Memeriksa nilai kosong dan teks kosong
empty_mask = (
    df["text_stemmed"].isna() |
    (df["text_stemmed"].fillna("").str.strip() == "")
)

empty_data = df[empty_mask].copy()

print("Jumlah teks kosong:", len(empty_data))

if len(empty_data) > 0:

    print("\nData yang tidak memiliki teks:")
    print(empty_data[["stars", "text", "text_stemmed"]].to_string(index=False))

    # Menyimpan data yang dikeluarkan
    empty_data.to_csv(
        OUTPUT_DIR / "dokumen_kosong.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nData kosong disimpan ke dokumen_kosong.csv")

else:

    print("Semua dokumen memiliki teks.")


# ==================================================
# 5. FILTERING DOKUMEN
# ==================================================

print("\n====== FILTERING DOKUMEN ======")

df = df[~empty_mask].copy()

documents = df["text_stemmed"].tolist()

print("Dokumen awal:", len(empty_data) + len(df))
print("Dokumen digunakan:", len(documents))
print("Dokumen dikeluarkan:", len(empty_data))


# ==================================================
# 6. PEMBOBOTAN TF-IDF
# ==================================================

print("\n====== PROSES TF-IDF ======")

vectorizer = TfidfVectorizer(
    min_df=2,
    max_df=0.95,
    ngram_range=(1, 1)
)

tfidf_matrix = vectorizer.fit_transform(documents)


# ==================================================
# 7. MENYIMPAN HASIL TF-IDF
# ==================================================

print("\n====== MENYIMPAN HASIL TF-IDF ======")

save_npz(
    OUTPUT_DIR / "tfidf_matrix.npz",
    tfidf_matrix
)

joblib.dump(
    vectorizer,
    OUTPUT_DIR / "tfidf_vectorizer.pkl"
)

feature_names = vectorizer.get_feature_names_out()

pd.DataFrame({
    "kata": feature_names
}).to_csv(
    OUTPUT_DIR / "tfidf_features.csv",
    index=False,
    encoding="utf-8-sig"
)

# Menyimpan data yang digunakan agar urutannya
# tetap sesuai dengan baris matriks TF-IDF
df.to_csv(
    OUTPUT_DIR / "data_tfidf.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 8. RINGKASAN HASIL
# ==================================================

print("\n====== HASIL TF-IDF ======")

print("Jumlah dokumen:", tfidf_matrix.shape[0])
print("Jumlah fitur:", tfidf_matrix.shape[1])
print("Ukuran matriks:", tfidf_matrix.shape)

print("\nContoh 10 fitur pertama:")
print(feature_names[:10])

print("\n====== FILE BERHASIL DISIMPAN ======")

print("- tfidf_matrix.npz")
print("- tfidf_vectorizer.pkl")
print("- tfidf_features.csv")
print("- data_tfidf.csv")

print("\n====== PROSES SELESAI ======")
