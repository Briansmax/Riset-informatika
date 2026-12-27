
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz
import joblib

# =====================================
# 1. PENGATURAN PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "Processed Data"

DATA_PATH = PROCESSED_DIR / "kopi_kenangan_preprocessed.csv"

# =====================================
# 2. MEMBACA DATA
# =====================================

print("Memuat dataset preprocessing...")

df = pd.read_csv(DATA_PATH)

df = df[
    df["text_stemmed"].notna() &
    (df["text_stemmed"].str.strip() != "")
].copy()

documents = df["text_stemmed"].tolist()

print("Jumlah dokumen:", len(documents))

# =====================================
# 3. KONFIGURASI EKSPERIMEN
# =====================================

experiments = {
    "A": {
        "min_df": 2,
        "max_df": 0.95,
        "ngram_range": (1, 2)
    },
    "B": {
        "min_df": 3,
        "max_df": 0.95,
        "ngram_range": (1, 2)
    }
}

# =====================================
# 4. PROSES TF-IDF
# =====================================

for name, config in experiments.items():

    print(f"\n====== EKSPERIMEN {name} ======")

    vectorizer = TfidfVectorizer(**config)

    matrix = vectorizer.fit_transform(documents)

    output_dir = PROCESSED_DIR / f"Eksperimen_{name}"
    output_dir.mkdir(exist_ok=True)

    save_npz(
        output_dir / "tfidf_matrix.npz",
        matrix
    )

    joblib.dump(
        vectorizer,
        output_dir / "tfidf_vectorizer.pkl"
    )

    features = vectorizer.get_feature_names_out()

    pd.DataFrame({
        "kata": features
    }).to_csv(
        output_dir / "tfidf_features.csv",
        index=False,
        encoding="utf-8-sig"
    )

    df.to_csv(
        output_dir / "data_tfidf.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("Jumlah dokumen:", matrix.shape[0])
    print("Jumlah fitur:", matrix.shape[1])
    print("Ukuran matriks:", matrix.shape)

print("\nSELURUH EKSPERIMEN TF-IDF SELESAI")

