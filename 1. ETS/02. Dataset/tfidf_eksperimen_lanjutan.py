
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "Processed Data"

print("Memuat dataset preprocessing...")

data = pd.read_csv(
    PROCESSED_DIR / "kopi_kenangan_preprocessed.csv"
)

data = data[
    data["text_stemmed"].fillna("").str.strip() != ""
].copy()

teks = data["text_stemmed"].tolist()

print("Jumlah dokumen:", len(teks))

EKSPERIMEN = {
    "Eksperimen_C": {
        "ngram_range": (1, 2),
        "min_df": 3,
        "max_df": 0.80
    },
    "Eksperimen_D": {
        "ngram_range": (1, 2),
        "min_df": 3,
        "max_df": 0.70
    }
}

for nama, parameter in EKSPERIMEN.items():

    print("\n" + "=" * 50)
    print(nama)
    print("=" * 50)

    vectorizer = TfidfVectorizer(
        ngram_range=parameter["ngram_range"],
        min_df=parameter["min_df"],
        max_df=parameter["max_df"]
    )

    X = vectorizer.fit_transform(teks)

    folder = PROCESSED_DIR / nama
    folder.mkdir(exist_ok=True)

    save_npz(folder / "tfidf_matrix.npz", X)

    pd.to_pickle(
        vectorizer,
        folder / "tfidf_vectorizer.pkl"
    )

    pd.DataFrame({
        "kata": vectorizer.get_feature_names_out()
    }).to_csv(
        folder / "tfidf_features.csv",
        index=False
    )

    data.to_csv(
        folder / "data_tfidf.csv",
        index=False
    )

    print("Jumlah dokumen:", X.shape[0])
    print("Jumlah fitur:", X.shape[1])
    print("Ukuran matriks:", X.shape)

print("\nSELURUH EKSPERIMEN TF-IDF SELESAI")

