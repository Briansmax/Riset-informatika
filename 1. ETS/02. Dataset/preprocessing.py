
# ==================================================
# 1. IMPORT LIBRARY
# ==================================================

import pandas as pd
import re
from pathlib import Path
from tqdm import tqdm

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


# ==================================================
# 2. PENGATURAN PATH
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Raw data" / "kopi_kenangan_raw.xlsx"
OUTPUT_DIR = BASE_DIR / "Processed Data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 3. MEMBACA DATASET
# ==================================================

print("\n====== MEMBACA DATASET ======")

df = pd.read_excel(DATA_PATH)

print("Jumlah data awal:", len(df))

# Memastikan kolom penting tersedia
kolom_wajib = ["reviewUrl", "text", "stars"]

for kolom in kolom_wajib:
    if kolom not in df.columns:
        raise ValueError(f"Kolom {kolom} tidak ditemukan dalam dataset.")


# ==================================================
# 4. DATA CLEANING
# ==================================================

print("\n====== DATA CLEANING ======")

# Menyelamatkan ulasan dari kolom Unnamed: 9
if "Unnamed: 9" in df.columns:

    extra = df["Unnamed: 9"].dropna()

    for idx, value in extra.items():

        tambahan = str(value).strip()

        if not tambahan:
            continue

        teks_awal = df.at[idx, "text"]

        if pd.isna(teks_awal) or not str(teks_awal).strip():
            df.at[idx, "text"] = tambahan
        else:
            df.at[idx, "text"] = str(teks_awal) + " " + tambahan


# Menghapus kolom tambahan Unnamed
unnamed_cols = [
    col for col in df.columns
    if str(col).startswith("Unnamed:")
]

df = df.drop(columns=unnamed_cols)


# Menghapus baris tanpa identitas ulasan
df = df.dropna(subset=["reviewUrl"])


# Menghapus duplikasi berdasarkan reviewUrl
df = df.drop_duplicates(
    subset=["reviewUrl"],
    keep="first"
).copy()


# Menangani teks kosong
df["text"] = df["text"].fillna("")


# Menyimpan hasil cleaning
clean_path = OUTPUT_DIR / "kopi_kenangan_clean.csv"

df.to_csv(
    clean_path,
    index=False,
    encoding="utf-8-sig"
)

print("Jumlah data setelah cleaning:", len(df))
print("Duplikasi URL:", df.duplicated(subset=["reviewUrl"]).sum())
print("File cleaning:", clean_path)


# ==================================================
# 5. CASE FOLDING DAN CLEANING
# ==================================================

print("\n====== CASE FOLDING DAN CLEANING ======")

# Case Folding
df["text_clean"] = df["text"].astype(str).str.lower()


def cleaning_text(text):

    # Menghapus URL
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Mempertahankan huruf, angka, dan spasi
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Menghapus spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()

    return text


df["text_clean"] = df["text_clean"].apply(cleaning_text)

print("\n=== HASIL CASE FOLDING & CLEANING ===")
print(df[["text", "text_clean"]].head(10))


# ==================================================
# 6. NORMALISASI KATA
# ==================================================

print("\n====== NORMALISASI KATA ======")

normalisasi_kata = {

    # Bahasa informal
    "bngt": "banget",
    "bgt": "banget",
    "udh": "sudah",
    "udah": "sudah",

    # Variasi kata negasi
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",

    # Variasi kata lainnya
    "nyaa": "nya",
    "kopinyaa": "kopi"
}


def normalisasi_text(text):

    words = text.split()

    words = [
        normalisasi_kata.get(word, word)
        for word in words
    ]

    return " ".join(words)


df["text_clean"] = df["text_clean"].apply(normalisasi_text)

print("\n=== HASIL NORMALISASI ===")
print(df[["text", "text_clean"]].head(10))


# ==================================================
# 7. TOKENISASI
# ==================================================

print("\n====== TOKENISASI ======")

df["tokens"] = df["text_clean"].apply(
    lambda text: text.split()
)

print("\n=== HASIL TOKENISASI ===")
print(df[["text_clean", "tokens"]].head(10))


# ==================================================
# 8. STOPWORD REMOVAL
# ==================================================

print("\n====== STOPWORD REMOVAL ======")

factory = StopWordRemoverFactory()

stopwords = set(factory.get_stop_words())


# Kata negasi dan kata penting yang harus dipertahankan
kata_penting = {
    "tidak", "bukan", "belum",
    "jangan", "kurang", "tanpa"
}

stopwords.difference_update(kata_penting)


# Tambahan stopword bahasa Inggris
stopwords.update([
    "the", "is", "are", "was", "were",
    "and", "or", "of", "to", "in",
    "at", "for", "with", "it", "this",
    "that", "very", "so"
])


# Kata umum yang kurang informatif
stopwords.update([
    "nya"
])


def remove_stopwords(tokens):

    return [
        word for word in tokens
        if word not in stopwords
    ]


df["tokens_clean"] = df["tokens"].apply(remove_stopwords)


print("\n=== HASIL STOPWORD REMOVAL ===")
print(df[["tokens", "tokens_clean"]].head(10))


# Pemeriksaan kata negasi
print("\n=== PEMERIKSAAN KATA PENTING ===")

for kata in sorted(kata_penting):

    status = (
        "DIPERTAHANKAN"
        if kata not in stopwords
        else "DIHAPUS"
    )

    print(f"{kata}: {status}")


# ==================================================
# 9. STEMMING
# ==================================================

print("\n====== STEMMING ======")

factory_stemmer = StemmerFactory()

stemmer = factory_stemmer.create_stemmer()


# Mengambil seluruh kata unik
unique_words = sorted(set(
    word
    for tokens in df["tokens_clean"]
    for word in tokens
))


# Cache hasil stemming
stem_cache = {}

print("\n=== PROSES STEMMING ===")

for word in tqdm(
    unique_words,
    desc="Stemming kata",
    unit="kata"
):

    stem_cache[word] = stemmer.stem(word)


# Menerapkan hasil stemming
def stemming_text(tokens):

    return [
        stem_cache[word]
        for word in tokens
    ]


df["tokens_stemmed"] = df["tokens_clean"].apply(stemming_text)


# Menggabungkan token menjadi teks
df["text_stemmed"] = df["tokens_stemmed"].apply(
    lambda tokens: " ".join(tokens)
)


print("\nStemming selesai!")


# ==================================================
# 10. MENYIMPAN HASIL PREPROCESSING
# ==================================================

print("\n====== MENYIMPAN HASIL PREPROCESSING ======")

OUTPUT_PATH = OUTPUT_DIR / "kopi_kenangan_preprocessed.csv"

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 11. RINGKASAN HASIL
# ==================================================

print("\n====== PREPROCESSING SELESAI ======")

jumlah_teks_kosong = (
    df["text_stemmed"].fillna("").str.strip().eq("").sum()
)

print("Jumlah data:", len(df))
print("Jumlah kata unik:", len(unique_words))
print("Jumlah teks kosong:", jumlah_teks_kosong)

print("\nContoh hasil preprocessing:")

print(
    df[["text", "text_clean", "text_stemmed"]].head(10)
)

print("\nFile tersimpan:", OUTPUT_PATH)

print("\n====== SELURUH PROSES SELESAI ======")
