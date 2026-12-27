
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

FILE = (
    BASE_DIR
    / "Processed Data"
    / "Eksperimen_B"
    / "Analisis_K9"
    / "pemeriksaan_cluster_4.csv"
)

df = pd.read_csv(FILE)

# Hitung jumlah kata setiap ulasan
df["jumlah_kata"] = (
    df["text_stemmed"]
    .fillna("")
    .str.split()
    .str.len()
)

print("=" * 60)
print("ANALISIS PANJANG ULASAN CLUSTER 4")
print("=" * 60)

print("\nStatistik jumlah kata:")
print(df["jumlah_kata"].describe())

print("\nKategori panjang ulasan:")

kategori = pd.cut(
    df["jumlah_kata"],
    bins=[-1, 2, 5, 10, float("inf")],
    labels=["1-2 kata", "3-5 kata", "6-10 kata", ">10 kata"]
)

print(kategori.value_counts().sort_index())

print("\nContoh ulasan pendek (maksimal 2 kata):")

ulasan_pendek = df[df["jumlah_kata"] <= 2]

for nomor, teks in enumerate(
    ulasan_pendek["text_stemmed"], start=1
):
    print(f"{nomor}. {teks}")

print("\nTotal ulasan pendek:", len(ulasan_pendek))
print("Analisis selesai.")
