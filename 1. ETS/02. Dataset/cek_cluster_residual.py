
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
FOLDER = BASE_DIR / "Processed Data" / "Eksperimen_B" / "Analisis_K9"

FILE = FOLDER / "hasil_cluster_k9.csv"

df = pd.read_csv(FILE)

# Ambil seluruh ulasan Cluster 4
cluster = df[df["cluster"] == 4].copy()

print("=" * 60)
print("PEMERIKSAAN CLUSTER 4 - EXPERIMENT B K=9")
print("=" * 60)

print(f"Jumlah ulasan: {len(cluster)}")

# Simpan seluruh ulasan agar mudah diperiksa
output = FOLDER / "pemeriksaan_cluster_4.csv"
cluster.to_csv(output, index=False, encoding="utf-8-sig")

print(f"\nFile tersimpan: {output}")

# Tampilkan seluruh ulasan
for nomor, teks in enumerate(cluster["text_stemmed"], start=1):
    print(f"{nomor}. {teks}")

print("\nPemeriksaan selesai.")
