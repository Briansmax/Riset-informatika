
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "Processed Data"

TARGET = [
    {
        "nama": "Baseline K9",
        "folder": PROCESSED_DIR,
        "k": 9,
        "cluster": 2
    },
    {
        "nama": "Eksperimen B K9",
        "folder": PROCESSED_DIR / "Eksperimen_B",
        "k": 9,
        "cluster": 4
    }
]

for item in TARGET:
    file = (
        item["folder"]
        / f"Analisis_K{item['k']}"
        / f"hasil_cluster_k{item['k']}.csv"
    )

    data = pd.read_csv(file)

    hasil = data[data["cluster"] == item["cluster"]]

    print("\n" + "=" * 60)
    print(item["nama"])
    print("Cluster:", item["cluster"])
    print("Jumlah ulasan:", len(hasil))
    print("=" * 60)

    for i, teks in enumerate(hasil["text_stemmed"].head(30), start=1):
        print(f"{i}. {teks}")
