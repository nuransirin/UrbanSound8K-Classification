import os, csv

ROOT = "data/UrbanSound8K"   # proje klasörüne göre yol
AUDIO = os.path.join(ROOT, "audio")
CSV_PATH = os.path.join(ROOT, "metadata", "UrbanSound8K.csv")

# 1) Her fold klasöründe kaç .wav dosyası var?
total = 0
for i in range(1, 11):
    fold_dir = os.path.join(AUDIO, f"fold{i}")
    n = len([f for f in os.listdir(fold_dir) if f.endswith(".wav")])
    total += n
    print(f"fold{i}: {n} wav")
print("Toplam wav:", total)

# 2) Metadata dosyasını oku
with open(CSV_PATH, newline="") as f:
    rows = list(csv.DictReader(f))
print("CSV satır sayısı:", len(rows))
print("Sütunlar:", list(rows[0].keys()))
print("Sınıflar:", sorted(set(r["class"] for r in rows)))

# 3) CSV'deki her dosya diskte gerçekten var mı?
missing = 0
for r in rows:
    path = os.path.join(AUDIO, f"fold{r['fold']}", r["slice_file_name"])
    if not os.path.exists(path):
        missing += 1
print("Diskte bulunamayan dosya:", missing)