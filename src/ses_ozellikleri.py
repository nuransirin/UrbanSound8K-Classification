import os
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = "data/UrbanSound8K"
df = pd.read_csv(os.path.join(ROOT, "metadata", "UrbanSound8K.csv"))

# 1) Süre: CSV'deki bitiş ve başlangıç zamanlarının farkı (saniye)
df["sure"] = df["end"] - df["start"]
print(df["sure"].describe())
print("4 saniyeden kısa kayıt oranı:", round((df["sure"] < 3.99).mean(), 3))
print(df.groupby("class")["sure"].mean().round(2))

# 2) Her dosyanın başlığından örnekleme hızı ve kanal sayısını oku
hizlar, kanallar, okunamayan = [], [], 0
for _, satir in tqdm(df.iterrows(), total=len(df)):
    yol = os.path.join(ROOT, "audio", f"fold{satir['fold']}", satir["slice_file_name"])
    try:
        bilgi = sf.info(yol)
        hizlar.append(bilgi.samplerate)
        kanallar.append(bilgi.channels)
    except Exception:
        hizlar.append(None)
        kanallar.append(None)
        okunamayan += 1

df["ornekleme_hizi"] = hizlar
df["kanal"] = kanallar
print("Okunamayan dosya:", okunamayan)
print(df["ornekleme_hizi"].value_counts())
print(df["kanal"].value_counts())

# 3) Kaydet: tablo ve süre histogramı
df.to_csv("results/ses_ozellikleri.csv", index=False)
plt.hist(df["sure"], bins=40, color="steelblue")
plt.xlabel("Süre (saniye)")
plt.ylabel("Kayıt sayısı")
plt.title("UrbanSound8K kayıt süreleri")
plt.savefig("results/sure_dagilimi.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: results/ses_ozellikleri.csv ve results/sure_dagilimi.png")