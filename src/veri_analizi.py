import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "data/UrbanSound8K/metadata/UrbanSound8K.csv"

# 1) Metadata tablosunu oku: her satır bir ses kaydı
df = pd.read_csv(CSV_PATH)
print("Toplam kayıt:", len(df))

# 2) Fold numarasına göre küme adı ekle (hazır fold yapısını bozmuyoruz)
def kume_adi(fold):
    if fold <= 8:
        return "egitim"
    elif fold == 9:
        return "dogrulama"
    else:
        return "test"

df["kume"] = df["fold"].apply(kume_adi)
print(df["kume"].value_counts())

# 3) Sınıf x küme tablosu
tablo = pd.crosstab(df["class"], df["kume"])[["egitim", "dogrulama", "test"]]
tablo["toplam"] = tablo.sum(axis=1)
print(tablo)
tablo.to_csv("results/sinif_dagilimi.csv")

# 4) Sınıf dağılımı grafiği
tablo["toplam"].sort_values().plot(kind="barh", color="steelblue")
plt.xlabel("Kayıt sayısı")
plt.ylabel("Sınıf")
plt.title("UrbanSound8K sınıf dağılımı")
plt.savefig("results/sinif_dagilimi.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: results/sinif_dagilimi.csv ve results/sinif_dagilimi.png")