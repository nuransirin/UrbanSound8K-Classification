import argparse
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay)
from model import BasitCNN

SINIFLAR = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
            "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"]

p = argparse.ArgumentParser()
p.add_argument("--isim", default="cnn_temel")
a = p.parse_args()
cihaz = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Kaydedilmiş modeli ve eğitimde kullanılan normalizasyon değerlerini yükle
kayit = torch.load(f"models/{a.isim}.pt", map_location=cihaz)
model = BasitCNN(dropout=kayit["ayarlar"]["dropout"]).to(cihaz)
model.load_state_dict(kayit["model"])
model.eval()                                   # dropout kapalı, BatchNorm sabit

veri = np.load("data/ozellikler.npz")
X = (veri["mel"] - kayit["ort"]) / kayit["std"]
y, fold, dosya = veri["etiket"], veri["fold"], veri["dosya"]

# 2) Bir küme için tahmin üret
def tahmin_et(maske):
    girdiler = torch.tensor(X[maske]).unsqueeze(1)
    tahminler = []
    with torch.no_grad():
        for i in range(0, len(girdiler), 256):
            cikti = model(girdiler[i:i + 256].to(cihaz))
            tahminler.append(cikti.argmax(1).cpu().numpy())
    return np.concatenate(tahminler)

# 3) Doğrulama (karşılaştırma için) ve test metrikleri
sonuc = {"model": a.isim, "ayarlar": kayit["ayarlar"]}
for ad, maske in [("dogrulama", fold == 9), ("test", fold == 10)]:
    tahmin = tahmin_et(maske)
    acc = accuracy_score(y[maske], tahmin)
    f1 = f1_score(y[maske], tahmin, average="macro")
    sonuc[f"{ad}_accuracy"], sonuc[f"{ad}_macro_f1"] = round(acc, 4), round(f1, 4)
    print(f"{ad}: accuracy={acc:.4f}, macro F1={f1:.4f}")

# 4) Test kümesi için ayrıntılı rapor, tahmin listesi ve karmaşıklık matrisi
rapor = classification_report(y[fold == 10], tahmin, target_names=SINIFLAR, digits=3)
print(rapor)
with open(f"results/{a.isim}_test_rapor.txt", "w") as f:
    f.write(rapor)
with open(f"results/{a.isim}_test_sonuc.json", "w") as f:
    json.dump(sonuc, f, indent=2)
pd.DataFrame({"dosya": dosya[fold == 10],
              "gercek": [SINIFLAR[i] for i in y[fold == 10]],
              "tahmin": [SINIFLAR[i] for i in tahmin]}).to_csv(
    f"results/{a.isim}_test_tahminler.csv", index=False)

fig, eksen = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay.from_predictions(y[fold == 10], tahmin, display_labels=SINIFLAR,
                                        xticks_rotation=45, cmap="Blues", ax=eksen)
eksen.set_title(f"{a.isim}: test karmaşıklık matrisi")
plt.savefig(f"results/{a.isim}_test_karmasiklik.png", dpi=150, bbox_inches="tight")
print(f"Kaydedildi: results/{a.isim}_test_*")