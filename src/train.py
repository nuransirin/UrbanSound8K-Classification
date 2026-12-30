import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from model import BasitCNN

# 1) Ayarlar: komut satırından değiştirilebilir, böylece deneylerde kodu değiştirmeyiz
p = argparse.ArgumentParser()
p.add_argument("--isim", default="cnn_temel")
p.add_argument("--lr", type=float, default=0.001)
p.add_argument("--dropout", type=float, default=0.3)
p.add_argument("--epoch", type=int, default=30)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
print("Cihaz:", cihaz, "| Ayarlar:", vars(a))

# 2) Veriyi yükle; normalizasyon değerleri YALNIZCA eğitim fold'larından
veri = np.load("data/ozellikler.npz")
X, y, fold = veri["mel"], veri["etiket"], veri["fold"]
ort, std = float(X[fold <= 8].mean()), float(X[fold <= 8].std())
X = (X - ort) / std

def yukleyici(maske, karistir):
    girdiler = torch.tensor(X[maske]).unsqueeze(1)          # (N, 1, 64, 173)
    etiketler = torch.tensor(y[maske], dtype=torch.long)
    return DataLoader(TensorDataset(girdiler, etiketler), batch_size=a.batch, shuffle=karistir)

egitim_yukleyici = yukleyici(fold <= 8, karistir=True)
dogrulama_yukleyici = yukleyici(fold == 9, karistir=False)

# 3) Model, kayıp fonksiyonu, optimizasyon algoritması
model = BasitCNN(dropout=a.dropout).to(cihaz)
kayip_fn = nn.CrossEntropyLoss()
optim = torch.optim.Adam(model.parameters(), lr=a.lr)

def bir_epoch(veri_yukleyici, egit):
    model.train(egit)                      # eğitimde dropout açık, değerlendirmede kapalı
    toplam_kayip, dogru, adet = 0.0, 0, 0
    with torch.set_grad_enabled(egit):
        for xb, yb in veri_yukleyici:
            xb, yb = xb.to(cihaz), yb.to(cihaz)
            cikti = model(xb)
            kayip = kayip_fn(cikti, yb)
            if egit:
                optim.zero_grad()
                kayip.backward()           # gradyanları hesapla
                optim.step()               # ağırlıkları güncelle
            toplam_kayip += kayip.item() * len(yb)
            dogru += (cikti.argmax(1) == yb).sum().item()
            adet += len(yb)
    return toplam_kayip / adet, dogru / adet

# 4) Eğitim döngüsü: en düşük doğrulama kaybına sahip modeli sakla
gecmis = {"egitim_kayip": [], "egitim_acc": [], "dogrulama_kayip": [], "dogrulama_acc": []}
en_iyi_kayip, en_iyi_epoch = float("inf"), 0
baslangic = time.time()
for epoch in range(1, a.epoch + 1):
    ek, ea = bir_epoch(egitim_yukleyici, egit=True)
    dk, da = bir_epoch(dogrulama_yukleyici, egit=False)
    for anahtar, deger in zip(gecmis, [ek, ea, dk, da]):
        gecmis[anahtar].append(round(deger, 4))
    isaret = ""
    if dk < en_iyi_kayip:
        en_iyi_kayip, en_iyi_epoch, isaret = dk, epoch, " *"
        torch.save({"model": model.state_dict(), "ort": ort, "std": std, "ayarlar": vars(a)},
                   f"models/{a.isim}.pt")
    print(f"Epoch {epoch:2d} | eğitim kayıp {ek:.4f} acc {ea:.4f} | doğrulama kayıp {dk:.4f} acc {da:.4f}{isaret}")

sure = round(time.time() - baslangic, 1)
print(f"Bitti: {sure} sn | en iyi epoch: {en_iyi_epoch} (doğrulama kayıp {en_iyi_kayip:.4f})")

# 5) Geçmişi ve eğrileri kaydet
with open(f"results/{a.isim}_gecmis.json", "w") as f:
    json.dump({"ayarlar": vars(a), "cihaz": cihaz, "sure_sn": sure, "en_iyi_epoch": en_iyi_epoch,
               "norm_ort": ort, "norm_std": std, **gecmis}, f, indent=2)

epochlar = range(1, a.epoch + 1)
fig, (sol, sag) = plt.subplots(1, 2, figsize=(12, 4))
sol.plot(epochlar, gecmis["egitim_kayip"], label="Eğitim")
sol.plot(epochlar, gecmis["dogrulama_kayip"], label="Doğrulama")
sol.axvline(en_iyi_epoch, color="gray", linestyle="--", label="En iyi epoch")
sol.set_xlabel("Epoch"); sol.set_ylabel("Kayıp"); sol.set_title("Kayıp"); sol.legend()
sag.plot(epochlar, gecmis["egitim_acc"], label="Eğitim")
sag.plot(epochlar, gecmis["dogrulama_acc"], label="Doğrulama")
sag.set_xlabel("Epoch"); sag.set_ylabel("Accuracy"); sag.set_title("Accuracy"); sag.legend()
plt.savefig(f"results/{a.isim}_egriler.png", dpi=150, bbox_inches="tight")
print(f"Kaydedildi: models/{a.isim}.pt, results/{a.isim}_gecmis.json, results/{a.isim}_egriler.png")