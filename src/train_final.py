import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt

from model import BasitCNN


# ==================================================
# 1. DENEY AYARLARI
# ==================================================

p = argparse.ArgumentParser()

p.add_argument("--isim", required=True)
p.add_argument("--lr", type=float, default=0.001)
p.add_argument("--dropout", type=float, default=0.3)
p.add_argument("--epoch", type=int, default=30)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--patience", type=int, default=7)

# Veri artirma ayarlari
p.add_argument("--augment", action="store_true")
p.add_argument("--freq_mask", type=int, default=8)
p.add_argument("--time_mask", type=int, default=20)

a = p.parse_args()

if a.patience < 1 or a.epoch < 1 or a.batch < 1:
    p.error("Patience, epoch ve batch en az 1 olmalidir.")

if not 0 <= a.dropout < 1:
    p.error("Dropout 0 ile 1 arasinda olmalidir.")

if a.lr <= 0:
    p.error("Learning rate pozitif olmalidir.")

if a.freq_mask < 0 or a.time_mask < 0:
    p.error("Maske boyutlari negatif olamaz.")


# ==================================================
# 2. DOSYA VE KLASOR KONTROLLERI
# ==================================================

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

model_yolu = Path(f"models/{a.isim}.pt")
gecmis_yolu = Path(f"results/{a.isim}_gecmis.json")
grafik_yolu = Path(f"results/{a.isim}_egriler.png")

# Eski deneylerin uzerine yazilmasini engelle

if any(yol.exists() for yol in [
    model_yolu,
    gecmis_yolu,
    grafik_yolu
]):
    raise FileExistsError(
        "Bu deney ismi zaten kullanilmis. "
        "Farkli bir --isim seciniz."
    )


# ==================================================
# 3. RASTGELELIK VE CIHAZ AYARLARI
# ==================================================

torch.manual_seed(a.seed)
np.random.seed(a.seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(a.seed)

cihaz = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 50)
print("DENEY BASLATILIYOR")
print("=" * 50)

print("Cihaz:", cihaz)

if cihaz == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Deney ayarlari:", vars(a))
print("Veri artirma:", a.augment)


# ==================================================
# 4. VERILERIN YUKLENMESI
# ==================================================

veri_yolu = Path("data/ozellikler.npz")

if not veri_yolu.exists():
    raise FileNotFoundError(
        "data/ozellikler.npz dosyasi bulunamadi."
    )

veri = np.load(veri_yolu)

X = veri["mel"]
y = veri["etiket"]
fold = veri["fold"]

print("\nVeri boyutu:", X.shape)
print("Toplam kayit:", len(y))

# Normalizasyon sadece egitim verisinden hesaplanir

ort = float(X[fold <= 8].mean())
std = float(X[fold <= 8].std())

if std == 0:
    raise ValueError("Standart sapma sifir olamaz.")

X = ((X - ort) / std).astype(np.float32)

print("Normalizasyon ortalamasi:", ort)
print("Normalizasyon standart sapmasi:", std)


# ==================================================
# 5. DATA LOADER
# ==================================================

def yukleyici(maske, karistir):

    girdiler = torch.tensor(
        X[maske],
        dtype=torch.float32
    ).unsqueeze(1)

    etiketler = torch.tensor(
        y[maske],
        dtype=torch.long
    )

    return DataLoader(
        TensorDataset(girdiler, etiketler),
        batch_size=a.batch,
        shuffle=karistir
    )


# Fold 1-8: Egitim
# Fold 9: Dogrulama
# Fold 10: Test (bu deneyde kullanilmaz)

egitim_yukleyici = yukleyici(
    fold <= 8,
    karistir=True
)

dogrulama_yukleyici = yukleyici(
    fold == 9,
    karistir=False
)

print("\nEgitim kayit sayisi:", int((fold <= 8).sum()))
print("Dogrulama kayit sayisi:", int((fold == 9).sum()))
print("Test kayit sayisi:", int((fold == 10).sum()))


# ==================================================
# 6. SPEC AUGMENT - VERI ARTIRMA
# ==================================================

def spec_augment(x):

    # Orijinal veriyi degistirmemek icin kopyala
    x = x.clone()

    # Spektrogram boyutlari
    frekans_boyutu = x.size(2)
    zaman_boyutu = x.size(3)

    max_f = min(a.freq_mask, frekans_boyutu)
    max_t = min(a.time_mask, zaman_boyutu)

    for i in range(x.size(0)):

        # ------------------------------------------
        # Frequency Masking
        # ------------------------------------------

        f = np.random.randint(0, max_f + 1)

        if f > 0:

            f0 = np.random.randint(
                0,
                frekans_boyutu - f + 1
            )

            x[i, :, f0:f0 + f, :] = 0

        # ------------------------------------------
        # Time Masking
        # ------------------------------------------

        t = np.random.randint(0, max_t + 1)

        if t > 0:

            t0 = np.random.randint(
                0,
                zaman_boyutu - t + 1
            )

            x[i, :, :, t0:t0 + t] = 0

    return x


# ==================================================
# 7. MODEL VE OPTIMIZASYON
# ==================================================

model = BasitCNN(
    dropout=a.dropout
).to(cihaz)

kayip_fn = nn.CrossEntropyLoss()

optim = torch.optim.Adam(
    model.parameters(),
    lr=a.lr
)

parametre_sayisi = sum(
    parametre.numel()
    for parametre in model.parameters()
    if parametre.requires_grad
)

print("\nModel: Basit CNN")
print("Egitilebilir parametre:", parametre_sayisi)

if a.augment:
    print("SpecAugment aktif.")
    print("Maksimum frekans maskesi:", a.freq_mask)
    print("Maksimum zaman maskesi:", a.time_mask)
else:
    print("SpecAugment kapali.")


# ==================================================
# 8. BIR EPOCH EGITIM VEYA DOGRULAMA
# ==================================================

def bir_epoch(veri_yukleyici, egit):

    model.train(egit)

    toplam_kayip = 0.0
    dogru = 0
    adet = 0

    tum_tahminler = []
    tum_etiketler = []

    with torch.set_grad_enabled(egit):

        for xb, yb in veri_yukleyici:

            xb = xb.to(cihaz)
            yb = yb.to(cihaz)

            # Veri artirma SADECE egitimde uygulanir

            if egit and a.augment:
                xb = spec_augment(xb)

            if egit:
                optim.zero_grad()

            cikti = model(xb)

            kayip = kayip_fn(cikti, yb)

            if egit:
                kayip.backward()
                optim.step()

            tahmin = cikti.argmax(1)

            toplam_kayip += kayip.item() * len(yb)

            dogru += (
                tahmin == yb
            ).sum().item()

            adet += len(yb)

            tum_tahminler.extend(
                tahmin.detach().cpu().tolist()
            )

            tum_etiketler.extend(
                yb.detach().cpu().tolist()
            )

    ortalama_kayip = toplam_kayip / adet

    accuracy = dogru / adet

    macro_f1 = f1_score(
        tum_etiketler,
        tum_tahminler,
        labels=list(range(10)),
        average="macro",
        zero_division=0
    )

    return ortalama_kayip, accuracy, macro_f1


# ==================================================
# 9. EGITIM GECMISI
# ==================================================

gecmis = {

    "egitim_kayip": [],
    "egitim_acc": [],
    "egitim_f1": [],

    "dogrulama_kayip": [],
    "dogrulama_acc": [],
    "dogrulama_f1": []
}

en_iyi_kayip = float("inf")
en_iyi_epoch = 0

iyilesmeme_sayaci = 0

erken_durdu = False

baslangic = time.time()


# ==================================================
# 10. EARLY STOPPING ILE EGITIM DONGUSU
# ==================================================

print("\n" + "=" * 50)
print("EGITIM BASLADI")
print("=" * 50)

for epoch in range(1, a.epoch + 1):

    # Egitim

    ek, ea, ef = bir_epoch(
        egitim_yukleyici,
        egit=True
    )

    # Dogrulama

    dk, da, df = bir_epoch(
        dogrulama_yukleyici,
        egit=False
    )

    # Sonuclari kaydet

    gecmis["egitim_kayip"].append(ek)
    gecmis["egitim_acc"].append(ea)
    gecmis["egitim_f1"].append(ef)

    gecmis["dogrulama_kayip"].append(dk)
    gecmis["dogrulama_acc"].append(da)
    gecmis["dogrulama_f1"].append(df)

    isaret = ""

    # En iyi model kontrolu

    if dk < en_iyi_kayip:

        en_iyi_kayip = dk
        en_iyi_epoch = epoch

        iyilesmeme_sayaci = 0

        torch.save({

            "model": model.state_dict(),
            "ort": ort,
            "std": std,
            "ayarlar": vars(a)

        }, model_yolu)

        isaret = " * En iyi model"

    else:

        iyilesmeme_sayaci += 1

    # Terminal ciktisi

    print(

        f"Epoch {epoch:2d} | "
        f"Train Loss: {ek:.4f} | "
        f"Train Acc: {ea:.4f} | "
        f"Val Loss: {dk:.4f} | "
        f"Val Acc: {da:.4f} | "
        f"Val F1: {df:.4f} | "
        f"Patience: {iyilesmeme_sayaci}/{a.patience}"
        f"{isaret}"

    )

    # Early stopping kontrolu

    if iyilesmeme_sayaci >= a.patience:

        erken_durdu = True

        print(
            f"\nEarly stopping: "
            f"Egitim {epoch}. epoch'ta durduruldu."
        )

        break


# ==================================================
# 11. SONUCLARIN HESAPLANMASI
# ==================================================

sure = round(time.time() - baslangic, 1)

tamamlanan_epoch = len(
    gecmis["egitim_kayip"]
)

if en_iyi_epoch == 0:

    raise RuntimeError(
        "Gecerli bir model kaydedilemedi."
    )

en_iyi_acc = gecmis[
    "dogrulama_acc"
][en_iyi_epoch - 1]

en_iyi_f1 = gecmis[
    "dogrulama_f1"
][en_iyi_epoch - 1]


print("\n" + "=" * 50)
print("EGITIM TAMAMLANDI")
print("=" * 50)

print("Deney:", a.isim)
print("Egitim suresi:", sure, "saniye")

print(
    "Tamamlanan epoch:",
    tamamlanan_epoch
)

print(
    "En iyi epoch:",
    en_iyi_epoch
)

print(
    "En iyi dogrulama kaybi:",
    round(en_iyi_kayip, 4)
)

print(
    "Kaydedilen model Val Accuracy:",
    round(en_iyi_acc, 4)
)

print(
    "Kaydedilen model Val Macro F1:",
    round(en_iyi_f1, 4)
)

print("Early stopping:", erken_durdu)
print("SpecAugment:", a.augment)


# ==================================================
# 12. JSON SONUC DOSYASI
# ==================================================

with open(
    gecmis_yolu,
    "w",
    encoding="utf-8"
) as f:

    json.dump({

        "ayarlar": vars(a),
        "cihaz": cihaz,
        "parametre_sayisi": parametre_sayisi,
        "sure_sn": sure,

        "tamamlanan_epoch": tamamlanan_epoch,
        "en_iyi_epoch": en_iyi_epoch,

        "en_iyi_kayip": en_iyi_kayip,
        "en_iyi_val_acc": en_iyi_acc,
        "en_iyi_val_f1": en_iyi_f1,

        "erken_durdu": erken_durdu,

        "norm_ort": ort,
        "norm_std": std,

        "veri_artirma": a.augment,

        **gecmis

    }, f, indent=2)


# ==================================================
# 13. EGITIM GRAFIKLERI
# ==================================================

epochlar = range(
    1,
    tamamlanan_epoch + 1
)

fig, (sol, orta, sag) = plt.subplots(
    1,
    3,
    figsize=(18, 5)
)


# Loss grafigi

sol.plot(
    epochlar,
    gecmis["egitim_kayip"],
    label="Egitim"
)

sol.plot(
    epochlar,
    gecmis["dogrulama_kayip"],
    label="Dogrulama"
)

sol.set_title("Loss")
sol.set_xlabel("Epoch")
sol.set_ylabel("Loss")


# Accuracy grafigi

orta.plot(
    epochlar,
    gecmis["egitim_acc"],
    label="Egitim"
)

orta.plot(
    epochlar,
    gecmis["dogrulama_acc"],
    label="Dogrulama"
)

orta.set_title("Accuracy")
orta.set_xlabel("Epoch")
orta.set_ylabel("Accuracy")


# Macro F1 grafigi

sag.plot(
    epochlar,
    gecmis["egitim_f1"],
    label="Egitim"
)

sag.plot(
    epochlar,
    gecmis["dogrulama_f1"],
    label="Dogrulama"
)

sag.set_title("Macro F1")
sag.set_xlabel("Epoch")
sag.set_ylabel("Macro F1")


# En iyi epoch cizgisi

for eksen in (sol, orta, sag):

    eksen.axvline(
        en_iyi_epoch,
        color="gray",
        linestyle="--",
        label="En iyi epoch"
    )

    eksen.legend()
    eksen.grid(alpha=0.3)


fig.suptitle(
    f"{a.isim} | "
    f"LR={a.lr} | "
    f"Dropout={a.dropout} | "
    f"Augment={a.augment}"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    grafik_yolu,
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 14. KAYDEDILEN DOSYALAR
# ==================================================

print("\nKaydedilen dosyalar:")

print(model_yolu)
print(gecmis_yolu)
print(grafik_yolu)