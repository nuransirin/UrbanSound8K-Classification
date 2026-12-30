"""UrbanSound8K: 10 fold test tahminlerinden 5 dogru ve 5 yanlis ornek.
Calistirma: python -u src/hata_analizi.py
Bu dosya model egitmez; mevcut tahminleri ve mel ozelliklerini okur.
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / "results" / "cv_final"
OUT = ROOT / "results" / "hata_analizi"

SINIFLAR = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark",
    "drilling", "engine_idling", "gun_shot", "jackhammer",
    "siren", "street_music"
]
TURKCE = [
    "Klima", "Araç kornası", "Oynayan çocuklar", "Köpek havlaması",
    "Matkap", "Motor", "Silah sesi", "Hilti", "Siren", "Sokak müziği"
]


def csv_yaz(yol, satirlar):
    with yol.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)


def tahminleri_oku():
    kayitlar = []
    for fold in range(1, 11):
        yol = CV / f"fold_{fold:02d}" / "cnn_gru_tahminler.csv"
        if not yol.is_file():
            raise FileNotFoundError(f"Test tahmin dosyasi eksik: {yol}")
        with yol.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                row = {
                    "index": int(r["index"]), "fold": int(r["fold"]),
                    "dosya": r["dosya"], "gercek": int(r["gercek"]),
                    "tahmin": int(r["tahmin"]), "guven": float(r["guven"])
                }
                if (row["fold"] != fold or
                    row["gercek"] not in range(10) or row["tahmin"] not in range(10) or
                    not 0 <= row["guven"] <= 1):
                    raise ValueError(f"Gecersiz tahmin: {row}")
                kayitlar.append(row)
    return kayitlar


def dogrula(kayitlar, etiket, fold, dosya):
    # Her sesin tam olarak bir dis test tahmini olmasini kontrol et.
    n = len(etiket)
    if len(kayitlar) != n or {r["index"] for r in kayitlar} != set(range(n)):
        raise ValueError("Test satirlari eksik veya tekrarli.")
    cm = np.zeros((10, 10), dtype=int)
    for r in kayitlar:
        i = r["index"]
        if (etiket[i] != r["gercek"] or fold[i] != r["fold"] or
                str(dosya[i]) != r["dosya"]):
            raise ValueError(f"NPZ ile tahmin kaydi uyusmuyor: {r}")
        cm[r["gercek"], r["tahmin"]] += 1
    kayitli_cm = np.loadtxt(CV / "cnn_gru_cm.csv", delimiter=",", dtype=int)
    if not np.array_equal(cm, kayitli_cm):
        raise ValueError("Tahminlerden hesaplanan matris kayitli matrisle uyusmuyor.")
    return cm


def ortanca_ornek(grup):
    # En uc guven skorunu secmek yerine gruptaki ortancaya en yakin ornek.
    ortanca = float(np.median([r["guven"] for r in grup]))
    return min(grup, key=lambda r: (abs(r["guven"] - ortanca), r["index"]))


def ornek_bilgisi(r, cift, durum, hata_adedi):
    ses = Path("data") / "UrbanSound8K" / "audio" / f"fold{r['fold']}" / r["dosya"]
    sure = ""
    if (ROOT / ses).exists():
        try:
            import soundfile as sf
            sure = round(sf.info(str(ROOT / ses)).duration, 3)
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
    return {
        "cift": cift, "durum": durum, "index": r["index"], "fold": r["fold"],
        "dosya": r["dosya"], "gercek": SINIFLAR[r["gercek"]],
        "tahmin": SINIFLAR[r["tahmin"]], "guven": round(r["guven"], 6),
        "ses_suresi_sn": sure, "ses_yolu": ses.as_posix(),
        "secim_grubu_adedi": hata_adedi,
        "grafik": f"cift_{cift:02d}.png"
    }


def plot_cift(dogru, yanlis, mel, cift):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, r, durum in zip(axes, (dogru, yanlis), ("Doğru", "Yanlış")):
        image = ax.imshow(
            mel[r["index"]], origin="lower", aspect="auto",
            extent=[0, mel.shape[2] * 512 / 22050, 0, mel.shape[1]],
            cmap="magma", vmin=-80, vmax=0
        )
        ax.set_title(f"{durum} tahmin | Fold {r['fold']}\n"
                     f"Gerçek: {TURKCE[r['gercek']]} / Tahmin: {TURKCE[r['tahmin']]}\n"
                     f"Softmax skoru: %{100*r['guven']:.2f}", fontsize=10)
        ax.set_xlabel("Zaman (saniye)")
        ax.set_ylabel("Mel bandı")
        ax.text(0.5, -0.20, r["dosya"], transform=ax.transAxes,
                fontsize=8, ha="center")
    fig.colorbar(image, ax=axes, label="Göreli güç (dB)")
    fig.suptitle(f"Örnek çifti {cift}: {TURKCE[dogru['gercek']]}", fontsize=13)
    fig.savefig(OUT / f"cift_{cift:02d}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    kayitlar = tahminleri_oku()
    with np.load(ROOT / "data" / "ozellikler.npz", allow_pickle=False) as veri:
        etiket, fold, dosya = veri["etiket"], veri["fold"], veri["dosya"]
        mel = veri["mel"]
    if mel.shape != (len(etiket), 64, 173):
        raise ValueError(f"Mel boyutu beklenenden farkli: {mel.shape}")
    cm = dogrula(kayitlar, etiket, fold, dosya)

    # Mutlak yanlis tahmin sayisi en yuksek 5 gercek sinif.
    # Her birinde en sik karisilan hedef sinifi belirle.
    hata_sayisi = cm.sum(axis=1) - np.diag(cm)
    sirali = sorted(range(10), key=lambda c: (-int(hata_sayisi[c]), c))
    siniflar = [c for c in sirali if hata_sayisi[c] > 0 and cm[c, c] > 0][:5]
    if len(siniflar) != 5:
        raise ValueError("5 dogru/yanlis karsilastirma cifti icin yeterli sinif yok.")

    OUT.mkdir(parents=True, exist_ok=True)
    ozet, ornekler = [], []
    for c in sirali:
        diger = [k for k in range(10) if k != c]
        hedef = max(diger, key=lambda k: (cm[c, k], -k))
        toplam = int(cm[c].sum())
        ozet.append({
            "sinif": SINIFLAR[c], "toplam": toplam, "dogru": int(cm[c, c]),
            "yanlis": int(hata_sayisi[c]),
            "hata_orani": round(float(hata_sayisi[c] / toplam), 6) if toplam else "",
            "en_sik_karistirilan": SINIFLAR[hedef] if cm[c, hedef] else "",
            "karisma_adedi": int(cm[c, hedef])
        })

    for cift, c in enumerate(siniflar, 1):
        hedef = max((k for k in range(10) if k != c),
                    key=lambda k: (cm[c, k], -k))
        dogru_grup = [r for r in kayitlar if r["gercek"] == c and r["tahmin"] == c]
        yanlis_grup = [r for r in kayitlar if r["gercek"] == c and r["tahmin"] == hedef]
        dogru = ortanca_ornek(dogru_grup)
        yanlis = ortanca_ornek(yanlis_grup)
        ornekler.append(ornek_bilgisi(dogru, cift, "dogru", len(dogru_grup)))
        ornekler.append(ornek_bilgisi(yanlis, cift, "yanlis", len(yanlis_grup)))
        plot_cift(dogru, yanlis, mel, cift)
        print(f"CIFT {cift}: {SINIFLAR[c]} -> {SINIFLAR[hedef]}")
        print(f"  Dogru: {dogru['dosya']} | Fold {dogru['fold']} | skor {dogru['guven']:.4f}")
        print(f"  Yanlis: {yanlis['dosya']} | Fold {yanlis['fold']} | skor {yanlis['guven']:.4f}")
        print(f"  Karisma adedi: {cm[c, hedef]}")

    csv_yaz(OUT / "sinif_hata_ozeti.csv", ozet)
    csv_yaz(OUT / "secilen_ornekler.csv", ornekler)
    print("\nHATA ANALIZI ORNEKLERI HAZIR")
    print("Kontrol edilen test tahmini:", len(kayitlar))
    print("Toplam dogru:", int(np.trace(cm)), "| Toplam yanlis:", int(cm.sum() - np.trace(cm)))
    print("Secilen ornekler: 5 dogru + 5 yanlis")
    print("Kayit konumu:", OUT)
    print("Not: Bunlar amacli secilmis tani ornekleridir; rastgele temsili orneklem degildir.")
    print("Softmax skoru kalibre edilmis gercek olasilik olarak yorumlanmamalidir.")


if __name__ == "__main__":
    main()
