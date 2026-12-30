"""Kaydedilmis CNN-GRU modelleriyle test ornekleri icin Grad-CAM.
Calistirma: python -u src/gradcam_analizi.py
Model egitimi veya checkpoint degisikligi yapmaz.
"""
import csv
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_gru import CNNGRU

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gradcam"
EXAMPLES = ROOT / "results" / "hata_analizi" / "secilen_ornekler.csv"
CLASSES = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark",
    "drilling", "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"
]
TR = [
    "Klima", "Araç kornası", "Oynayan çocuklar", "Köpek havlaması",
    "Matkap", "Motor", "Silah sesi", "Hilti", "Siren", "Sokak müziği"
]
# 10 ornek icin CPU yeterli. GRU geri yayilimi eval modunda
# cuDNN kisitlamasina takilmadan hesaplanir. Model eval modunda kalir.
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def load_examples():
    if not EXAMPLES.is_file():
        raise FileNotFoundError(f"Once hata analizi calistirilmali: {EXAMPLES}")
    with EXAMPLES.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 10:
        raise ValueError("5 dogru ve 5 yanlis ornek bekleniyor.")
    for r in rows:
        for k in ("index", "fold", "cift"):
            r[k] = int(r[k])
        r["gercek_id"] = CLASSES.index(r["gercek"])
        r["tahmin_id"] = CLASSES.index(r["tahmin"])
        r["guven"] = float(r["guven"])
        if r["durum"] not in ("dogru", "yanlis"):
            raise ValueError(f"Gecersiz ornek durumu: {r}")
        if (r["gercek_id"] == r["tahmin_id"]) != (r["durum"] == "dogru"):
            raise ValueError(f"Tahmin durumu uyusmuyor: {r}")
    if len({r["index"] for r in rows}) != 10:
        raise ValueError("Secilen ornek indeksleri tekrarli.")
    for pair in range(1, 6):
        group = [r for r in rows if r["cift"] == pair]
        if len(group) != 2 or {r["durum"] for r in group} != {"dogru", "yanlis"}:
            raise ValueError(f"Gecersiz ornek cifti: {pair}")
    return rows


def load_fold_model(fold):
    path = ROOT / "models" / "cv_final" / f"fold_{fold:02d}" / "cnn_gru.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("test_fold") != fold or checkpoint.get("mimari") != "cnn_gru":
        raise ValueError(f"Checkpoint fold/mimari bilgisi uyusmuyor: {path}")
    args = checkpoint["ayarlar"]
    model = CNNGRU(dropout=float(args["dropout"]),
                   hidden_size=int(args.get("hidden_size", 64)))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    mean, std = float(checkpoint["ort"]), float(checkpoint["std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(f"Gecersiz normalizasyon: {path}")
    # CNN'nin son Conv2d katmani (GRU'dan onceki uzamsal ozellikler).
    convs = [(name, layer) for name, layer in model.named_modules()
             if isinstance(layer, nn.Conv2d)]
    if not convs:
        raise ValueError("Modelde Conv2d katmani bulunamadi.")
    layer_name, layer = convs[-1]
    return model, layer, layer_name, mean, std


def grad_cam(model, layer, x, targets):
    """Her hedef sinifin logit'i icin pozitif Grad-CAM etkinligi."""
    cache = {}
    def capture(_module, _inputs, output):
        cache["activation"] = output

    handle = layer.register_forward_hook(capture)
    try:
        # CPU'da model eval modunda, gradient hesabini acik tut.
        with torch.enable_grad():
            logits = model(x)
            activation = cache["activation"]
            probabilities = logits.detach().softmax(1)[0]
            pred = int(probabilities.argmax())
            maps, info = {}, {}
            for i, target in enumerate(targets):
                grad = torch.autograd.grad(
                    logits[0, target], activation,
                    retain_graph=(i < len(targets) - 1)
                )[0]
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = (weights * activation).sum(dim=1, keepdim=True).relu()
                cam = F.interpolate(cam, size=x.shape[-2:],
                                    mode="bilinear", align_corners=False)
                cam = cam.detach()[0, 0]
                if not torch.isfinite(cam).all():
                    raise ValueError("Grad-CAM sonlu olmayan deger iceriyor.")
                max_val = float(cam.max())
                if max_val > 0:
                    cam = cam / max_val
                    array = cam.numpy()
                    peak_f, peak_t = np.unravel_index(array.argmax(), array.shape)
                    info[target] = {
                        "pozitif_harita": True,
                        "tepe_mel_bandi": int(peak_f),
                        "tepe_zaman_sn": round(float(peak_t * 512 / 22050), 3),
                    }
                else:
                    array = np.zeros(tuple(x.shape[-2:]), dtype=np.float32)
                    info[target] = {
                        "pozitif_harita": False,
                        "tepe_mel_bandi": "",
                        "tepe_zaman_sn": "",
                    }
                maps[target] = array
    finally:
        handle.remove()
    return pred, probabilities.numpy(), maps, info


def draw_pair(pair, records):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    extent = [0, 4, 0, 64]
    for row_i, rec in enumerate(records):
        r, mel, maps, info, probs = rec
        prefix = "Doğru" if r["durum"] == "dogru" else "Yanlış"
        targets = [None, r["tahmin_id"], r["gercek_id"]]
        for col, target in enumerate(targets):
            ax = axes[row_i, col]
            if col == 2 and r["durum"] == "dogru":
                ax.axis("off")
                ax.text(0.5, 0.5, "Gerçek ve tahmin edilen\nsınıf aynı.",
                        ha="center", va="center", fontsize=11)
                continue
            spec = ax.imshow(mel, origin="lower", aspect="auto",
                             extent=extent, cmap="gray", vmin=-80, vmax=0)
            ax.set_xlabel("Zaman (sn)")
            ax.set_ylabel("Mel bandı")
            if target is None:
                ax.set_title(f"{prefix} | Fold {r['fold']}\n"
                             f"Gerçek: {TR[r['gercek_id']]}\n{r['dosya']}", fontsize=9)
            else:
                overlay = ax.imshow(maps[target], origin="lower", aspect="auto",
                                    extent=extent, cmap="jet", vmin=0, vmax=1,
                                    alpha=np.where(maps[target] > 0, 0.50, 0))
                role = "Tahmin" if col == 1 else "Gerçek sınıf"
                ax.set_title(f"{role}: {TR[target]}\nSoftmax: %{100*probs[target]:.2f}",
                             fontsize=10)
                if not info[target]["pozitif_harita"]:
                    ax.text(0.5, 0.5, "Pozitif Grad-CAM yok",
                            transform=ax.transAxes, ha="center", color="white",
                            bbox={"facecolor": "black", "alpha": 0.7})
    fig.colorbar(spec, ax=axes[:, 0], label="Göreli güç (dB)", shrink=0.75)
    fig.colorbar(overlay, ax=axes[:, 1:], label="Normalize Grad-CAM (0–1)", shrink=0.75)
    fig.suptitle(f"Çift {pair}: {TR[records[0][0]['gercek_id']]}", fontsize=15)
    path = OUT / f"gradcam_cift_{pair:02d}.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    examples = load_examples()
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "data" / "ozellikler.npz", allow_pickle=False) as data:
        labels, folds, names = data["etiket"], data["fold"], data["dosya"]
        mel_all = data["mel"]
    if mel_all.shape != (len(labels), 64, 173):
        raise ValueError("Mel spektrogram boyutu beklenenden farkli.")

    output_rows, raw_maps = [], {}
    models = {}
    print("Grad-CAM cihaz: CPU (model egitimi yapilmiyor)", flush=True)
    for pair in range(1, 6):
        records = []
        for r in sorted((r for r in examples if r["cift"] == pair),
                        key=lambda r: r["durum"] != "dogru"):
            i, fold = r["index"], r["fold"]
            if not 0 <= i < len(labels):
                raise ValueError(f"Gecersiz indeks: {i}")
            if (int(labels[i]) != r["gercek_id"] or int(folds[i]) != fold or
                    str(names[i]) != r["dosya"]):
                raise ValueError(f"Ornek bilgisi NPZ ile uyusmuyor: {r}")

            if fold not in models:
                models[fold] = load_fold_model(fold)
            model, layer, layer_name, mean, std = models[fold]
            mel = mel_all[i]
            x = torch.from_numpy(((mel - mean) / std).astype(np.float32))[None, None]
            targets = list(dict.fromkeys([r["tahmin_id"], r["gercek_id"]]))
            pred, probs, maps, info = grad_cam(model, layer, x, targets)
            # CPU'daki tekrar tahmini eski GPU test sonucu ile tutarli olmali.
            if pred != r["tahmin_id"]:
                raise RuntimeError(f"Kayitli tahmin tekrar uretilemedi: {r['dosya']}")
            if abs(float(probs[pred]) - r["guven"]) > 0.002:
                raise RuntimeError(f"Kayitli guven skoru tekrar uretilemedi: {r['dosya']}")

            for target in targets:
                role = "tahmin_ve_gercek" if r["gercek_id"] == r["tahmin_id"] else (
                    "tahmin" if target == r["tahmin_id"] else "gercek")
                raw_maps[f"index_{i}_sinif_{target}"] = maps[target]
                output_rows.append({
                    "cift": pair, "durum": r["durum"], "fold": fold,
                    "index": i, "dosya": r["dosya"],
                    "gercek": r["gercek"], "tahmin": r["tahmin"],
                    "hedef_turu": role, "hedef_sinif": CLASSES[target],
                    "hedef_softmax": round(float(probs[target]), 6),
                    "katman": layer_name, **info[target],
                    "grafik": f"gradcam_cift_{pair:02d}.png"
                })
            records.append((r, mel, maps, info, probs))
            print(f"Fold {fold:02d} | {r['durum']} | {r['dosya']} | "
                  f"{r['gercek']} -> {r['tahmin']} | "
                  f"skor={float(probs[pred]):.4f} | katman={layer_name}", flush=True)
        draw_pair(pair, records)

    with (OUT / "gradcam_sonuclari.csv").open(
            "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    np.savez_compressed(OUT / "gradcam_haritalari.npz", **raw_maps)
    print("\nGRAD-CAM ANALIZI TAMAMLANDI")
    print("10 test ornegi; 5 cift grafik; 15 hedef sinif haritasi.")
    print("Kayitli test tahminleri dogrulandi.")
    print("Sonuclar:", OUT)
    print("Not: Haritalar sinif bazinda normalize edilir; mutlak skorlari karsilastirilmaz.")
    print("Grad-CAM, model kararinin kesin nedensel aciklamasi degildir.")


if __name__ == "__main__":
    main()
