import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay)

SINIFLAR = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
            "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"]

# 1) Kaydedilmiş özellikleri yükle ve fold'a göre ayır
veri = np.load("data/ozellikler.npz")
X, y, fold = veri["mfcc"], veri["etiket"], veri["fold"]
X_eg, y_eg = X[fold <= 8], y[fold <= 8]      # eğitim
X_dg, y_dg = X[fold == 9], y[fold == 9]      # doğrulama
X_te, y_te = X[fold == 10], y[fold == 10]    # test
print("Eğitim:", X_eg.shape, "Doğrulama:", X_dg.shape, "Test:", X_te.shape)

# 2) Ölçekleme: ortalama ve standart sapma YALNIZCA eğitim kümesinden öğrenilir
olcek = StandardScaler().fit(X_eg)
X_eg, X_dg, X_te = olcek.transform(X_eg), olcek.transform(X_dg), olcek.transform(X_te)

# 3) C hiperparametresini doğrulama kümesiyle seç (test kümesine bakmadan)
en_iyi_C, en_iyi_f1, denemeler = None, -1, []
for C in [0.1, 1, 10, 100]:
    model = SVC(kernel="rbf", C=C, gamma="scale").fit(X_eg, y_eg)
    tahmin = model.predict(X_dg)
    acc = accuracy_score(y_dg, tahmin)
    f1 = f1_score(y_dg, tahmin, average="macro")
    denemeler.append({"C": C, "dogrulama_accuracy": round(acc, 4), "dogrulama_macro_f1": round(f1, 4)})
    print(f"C={C}: doğrulama accuracy={acc:.4f}, macro F1={f1:.4f}")
    if f1 > en_iyi_f1:
        en_iyi_C, en_iyi_f1 = C, f1
print("Seçilen C:", en_iyi_C)

# 4) Seçilen modeli test kümesinde BİR KEZ değerlendir
model = SVC(kernel="rbf", C=en_iyi_C, gamma="scale").fit(X_eg, y_eg)
tahmin = model.predict(X_te)
test_acc = accuracy_score(y_te, tahmin)
test_f1 = f1_score(y_te, tahmin, average="macro")
rapor = classification_report(y_te, tahmin, target_names=SINIFLAR, digits=3)
print(f"TEST accuracy={test_acc:.4f}, macro F1={test_f1:.4f}")
print(rapor)

# 5) Sonuçları ve ayarları kaydet
with open("results/baseline_svm_rapor.txt", "w") as f:
    f.write(rapor)
with open("results/baseline_svm_sonuc.json", "w") as f:
    json.dump({"model": "MFCC(40 ort+std) + SVM(RBF)", "gamma": "scale",
               "denemeler": denemeler, "secilen_C": en_iyi_C,
               "test_accuracy": round(test_acc, 4), "test_macro_f1": round(test_f1, 4)}, f, indent=2)

fig, eksen = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay.from_predictions(y_te, tahmin, display_labels=SINIFLAR,
                                        xticks_rotation=45, cmap="Blues", ax=eksen)
eksen.set_title("MFCC + SVM: test karmaşıklık matrisi")
plt.savefig("results/baseline_svm_karmasiklik.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: results/baseline_svm_*.txt/.json/.png")