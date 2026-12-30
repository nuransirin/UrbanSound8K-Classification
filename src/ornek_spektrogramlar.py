import os
import pandas as pd
import matplotlib.pyplot as plt
import librosa.display
from preprocessing import ses_yukle, mel_spektrogram, SR, HOP

ROOT = "data/UrbanSound8K"
df = pd.read_csv(os.path.join(ROOT, "metadata", "UrbanSound8K.csv"))

# Eğitim fold'larından, sesin ön planda olduğu (salience=1) ilk örneği seç
egitim = df[(df["fold"] <= 8) & (df["salience"] == 1)]
ornekler = egitim.groupby("class").first().reset_index()

fig, eksenler = plt.subplots(2, 5, figsize=(18, 6))
for eksen, (_, satir) in zip(eksenler.flat, ornekler.iterrows()):
    yol = os.path.join(ROOT, "audio", f"fold{satir['fold']}", satir["slice_file_name"])
    S = mel_spektrogram(ses_yukle(yol))
    print(satir["class"], satir["slice_file_name"], "boyut:", S.shape)
    librosa.display.specshow(S, sr=SR, hop_length=HOP, x_axis="time", y_axis="mel", ax=eksen)
    eksen.set_title(satir["class"])

plt.tight_layout()
plt.savefig("results/ornek_mel_spektrogramlar.png", dpi=150)
print("Kaydedildi: results/ornek_mel_spektrogramlar.png")
