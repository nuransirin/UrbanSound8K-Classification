import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from preprocessing import ses_yukle, mel_spektrogram, mfcc_ozet

ROOT = "data/UrbanSound8K"
df = pd.read_csv(os.path.join(ROOT, "metadata", "UrbanSound8K.csv"))

mfccler, meller = [], []
for _, satir in tqdm(df.iterrows(), total=len(df)):
    yol = os.path.join(ROOT, "audio", f"fold{satir['fold']}", satir["slice_file_name"])
    y = ses_yukle(yol)                                   # 22050 Hz, mono, 4 sn
    mfccler.append(mfcc_ozet(y))                         # 80 sayı
    meller.append(mel_spektrogram(y).astype(np.float32)) # 64 x 173

np.savez(
    "data/ozellikler.npz",
    mfcc=np.array(mfccler, dtype=np.float32),
    mel=np.array(meller),
    etiket=df["classID"].to_numpy(),
    fold=df["fold"].to_numpy(),
    dosya=df["slice_file_name"].to_numpy(dtype=str),
)
print("mfcc boyutu:", np.array(mfccler).shape)
print("mel boyutu:", np.array(meller).shape)
print("Kaydedildi: data/ozellikler.npz")