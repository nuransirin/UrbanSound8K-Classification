import numpy as np
import librosa

SR = 22050          # hedef örnekleme hızı (Hz)
SURE = 4.0          # hedef süre (saniye)
N_FFT = 1024        # her analiz penceresinin uzunluğu (örnek)
HOP = 512           # pencereler arası kayma (örnek)
N_MELS = 64         # mel frekans bandı sayısı


def ses_yukle(yol):
    """Sesi 22050 Hz mono olarak yükler ve tam 4 saniyeye sabitler."""
    y, _ = librosa.load(yol, sr=SR, mono=True)
    hedef_uzunluk = int(SR * SURE)
    y = librosa.util.fix_length(y, size=hedef_uzunluk)  # kısaysa sıfır ekler, uzunsa keser
    return y


def mel_spektrogram(y):
    """Ses dalgasını desibel ölçekli mel spektrograma çevirir (64 x 173)."""
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS
    )
    return librosa.power_to_db(S, ref=np.max)


N_MFCC = 40         # MFCC katsayı sayısı


def mfcc_ozet(y):
    """40 MFCC'nin zaman üzerindeki ortalama ve standart sapması (80 boyutlu vektör)."""
    M = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    return np.concatenate([M.mean(axis=1), M.std(axis=1)])