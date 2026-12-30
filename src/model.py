import torch
import torch.nn as nn


def konv_blok(giris_kanal, cikis_kanal):
    """Konvolüsyon -> BatchNorm -> ReLU -> MaxPool: boyutu yarıya indirir."""
    return nn.Sequential(
        nn.Conv2d(giris_kanal, cikis_kanal, kernel_size=3, padding=1),
        nn.BatchNorm2d(cikis_kanal),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class BasitCNN(nn.Module):
    def __init__(self, sinif_sayisi=10, dropout=0.3):
        super().__init__()
        self.ozellik = nn.Sequential(
            konv_blok(1, 32),     # 1 x 64 x 173  -> 32 x 32 x 86
            konv_blok(32, 64),    # 32 x 32 x 86  -> 64 x 16 x 43
            konv_blok(64, 128),   # 64 x 16 x 43  -> 128 x 8 x 21
        )
        self.havuz = nn.AdaptiveAvgPool2d(1)   # 128 x 8 x 21 -> 128 x 1 x 1
        self.dropout = nn.Dropout(dropout)
        self.cikis = nn.Linear(128, sinif_sayisi)

    def forward(self, x):
        x = self.ozellik(x)
        x = self.havuz(x).flatten(1)   # (batch, 128)
        x = self.dropout(x)
        return self.cikis(x)           # (batch, 10) sınıf skorları


if __name__ == "__main__":
    model = BasitCNN()
    sahte_girdi = torch.randn(4, 1, 64, 173)   # 4 adet sahte spektrogram
    print("Çıktı boyutu:", model(sahte_girdi).shape)
    print("Parametre sayısı:", sum(p.numel() for p in model.parameters()))