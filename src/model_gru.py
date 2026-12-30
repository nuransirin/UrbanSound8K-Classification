import torch
import torch.nn as nn


class CNNGRU(nn.Module):

    def __init__(self, dropout=0.3, hidden_size=64):

        super().__init__()

        # 1. CNN bloklari

        self.cnn = nn.Sequential(

            # Birinci blok
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Ikinci blok
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Ucuncu blok
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # 2. GRU katmani

        self.gru = nn.GRU(
            input_size=128 * 8,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        # 3. Dropout

        self.dropout = nn.Dropout(dropout)

        # 4. Siniflandirma katmani

        self.fc = nn.Linear(hidden_size, 10)


    def forward(self, x):

        # CNN ile ozellikleri cikar
        x = self.cnn(x)

        # Boyut: (batch, 128, 8, 21)

        batch, kanal, frekans, zaman = x.shape

        # Zaman eksenini GRU icin duzenle
        x = x.permute(0, 3, 1, 2)

        # Boyut: (batch, 21, 1024)

        x = x.reshape(
            batch,
            zaman,
            kanal * frekans
        )

        # GRU ile zamansal ozellikleri ogren

        _, hidden = self.gru(x)

        # Son gizli durum

        x = hidden[-1]

        # Dropout

        x = self.dropout(x)

        # 10 sinifli cikti

        x = self.fc(x)

        return x


# MODEL TESTI

if __name__ == "__main__":

    model = CNNGRU()

    ornek = torch.randn(2, 1, 64, 173)

    cikti = model(ornek)

    parametre_sayisi = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("CNN-GRU modeli olusturuldu.")
    print("Girdi boyutu:", ornek.shape)
    print("Cikti boyutu:", cikti.shape)
    print("Egitilebilir parametre:", parametre_sayisi)

    assert cikti.shape == (2, 10)

    print("MODEL TESTI BASARILI")