# U-Net-small modeli (Ronneberger vd., 2015 U-Net mimarisinin küçültülmüş hali).
# Kodlayıcı 4 seviye: 16 -> 32 -> 64 -> 128 filtre, dipte 256 filtre. Toplam ~1,94 milyon parametre.

import torch
import torch.nn as nn


# İki ardışık 3x3 evrişim + BatchNorm + ReLU: U-Net'in temel yapı taşı
class CiftKonv(nn.Module):
    def __init__(self, giris, cikis):
        super().__init__()
        self.blok = nn.Sequential(
            nn.Conv2d(giris, cikis, 3, padding=1, bias=False), nn.BatchNorm2d(cikis), nn.ReLU(inplace=True),
            nn.Conv2d(cikis, cikis, 3, padding=1, bias=False), nn.BatchNorm2d(cikis), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.blok(x)


class UNetSmall(nn.Module):
    def __init__(self, giris_kanal=4, taban=16):
        super().__init__()
        # Seviyelerdeki filtre sayıları: 16, 32, 64, 128 ve dipte 256
        k = [taban * 2 ** i for i in range(5)]
        self.kodlayici = nn.ModuleList([CiftKonv(giris_kanal, k[0])] + [CiftKonv(k[i], k[i + 1]) for i in range(3)])
        self.havuz = nn.MaxPool2d(2)
        self.dip = CiftKonv(k[3], k[4])
        self.buyut = nn.ModuleList([nn.ConvTranspose2d(k[i + 1], k[i], 2, stride=2) for i in reversed(range(4))])
        self.cozucu = nn.ModuleList([CiftKonv(k[i] * 2, k[i]) for i in reversed(range(4))])
        # Çıkış: her piksel için tek bir sayı (logit); sigmoid ile bulut olasılığına çevrilir
        self.cikis = nn.Conv2d(k[0], 1, 1)

    def forward(self, x):
        # Kodlayıcı: her seviyenin çıktısı atlama bağlantısı için saklanır, sonra boyut yarıya iner
        atlamalar = []
        for blok in self.kodlayici:
            x = blok(x)
            atlamalar.append(x)
            x = self.havuz(x)
        x = self.dip(x)
        # Kod çözücü: boyut iki katına çıkar, aynı seviyedeki kodlayıcı çıktısıyla birleştirilir
        for buyut, blok, atlama in zip(self.buyut, self.cozucu, reversed(atlamalar)):
            x = blok(torch.cat([buyut(x), atlama], dim=1))
        return self.cikis(x)
