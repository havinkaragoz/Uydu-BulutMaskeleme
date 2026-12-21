from stil import *
import numpy as np
H = np.load("sonuclar/tablolar/bant_histogram.npy")  # (4 bant, [açık, bulut], 256)
ad = ["Kırmızı", "Yeşil", "Mavi", "NIR (yakın kızılötesi)"]
x = np.arange(256) * 256 + 128
fig, e = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
for b in range(4):
    for i, (et, r) in enumerate((("Bulut değil", GRI), ("Bulut", MAVI))):
        e[b].plot(x, 100 * H[b, i] / H[b, i].sum(), color=r, lw=2, label=et)
    e[b].set_title(ad[b], loc="left"); e[b].grid(axis="y")
e[0].legend(); e[-1].set_xlim(0, 40000); e[-1].set_xlabel("Piksel değeri (ham, 16 bit)")
fig.supylabel("Piksellerin yüzdesi", fontsize=10, color="#666666")
fig.suptitle("Bant değerlerinin dağılımı (rastgele 500 parça, siyah kenar hariç)")
fig.tight_layout(); kaydet("eda_2_bant_dagilimlari.png")
