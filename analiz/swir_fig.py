# SWIR deneyi grafiği: 4 bant ve 5 bant (+SWIR-1), her kat için IoU ve yanlış alarm
from stil import *
import pandas as pd, numpy as np
d = pd.read_csv("sonuclar/tablolar/swir_sonuclar.csv")
fig, e = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, (m, bas, carp) in zip(e, (("IoU", "IoU", 1), ("YanlisAlarm", "Yanlış alarm oranı (%)", 100))):
    for i, (kanal, ad, renk) in enumerate(((4, "4 bant (R, G, B, NIR)", GRI), (5, "5 bant (+ SWIR-1)", MAVI))):
        v = d[d.kanal == kanal].sort_values("kat")[m].values * carp
        ax.bar(np.arange(3) + (i - 0.5) * 0.38, v, width=0.36, color=renk, label=ad)
        for x, y in zip(np.arange(3) + (i - 0.5) * 0.38, v):
            ax.text(x, y + (0.01 if carp == 1 else 1), f"{y:.2f}" if carp == 1 else f"%{y:.0f}", ha="center", fontsize=8.5, color="#444444")
    ax.set_xticks(range(3), ["Kat 0", "Kat 1", "Kat 2"]); ax.set_title(bas, loc="left"); ax.grid(axis="y")
e[0].legend(loc="upper left"); fig.suptitle("SWIR deneyi (L8 Biome, 12 kar/buz sahnesi, sahne bazlı 3 kat)", x=0.01, ha="left")
fig.tight_layout(); kaydet("bonus_2_swir.png")
