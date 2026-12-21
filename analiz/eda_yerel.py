from stil import *
import numpy as np, pandas as pd, json
oz = pd.read_csv("veri_listeleri/parca_ozet.csv")
KARLI = json.load(open("veri_listeleri/karli_sahneler.json"))
# EDA 3: sahne bulut oranı
s = oz.groupby("kisa")[["gecerli_piksel","bulut_piksel"]].sum(); s["y"] = 100*s.bulut_piksel/s.gecerli_piksel; s = s.sort_values("y")
fig, e = plt.subplots(figsize=(8, 10.5))
renk = [TURUNCU if k in KARLI else MAVI for k in s.index]
e.barh([f"{k[:6]}  {k[7:11]}-{k[11:13]}-{k[13:]}" for k in s.index], s.y, color=renk, height=0.7)
e.set_xlim(0, 100); e.grid(axis="x"); e.tick_params(axis="y", labelsize=7.5, length=0); e.margins(y=0.01)
e.set_xlabel("Bulut oranı (%)"); e.set_title("57 sahnenin bulut oranı (turuncu: karlı sahne)", loc="left")
kaydet("eda_3_sahne_bulut_orani.png")
# EDA 4: parça bulut oranı
fig, e = plt.subplots(figsize=(8, 3.8))
a, b = np.histogram(100*oz.bulut_orani, bins=20, range=(0, 100))
e.bar(b[:-1]+2.5, a, width=4.6, color=MAVI); e.set_xlim(0, 100); e.grid(axis="y")
e.set_xlabel("Parçadaki bulut oranı (%)"); e.set_ylabel("Parça sayısı"); e.set_title("Parçaların bulut oranı dağılımı", loc="left")
kaydet("eda_4_parca_bulut_orani.png")
# EDA 5: kar ve bulut parlaklığı (ham, (R+G+B)/3)
z = np.load("veri_listeleri/parlaklik_sayac.npz"); say, sh = z["sayac"], list(z["sahneler"])
karli = np.array([k in KARLI for k in sh])
bulut = say[:, 1].sum(0); kar = say[karli, 0].sum(0); diger = say[~karli, 0].sum(0)
x = np.arange(256)*256 + 128
fig, e = plt.subplots(figsize=(8, 3.8))
for v, ad, r in ((bulut, "Bulut pikselleri", MAVI), (kar, "Karlı sahnelerde bulut olmayan", TURUNCU), (diger, "Diğer sahnelerde bulut olmayan", GRI)):
    e.plot(x, 100*v/v.sum(), color=r, lw=2, label=ad)
e.set_xlim(0, 40000); e.grid(axis="y"); e.legend()
e.set_xlabel("Parlaklık, (R+G+B)/3, ham 16 bit değer"); e.set_ylabel("Piksellerin yüzdesi")
e.set_title("Kar ile bulutun parlaklıkları büyük ölçüde örtüşüyor", loc="left")
kaydet("eda_5_kar_bulut_parlaklik.png")
# Sayısal özet: kar piksellerinin kaçı bulut eşiğinin (T medyanı) üstünde
T = 8960
print("Kar (karlı sahne bulutsuz) piksellerinin T=8960 üstü oranı: %.3f" % (kar[x > T].sum()/kar.sum()))
print("Bulut piksellerinin T üstü oranı: %.3f" % (bulut[x > T].sum()/bulut.sum()))
print("Diğer açık piksellerin T üstü oranı: %.3f" % (diger[x > T].sum()/diger.sum()))
